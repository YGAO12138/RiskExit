from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader


# ==========================================================
# Project
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from datasets.celeba_spoof_multiscale_context import CelebASpoofMultiScaleContextDataset

from datasets.celeba_spoof_attributes import FACE_ATTRIBUTE_NAMES

from models.auth_multistage_context import MultiStageContextAuthModel

from models.auth_risk_gate import AuthRiskGate

from models.face_risk_gate import FaceRiskGate

from scripts.eval_multistage_context_official_test import (
    validate_official_test_bbox_report,
)

from scripts.train import validate_bbox_cache


# ==========================================================
# Constants
# ==========================================================

EXPECTED_TEST_SIZE = 67170
EXPECTED_LIVE = 19923
EXPECTED_SPOOF = 47247

NUM_ATTRIBUTES = 40

ATTRIBUTE_EMBED_DIM = 128

STAGE_INPUT_DIMS = {"stage2": 48, "stage3": 96, "stage4": 176}

GROUP_ORDER = ["S2-ready", "S3-mature", "S4-benefit", "Persistently-hard"]


# ==========================================================
# JSON
# ==========================================================


def load_json(path: Path):

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj):

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)


def find_threshold(obj, keys):

    if isinstance(obj, dict):
        for key in keys:
            if key in obj and isinstance(obj[key], (float, int)):
                return float(obj[key])

        for value in obj.values():
            result = find_threshold(value, keys)

            if result is not None:
                return result

    elif isinstance(obj, list):
        for value in obj:
            result = find_threshold(value, keys)

            if result is not None:
                return result

    return None


def load_threshold(path: Path, keys, name: str):

    value = find_threshold(load_json(path), keys)

    if value is None:
        raise RuntimeError(f"Could not find {name} in {path}")

    return float(value)


# ==========================================================
# Checkpoints
# ==========================================================


def load_checkpoint(path: Path):

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")

    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Checkpoint must be dict: {path}")

    return checkpoint


def clean_state_dict(state_dict):

    result = {}

    for key, value in state_dict.items():
        new_key = key

        while True:
            changed = False

            for prefix in ["module.", "model."]:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix) :]

                    changed = True

            if not changed:
                break

        result[new_key] = value

    return result


def get_state_dict(checkpoint):

    for key in ["model", "model_state_dict", "state_dict"]:
        if key in checkpoint:
            value = checkpoint[key]

            if isinstance(value, dict):
                return clean_state_dict(value)

    if all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        return clean_state_dict(checkpoint)

    raise RuntimeError("Could not locate state_dict.")


def load_state_dict_flexible(model, checkpoint, name: str):

    source = get_state_dict(checkpoint)

    try:
        model.load_state_dict(source, strict=True)

        print(f"[Checkpoint] {name}: loaded directly.")

        return

    except RuntimeError:
        pass

    source_items = list(source.items())

    target_items = list(model.state_dict().items())

    if len(source_items) != len(target_items):
        raise RuntimeError(f"{name}: parameter count mismatch.")

    remapped = {}

    for (source_name, source_tensor), (target_name, target_tensor) in zip(
        source_items, target_items
    ):
        if tuple(source_tensor.shape) != tuple(target_tensor.shape):
            raise RuntimeError(
                f"{name}: checkpoint shape mismatch:\n"
                f"{source_name}: "
                f"{tuple(source_tensor.shape)}\n"
                f"{target_name}: "
                f"{tuple(target_tensor.shape)}"
            )

        remapped[target_name] = source_tensor

    model.load_state_dict(remapped, strict=True)

    print(f"[Checkpoint] {name}: loaded by verified order/shape remapping.")


def checkpoint_vector(checkpoint, key: str, expected_dim: int):

    if key not in checkpoint:
        raise RuntimeError(f"Checkpoint missing {key}")

    value = checkpoint[key]

    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()

    value = np.asarray(value, dtype=np.float32).reshape(-1)

    if value.shape != (expected_dim,):
        raise RuntimeError(
            f"{key} shape mismatch: {value.shape}, expected ({expected_dim},)"
        )

    return value


# ==========================================================
# Attribute Head
#
# D
# -> Linear(D,128)
# -> LayerNorm
# -> GELU
# -> Dropout
# -> Linear(128,40)
# ==========================================================


class FaceAttributeHeadCompat(nn.Module):
    def __init__(
        self,
        input_dim: int,
        embedding_dim: int = 128,
        num_attributes: int = 40,
        dropout: float = 0.1,
    ):

        super().__init__()

        self.fc = nn.Linear(input_dim, embedding_dim)

        self.norm = nn.LayerNorm(embedding_dim)

        self.act = nn.GELU()

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(embedding_dim, num_attributes)

    def forward(self, x):

        embedding = self.fc(x)

        embedding = self.norm(embedding)

        embedding = self.act(embedding)

        embedding = self.dropout(embedding)

        logits = self.classifier(embedding)

        return {"embedding": embedding, "logits": logits}


# ==========================================================
# Attribute checkpoint extraction
# ==========================================================


def extract_stage_state(checkpoint, stage: str):

    stage_key = f"{stage}_head"

    # ======================================================
    # Formal full-data Attribute checkpoint format:
    #
    # checkpoint["attribute_heads"] is a flat state_dict:
    #
    #   stage2_head.projection.0.weight
    #   stage2_head.projection.0.bias
    #   stage2_head.projection.1.weight
    #   stage2_head.projection.1.bias
    #   stage2_head.classifier.weight
    #   stage2_head.classifier.bias
    #
    # Same structure for Stage3 / Stage4.
    # ======================================================

    if "attribute_heads" in checkpoint and isinstance(
        checkpoint["attribute_heads"], dict
    ):
        heads = checkpoint["attribute_heads"]

        # --------------------------------------------------
        # Case A:
        # nested:
        #
        # attribute_heads["stage2_head"] = {...}
        # --------------------------------------------------

        if stage_key in heads and isinstance(heads[stage_key], dict):
            state = heads[stage_key]

            print(
                f"[Attribute] {stage}: extracted nested attribute_heads['{stage_key}']"
            )

            return clean_state_dict(state)

        # --------------------------------------------------
        # Case B — actual formal checkpoint:
        #
        # flat keys:
        # stage2_head.projection.0.weight
        # ...
        # --------------------------------------------------

        prefix = stage_key + "."

        selected = {
            key[len(prefix) :]: value
            for key, value in heads.items()
            if (
                isinstance(key, str)
                and key.startswith(prefix)
                and isinstance(value, torch.Tensor)
            )
        }

        if selected:
            print()
            print(f"[Attribute] {stage}: extracted from checkpoint['attribute_heads']")

            print(f"[Attribute] {stage}: {len(selected)} tensors")

            for key, value in selected.items():
                print(f"  {key:<35} {tuple(value.shape)}")

            return clean_state_dict(selected)

    # ======================================================
    # Other possible nested formats.
    # ======================================================

    nested_candidates = [stage, stage_key, f"{stage}_model", f"{stage}_state_dict"]

    for key in nested_candidates:
        if key in checkpoint and isinstance(checkpoint[key], dict):
            nested = checkpoint[key]

            for inner in ["model", "state_dict", "model_state_dict"]:
                if inner in nested and isinstance(nested[inner], dict):
                    return clean_state_dict(nested[inner])

            if all(isinstance(value, torch.Tensor) for value in nested.values()):
                return clean_state_dict(nested)

    # ======================================================
    # Generic bundled state_dict fallback.
    # ======================================================

    try:
        full = get_state_dict(checkpoint)

    except RuntimeError:
        full = None

    if full is not None:
        prefixes = [
            f"{stage_key}.",
            f"{stage}.",
            f"heads.{stage}.",
            f"attribute_heads.{stage_key}.",
            f"attribute_heads.{stage}.",
        ]

        for prefix in prefixes:
            selected = {
                key[len(prefix) :]: value
                for key, value in full.items()
                if key.startswith(prefix)
            }

            if selected:
                return clean_state_dict(selected)

    raise RuntimeError(f"Could not extract {stage} attribute head state_dict.")


def load_attribute_head(checkpoint_path: Path, stage: str, input_dim: int, device):

    checkpoint = load_checkpoint(checkpoint_path)

    stage_state = extract_stage_state(checkpoint, stage)

    head = FaceAttributeHeadCompat(
        input_dim=input_dim, embedding_dim=128, num_attributes=40, dropout=0.1
    )

    # ------------------------------------------------------
    # Try direct load.
    # ------------------------------------------------------

    try:
        head.load_state_dict(stage_state, strict=True)

    except RuntimeError:
        # --------------------------------------------------
        # Name-independent but shape/order verified load.
        # --------------------------------------------------

        source_items = list(stage_state.items())

        target_items = list(head.state_dict().items())

        # Filter obvious unrelated tensors if this is a bundle.
        if len(source_items) != len(target_items):
            filtered = []

            wanted_shapes = [(128, input_dim), (128,), (128,), (128,), (40, 128), (40,)]

            used = set()

            for wanted_shape in wanted_shapes:
                found = None

                for index, (key, tensor) in enumerate(source_items):
                    if index in used:
                        continue

                    if tuple(tensor.shape) == wanted_shape:
                        found = (index, key, tensor)

                        break

                if found is None:
                    raise RuntimeError(
                        f"{stage}: could not extract "
                        f"tensor shape {wanted_shape} "
                        f"from {checkpoint_path}"
                    )

                used.add(found[0])

                filtered.append((found[1], found[2]))

            source_items = filtered

        if len(source_items) != len(target_items):
            raise RuntimeError(
                f"{stage}: attribute checkpoint parameter count mismatch."
            )

        remapped = {}

        for (_, source_tensor), (target_name, target_tensor) in zip(
            source_items, target_items
        ):
            if tuple(source_tensor.shape) != tuple(target_tensor.shape):
                raise RuntimeError(
                    f"{stage}: attribute checkpoint shape/order mismatch."
                )

            remapped[target_name] = source_tensor

        head.load_state_dict(remapped, strict=True)

    head = head.to(device)

    head.eval()

    print(f"[Attribute] {stage} loaded: {checkpoint_path}")

    return head


# ==========================================================
# Auto-discover attribute checkpoint
# ==========================================================


def checkpoint_contains_input_dim(path: Path, input_dim: int):

    try:
        checkpoint = load_checkpoint(path)

    except Exception:
        return False

    tensors = []

    def visit(obj):

        if isinstance(obj, torch.Tensor):
            tensors.append(obj)

        elif isinstance(obj, dict):
            for value in obj.values():
                visit(value)

    visit(checkpoint)

    has_input = any(tuple(tensor.shape) == (128, input_dim) for tensor in tensors)

    has_output = any(tuple(tensor.shape) == (40, 128) for tensor in tensors)

    return has_input and has_output


def discover_attribute_checkpoint(root: Path, input_dim: int, stage: str):

    if not root.exists():
        raise FileNotFoundError(root)

    candidates = []

    for suffix in ["*.pt", "*.pth"]:
        for path in root.rglob(suffix):
            if checkpoint_contains_input_dim(path, input_dim):
                candidates.append(path)

    # Prefer explicit stage naming / best checkpoints.
    ranked = []

    for path in candidates:
        text = str(path).lower()

        score = 0

        if stage in text:
            score += 10

        if "best" in text:
            score += 5

        if "checkpoint" in text:
            score += 1

        # avoid OOF/fold-specific heads for final Test if
        # a formal full-data head exists.
        if "fold0" in text:
            score -= 20
        if "fold1" in text:
            score -= 20
        if "fold2" in text:
            score -= 20
        if "3formal" in text:
            score -= 10
        if "oof" in text:
            score -= 10

        ranked.append((score, path))

    ranked.sort(key=lambda item: (-item[0], str(item[1])))

    if not ranked:
        raise RuntimeError(
            f"No {stage} attribute checkpoint "
            f"with input_dim={input_dim} found "
            f"under {root}"
        )

    best_score = ranked[0][0]

    best = [path for score, path in ranked if score == best_score]

    if len(best) > 1:
        print()
        print(f"[Attribute] Multiple {stage} checkpoint candidates:")

        for path in best:
            print("  ", path)

        raise RuntimeError(
            f"Ambiguous {stage} attribute checkpoint. Pass it explicitly."
        )

    return best[0]


# ==========================================================
# Gate loading
# ==========================================================


def load_gate(
    *,
    checkpoint_path: Path,
    gate_class,
    expected_dim: int,
    default_hidden1: int,
    default_hidden2: int,
    device,
    name: str,
):

    checkpoint = load_checkpoint(checkpoint_path)

    architecture = checkpoint.get("architecture", {})

    input_dim = int(architecture.get("input_dim", expected_dim))

    if input_dim != expected_dim:
        raise RuntimeError(
            f"{name}: expected input_dim={expected_dim}, got {input_dim}"
        )

    model = gate_class(
        input_dim=input_dim,
        hidden_dim1=int(architecture.get("hidden_dim1", default_hidden1)),
        hidden_dim2=int(architecture.get("hidden_dim2", default_hidden2)),
        dropout=float(architecture.get("dropout", 0.1)),
    ).to(device)

    load_state_dict_flexible(model, checkpoint, name)

    model.eval()

    mean = checkpoint_vector(checkpoint, "feature_mean", expected_dim)

    std = checkpoint_vector(checkpoint, "feature_std", expected_dim)

    return (model, mean, std, checkpoint)


@torch.inference_mode()
def gate_score(model, features, mean, std, device):

    x = np.asarray(features, dtype=np.float32)

    normalized = (x - mean[None, :]) / std[None, :]

    tensor = torch.from_numpy(np.ascontiguousarray(normalized, dtype=np.float32)).to(
        device, non_blocking=True
    )

    score = torch.sigmoid(model(tensor))

    return score.detach().cpu().numpy().astype(np.float32)


# ==========================================================
# Auth feature construction
# ==========================================================


def normalized_binary_entropy(probability):

    p = np.clip(np.asarray(probability, dtype=np.float32), 1e-6, 1.0 - 1e-6)

    return (-(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)) / np.log(2.0)).astype(
        np.float32
    )


def build_auth_state(probability, logit, threshold):

    probability = np.asarray(probability, dtype=np.float32)

    logit = np.asarray(logit, dtype=np.float32)

    threshold = float(threshold)

    entropy = normalized_binary_entropy(probability)

    signed_distance = (probability - threshold).astype(np.float32)

    absolute_distance = np.abs(signed_distance).astype(np.float32)

    predicted_spoof = (probability >= threshold).astype(np.float32)

    state = np.stack(
        [
            probability,
            logit,
            entropy,
            signed_distance,
            absolute_distance,
            predicted_spoof,
        ],
        axis=1,
    ).astype(np.float32)

    return state


# ==========================================================
# Recover exact Formal-K3 transition semantics
#
# We do NOT infer anything from Official Test.
# We verify against frozen Formal-K3 x3_auth.
# ==========================================================


def transition_operation(current, previous, source_column, operation):

    c = current[:, source_column]
    p = previous[:, source_column]

    if operation == "diff":
        return (c - p).astype(np.float32)

    if operation == "reverse_diff":
        return (p - c).astype(np.float32)

    if operation == "abs_diff":
        return np.abs(c - p).astype(np.float32)

    if operation == "current":
        return c.astype(np.float32)

    if operation == "previous":
        return p.astype(np.float32)

    if operation == "flip":
        return (np.rint(c) != np.rint(p)).astype(np.float32)

    if operation == "same_prediction":
        return (np.rint(c) == np.rint(p)).astype(np.float32)

    if operation == "pred_delta":
        return (np.rint(c) - np.rint(p)).astype(np.float32)

    if operation == "abs_pred_delta":
        return np.abs(np.rint(c) - np.rint(p)).astype(np.float32)

    raise ValueError(f"Unknown transition operation: {operation}")


def transition_candidates(current, previous):

    candidates = []

    # ------------------------------------------------------
    # IMPORTANT:
    #
    # A transition output column is NOT assumed to correspond
    # to the state column at the same index.
    #
    # We search all six frozen Auth-state dimensions.
    # ------------------------------------------------------

    for source_column in range(6):
        for operation in ["diff", "abs_diff", "reverse_diff", "current", "previous"]:
            value = transition_operation(
                current=current,
                previous=previous,
                source_column=source_column,
                operation=operation,
            )

            candidates.append(
                ({"source_column": int(source_column), "operation": operation}, value)
            )

    # Prediction-specific discrete transitions.
    for operation in ["flip", "same_prediction", "pred_delta", "abs_pred_delta"]:
        value = transition_operation(
            current=current, previous=previous, source_column=5, operation=operation
        )

        candidates.append(({"source_column": 5, "operation": operation}, value))

    return candidates


def detect_transition_spec(reference_x3_path: Path):

    if not reference_x3_path.exists():
        raise FileNotFoundError(reference_x3_path)

    x3 = np.load(reference_x3_path, mmap_mode="r")

    if x3.ndim != 2 or x3.shape[1] != 242:
        raise RuntimeError("Reference x3_auth must have shape [N,242].")

    n = int(x3.shape[0])

    sample_count = min(20000, n)

    rows = np.linspace(0, n - 1, sample_count, dtype=np.int64)

    sample = np.asarray(x3[rows], dtype=np.float32)

    del x3

    current = sample[:, 224:230]
    previous = sample[:, 230:236]
    actual = sample[:, 236:242]

    candidates = transition_candidates(current=current, previous=previous)

    spec = []

    print()
    print("[Auth Transition] Recovering exact Formal-K3 transition schema...")

    for output_column in range(6):
        target = actual[:, output_column]

        exact_matches = []
        diagnostics = []

        for candidate_spec, candidate in candidates:
            max_error = float(np.max(np.abs(candidate - target)))

            mean_error = float(np.mean(np.abs(candidate - target)))

            diagnostics.append((mean_error, max_error, candidate_spec))

            if np.allclose(candidate, target, rtol=1e-5, atol=1e-6):
                exact_matches.append(candidate_spec)

        if not exact_matches:
            diagnostics.sort(key=lambda x: (x[0], x[1]))

            print()
            print(
                f"[Auth Transition] Column {output_column} has no exact simple match."
            )

            print("Closest candidates:")

            for mean_error, max_error, candidate_spec in diagnostics[:10]:
                print(
                    " ",
                    candidate_spec,
                    "mean_error=",
                    mean_error,
                    "max_error=",
                    max_error,
                )

            raise RuntimeError(
                f"Could not reproduce Formal-K3 Auth transition column {output_column}."
            )

        # --------------------------------------------------
        # Multiple exact matches can happen for binary
        # features, e.g. abs(pred_delta) == flip.
        #
        # Prefer the more semantically explicit operation.
        # --------------------------------------------------

        priority = {
            "flip": 0,
            "same_prediction": 1,
            "diff": 2,
            "abs_diff": 3,
            "reverse_diff": 4,
            "pred_delta": 5,
            "abs_pred_delta": 6,
            "current": 7,
            "previous": 8,
        }

        exact_matches.sort(
            key=lambda item: (priority[item["operation"]], item["source_column"])
        )

        selected = exact_matches[0]

        spec.append(selected)

        print(f"  transition[{output_column}] = {selected}")

    # ------------------------------------------------------
    # Full reconstruction verification.
    # ------------------------------------------------------

    reconstructed = np.stack(
        [
            transition_operation(
                current=current,
                previous=previous,
                source_column=(item["source_column"]),
                operation=(item["operation"]),
            )
            for item in spec
        ],
        axis=1,
    ).astype(np.float32)

    max_error = float(np.max(np.abs(reconstructed - actual)))

    mean_error = float(np.mean(np.abs(reconstructed - actual)))

    if not np.allclose(reconstructed, actual, rtol=1e-5, atol=1e-6):
        raise RuntimeError(
            "Formal-K3 transition full reconstruction "
            f"failed. mean_error={mean_error}, "
            f"max_error={max_error}"
        )

    print()
    print("[Auth Transition] Formal-K3 schema VERIFIED")

    print("[Auth Transition] mean reconstruction error:", mean_error)

    print("[Auth Transition] max reconstruction error:", max_error)

    return spec


def build_transition(current, previous, spec):

    if len(spec) != 6:
        raise RuntimeError(f"Transition spec must contain 6 columns, got {len(spec)}")

    transition = np.stack(
        [
            transition_operation(
                current=current,
                previous=previous,
                source_column=(item["source_column"]),
                operation=(item["operation"]),
            )
            for item in spec
        ],
        axis=1,
    ).astype(np.float32)

    if transition.shape[1] != 6:
        raise RuntimeError(f"Transition dim mismatch: {transition.shape}")

    if not np.isfinite(transition).all():
        raise RuntimeError("Non-finite Auth transition features.")

    return transition


# ==========================================================
# Face Gate features
# ==========================================================


def sigmoid_np(logits):

    logits = np.asarray(logits, dtype=np.float32)

    logits = np.clip(logits, -30.0, 30.0)

    return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)


def attribute_margin(probability):

    return np.abs(probability - 0.5).astype(np.float32)


def current_attribute_stats(probability, entropy, margin, mask):

    if int(mask.sum()) <= 0:
        raise RuntimeError("Empty attribute group.")

    p = probability[:, mask]

    h = entropy[:, mask]

    m = margin[:, mask]

    return np.stack(
        [p.mean(axis=1), h.mean(axis=1), h.max(axis=1), m.mean(axis=1)], axis=1
    ).astype(np.float32)


def transition_attribute_stats(probability2, probability3, mask):

    p2 = probability2[:, mask]

    p3 = probability3[:, mask]

    absolute_delta = np.abs(p3 - p2)

    flip = ((p2 >= 0.5) != (p3 >= 0.5)).astype(np.float32)

    return np.stack([absolute_delta.mean(axis=1), flip.mean(axis=1)], axis=1).astype(
        np.float32
    )


def weighted_mean(values, weights):

    denominator = float(weights.sum())

    if denominator <= 0:
        raise RuntimeError("Prior weight sum <= 0.")

    return ((values * weights[None, :]).sum(axis=1) / denominator).astype(np.float32)


def load_face_prior(path: Path):

    prior = pd.read_csv(path)

    required = {
        "attribute",
        "default_group",
        "consensus_ratio",
        "s2_headroom",
        "s4_gain_over_s3",
        "prior_strength",
    }

    missing = required - set(prior.columns)

    if missing:
        raise RuntimeError(f"Prior missing columns: {sorted(missing)}")

    prior = prior.set_index("attribute")

    missing_attributes = [
        name for name in FACE_ATTRIBUTE_NAMES if name not in prior.index
    ]

    if missing_attributes:
        raise RuntimeError(f"Prior missing attributes: {missing_attributes}")

    prior = prior.loc[list(FACE_ATTRIBUTE_NAMES)].reset_index()

    default_group = prior["default_group"].astype(str).to_numpy()

    masks = {}

    for group in GROUP_ORDER:
        masks[group] = default_group == group

        if int(masks[group].sum()) <= 0:
            raise RuntimeError(f"Empty prior group: {group}")

    prior_strength = prior["prior_strength"].astype(str).str.lower().to_numpy()

    stable_mask = prior_strength == "strong"

    boundary_mask = ~stable_mask

    consensus_ratio = prior["consensus_ratio"].to_numpy(dtype=np.float32)

    s2_headroom = prior["s2_headroom"].to_numpy(dtype=np.float32)

    s4_gain = prior["s4_gain_over_s3"].to_numpy(dtype=np.float32)

    deep_weight = (s2_headroom * consensus_ratio).astype(np.float32)

    s4_value_weight = (np.maximum(s4_gain, 0.0) * consensus_ratio).astype(np.float32)

    if deep_weight.sum() <= 0:
        raise RuntimeError("deep_weight sum <= 0.")

    if s4_value_weight.sum() <= 0:
        raise RuntimeError("s4_value_weight sum <= 0.")

    print()
    print("[Face Prior] Loaded:", path)

    print(
        "[Face Prior] groups:",
        {group: int(masks[group].sum()) for group in GROUP_ORDER},
    )

    return {
        "masks": masks,
        "stable_mask": stable_mask,
        "boundary_mask": boundary_mask,
        "deep_weight": deep_weight,
        "s4_value_weight": s4_value_weight,
    }


def build_face_features(*, embedding2, embedding3, logits2, logits3, prior):

    p2 = sigmoid_np(logits2)

    p3 = sigmoid_np(logits3)

    h2 = normalized_binary_entropy(p2)

    h3 = normalized_binary_entropy(p3)

    m2 = attribute_margin(p2)

    m3 = attribute_margin(p3)

    masks = prior["masks"]

    stable_mask = prior["stable_mask"]

    boundary_mask = prior["boundary_mask"]

    deep_weight = prior["deep_weight"]

    s4_value_weight = prior["s4_value_weight"]

    # ======================================================
    # G2_face = 128 + 16 + 8 + 2 = 154
    # ======================================================

    parts2 = [np.asarray(embedding2, dtype=np.float32)]

    for group in GROUP_ORDER:
        parts2.append(current_attribute_stats(p2, h2, m2, masks[group]))

    parts2.append(current_attribute_stats(p2, h2, m2, stable_mask))

    parts2.append(current_attribute_stats(p2, h2, m2, boundary_mask))

    parts2.append(
        np.stack(
            [weighted_mean(h2, deep_weight), weighted_mean(m2, deep_weight)], axis=1
        ).astype(np.float32)
    )

    x2_face = np.concatenate(parts2, axis=1).astype(np.float32)

    if x2_face.shape[1] != 154:
        raise RuntimeError(f"x2_face dim = {x2_face.shape}")

    # ======================================================
    # G3_face = 128 + 16 + 8 + 8 + 4 + 2 = 166
    # ======================================================

    parts3 = [np.asarray(embedding3, dtype=np.float32)]

    for group in GROUP_ORDER:
        parts3.append(current_attribute_stats(p3, h3, m3, masks[group]))

    parts3.append(current_attribute_stats(p3, h3, m3, stable_mask))

    parts3.append(current_attribute_stats(p3, h3, m3, boundary_mask))

    for group in GROUP_ORDER:
        parts3.append(transition_attribute_stats(p2, p3, masks[group]))

    parts3.append(transition_attribute_stats(p2, p3, stable_mask))

    parts3.append(transition_attribute_stats(p2, p3, boundary_mask))

    abs_delta = np.abs(p3 - p2).astype(np.float32)

    parts3.append(
        np.stack(
            [
                weighted_mean(h3, s4_value_weight),
                weighted_mean(abs_delta, s4_value_weight),
            ],
            axis=1,
        ).astype(np.float32)
    )

    x3_face = np.concatenate(parts3, axis=1).astype(np.float32)

    if x3_face.shape[1] != 166:
        raise RuntimeError(f"x3_face dim = {x3_face.shape}")

    return (x2_face, x3_face, p2, p3)


# ==========================================================
# Frozen routing policy and metrics
# ==========================================================


def choose_exit_stage(
    *,
    pred2,
    pred3,
    r2_auth,
    r2_face,
    r3_auth,
    r3_face,
    tau2_auth,
    tau2_face,
    tau3_auth,
    tau3_face,
):
    """Route an aligned batch of NumPy predictions with frozen risk thresholds.

    Class 1 denotes spoof. Only a live prediction also needs the attribute gate.
    Ties must continue. Stage 4 handles any samples that survive both gates.
    """
    if pred2.ndim != 1 or any(
        x.shape != pred2.shape for x in (pred3, r2_auth, r2_face, r3_auth, r3_face)
    ):
        raise ValueError("Predictions and risk scores must be aligned 1-D arrays.")
    auth2_low_risk = r2_auth < tau2_auth

    pred2_live = pred2 == 0

    pred2_spoof = pred2 == 1

    exit2_spoof = auth2_low_risk & pred2_spoof

    exit2_live = auth2_low_risk & pred2_live & (r2_face < tau2_face)

    exit2 = exit2_spoof | exit2_live

    continue2 = ~exit2

    # ==================================================
    # Stage3 controller
    # ==================================================

    auth3_low_risk = r3_auth < tau3_auth

    pred3_live = pred3 == 0

    pred3_spoof = pred3 == 1

    exit3_spoof = continue2 & auth3_low_risk & pred3_spoof

    exit3_live = continue2 & auth3_low_risk & pred3_live & (r3_face < tau3_face)

    exit3 = exit3_spoof | exit3_live

    # ==================================================
    # Final routed prediction
    # ==================================================

    batch_size = len(pred2)

    exit_stage = np.full(batch_size, 4, dtype=np.uint8)

    exit_stage[exit2] = 2

    exit_stage[exit3] = 3

    return exit_stage


def hard_auth_metrics(labels, predictions):

    labels = np.asarray(labels, dtype=np.uint8)

    predictions = np.asarray(predictions, dtype=np.uint8)

    live = labels == 0

    spoof = labels == 1

    num_live = int(live.sum())

    num_spoof = int(spoof.sum())

    attack_errors = int((spoof & (predictions == 0)).sum())

    bona_errors = int((live & (predictions == 1)).sum())

    apcer = attack_errors / num_spoof

    bpcer = bona_errors / num_live

    acer = (apcer + bpcer) / 2.0

    accuracy = float((predictions == labels).mean())

    return {
        "samples": int(len(labels)),
        "live": num_live,
        "spoof": num_spoof,
        "accuracy": accuracy,
        "attack_errors": attack_errors,
        "bona_fide_errors": bona_errors,
        "apcer": float(apcer),
        "bpcer": float(bpcer),
        "acer": float(acer),
    }


def ranking_metrics(labels, scores):

    labels = np.asarray(labels, dtype=np.uint8)

    scores = np.asarray(scores, dtype=np.float64)

    auc = float(roc_auc_score(labels, scores))

    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)

    fnr = 1.0 - tpr

    index = int(np.argmin(np.abs(fpr - fnr)))

    eer = float((fpr[index] + fnr[index]) / 2.0)

    return {
        "auc": auc,
        "eer": eer,
        "note": (
            "Ranking diagnostic on routed stage score; "
            "formal dynamic APCER/BPCER/ACER use final hard decisions."
        ),
    }


# ==========================================================
# Main
# ==========================================================


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Independent Official-Test evaluation of the "
            "frozen four-gate Dynamic Early-Exit cascade."
        )
    )

    # ------------------------------------------------------
    # Official Test / Base FAS
    # ------------------------------------------------------

    parser.add_argument("--root", required=True)

    parser.add_argument("--fas-checkpoint", required=True)

    parser.add_argument("--bbox-cache-path", required=True)

    parser.add_argument("--invalid-bbox-report", required=True)

    # ------------------------------------------------------
    # Formal full-data Attribute Heads
    # ------------------------------------------------------

    parser.add_argument(
        "--attribute-head-root",
        default=("outputs/face_attribute_heads_B_seed42_formal"),
    )

    parser.add_argument("--stage2-attribute-checkpoint", default=None)

    parser.add_argument("--stage3-attribute-checkpoint", default=None)

    parser.add_argument("--stage4-attribute-checkpoint", default=None)

    # ------------------------------------------------------
    # Frozen Gate checkpoints
    # ------------------------------------------------------

    parser.add_argument(
        "--g2-auth-checkpoint",
        default=(
            "outputs/oof_gate_B_seed42/auth_gates/g2_3formal/checkpoints/best_val_ap.pt"
        ),
    )

    parser.add_argument(
        "--g2-face-checkpoint",
        default=(
            "outputs/oof_gate_B_seed42/"
            "face_gates/g2_3formal/"
            "checkpoints/best_val_spearman.pt"
        ),
    )

    parser.add_argument(
        "--g3-auth-checkpoint",
        default=(
            "outputs/oof_gate_B_seed42/"
            "auth_gates/"
            "g3_candidate_selection_3formal/"
            "current_transition_12d/"
            "checkpoints/best_val_ap.pt"
        ),
    )

    parser.add_argument(
        "--g3-face-checkpoint",
        default=(
            "outputs/oof_gate_B_seed42/"
            "face_gates/g3_3formal/"
            "checkpoints/best_val_spearman.pt"
        ),
    )

    # ------------------------------------------------------
    # Frozen calibration JSON
    # ------------------------------------------------------

    parser.add_argument(
        "--tau2-auth-json",
        default=(
            "outputs/oof_gate_B_seed42/"
            "calibration/g2_auth_3formal/"
            "selected_tau2_auth.json"
        ),
    )

    parser.add_argument(
        "--tau2-face-json",
        default=(
            "outputs/oof_gate_B_seed42/"
            "calibration/g2_face_3formal/"
            "selected_tau2_face.json"
        ),
    )

    parser.add_argument(
        "--tau3-auth-json",
        default=(
            "outputs/oof_gate_B_seed42/"
            "calibration/g3_auth_3formal/"
            "selected_tau3_auth.json"
        ),
    )

    parser.add_argument(
        "--tau3-face-json",
        default=(
            "outputs/oof_gate_B_seed42/"
            "calibration/g3_face_3formal/"
            "selected_tau3_face.json"
        ),
    )

    # ------------------------------------------------------
    # Frozen Face prior
    # ------------------------------------------------------

    parser.add_argument(
        "--prior-csv",
        default=(
            "outputs/"
            "face_attribute_heads_B_seed42_formal/"
            "analysis/gate_prior/"
            "gate_attribute_prior.csv"
        ),
    )

    # ------------------------------------------------------
    # Formal reference only for verifying the exact
    # 6D Auth transition schema.
    # ------------------------------------------------------

    parser.add_argument(
        "--reference-auth-dir",
        default=("outputs/oof_gate_B_seed42/formal_k3_gate_dataset"),
    )

    # ------------------------------------------------------
    # Runtime
    # ------------------------------------------------------

    parser.add_argument(
        "--output-dir",
        default=("outputs/oof_gate_B_seed42/official_test_dynamic_3formal"),
    )

    parser.add_argument("--batch-size", type=int, default=64)

    parser.add_argument("--num-workers", type=int, default=16)

    parser.add_argument("--prefetch-factor", type=int, default=4)

    parser.add_argument(
        "--with-attributes",
        action="store_true",
        help="Read the first 40 fields of rich test annotations for live-face metrics.",
    )

    args = parser.parse_args()

    # ======================================================
    # Paths
    # ======================================================

    root = Path(args.root)

    fas_checkpoint_path = Path(args.fas_checkpoint)

    bbox_cache_path = Path(args.bbox_cache_path)

    bbox_report_path = Path(args.invalid_bbox_report)

    output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    attribute_root = Path(args.attribute_head_root)

    prior_path = Path(args.prior_csv)

    reference_x3 = Path(args.reference_auth_dir) / "x3_auth.npy"

    # ======================================================
    # Device
    # ======================================================

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print()
    print("=" * 110)
    print("FORMAL K3 DYNAMIC EARLY-EXIT — OFFICIAL TEST")
    print("=" * 110)
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # ======================================================
    # Frozen thresholds
    # ======================================================

    tau2_auth = load_threshold(
        Path(args.tau2_auth_json),
        ["selected_tau2_auth", "tau2_auth", "selected_tau"],
        "tau2_auth",
    )

    tau2_face = load_threshold(
        Path(args.tau2_face_json),
        ["selected_tau2_face", "tau2_face", "selected_tau"],
        "tau2_face",
    )

    tau3_auth = load_threshold(
        Path(args.tau3_auth_json),
        ["selected_tau3_auth", "tau3_auth", "selected_tau"],
        "tau3_auth",
    )

    tau3_face = load_threshold(
        Path(args.tau3_face_json),
        ["selected_tau3_face", "tau3_face", "selected_tau"],
        "tau3_face",
    )

    print()
    print("Frozen tau2_auth:", tau2_auth)
    print("Frozen tau2_face:", tau2_face)
    print("Frozen tau3_auth:", tau3_auth)
    print("Frozen tau3_face:", tau3_face)

    # ======================================================
    # Verify G3 transition schema BEFORE Test.
    # ======================================================

    transition_spec = detect_transition_spec(reference_x3)

    # ======================================================
    # Base FAS checkpoint
    # ======================================================

    print()
    print("[FAS] Loading:", fas_checkpoint_path)

    fas_checkpoint = load_checkpoint(fas_checkpoint_path)

    if fas_checkpoint.get("experiment") != ("multistage_static_context"):
        raise RuntimeError("Unexpected FAS experiment.")

    face_input_size = int(fas_checkpoint["face_input_size"])

    context_low_size = int(fas_checkpoint["context_low_input_size"])

    context_high_size = int(fas_checkpoint["context_high_input_size"])

    if (face_input_size, context_low_size, context_high_size) != (224, 112, 224):
        raise RuntimeError("Expected Experiment-B 224/112/224.")

    dev_results = fas_checkpoint["dev_results"]

    theta2 = float(dev_results["stage2"]["threshold"])

    theta3 = float(dev_results["stage3"]["threshold"])

    theta4 = float(dev_results["stage4"]["threshold"])

    print()
    print("FAS DEV thresholds:")
    print("  theta2:", theta2)
    print("  theta3:", theta3)
    print("  theta4:", theta4)

    fas_model = MultiStageContextAuthModel(
        backbone_name=(fas_checkpoint["backbone"]),
        pretrained=False,
        context_dim=int(fas_checkpoint["context_dim"]),
        hidden_dim=int(fas_checkpoint["hidden_dim"]),
        dropout=float(fas_checkpoint["dropout"]),
    )

    fas_model.load_state_dict(fas_checkpoint["model"], strict=True)

    fas_model = fas_model.to(device)

    fas_model.eval()

    # ======================================================
    # Verify face feature dimensions
    # ======================================================

    stage_channels = fas_model.backbone.stage_channels

    print()
    print("Backbone stage channels:", stage_channels)

    # ======================================================
    # Attribute checkpoints
    # ======================================================

    explicit = {
        "stage2": (
            Path(args.stage2_attribute_checkpoint)
            if args.stage2_attribute_checkpoint
            else None
        ),
        "stage3": (
            Path(args.stage3_attribute_checkpoint)
            if args.stage3_attribute_checkpoint
            else None
        ),
        "stage4": (
            Path(args.stage4_attribute_checkpoint)
            if args.stage4_attribute_checkpoint
            else None
        ),
    }

    attribute_paths = {}

    for stage in ["stage2", "stage3", "stage4"]:
        if explicit[stage] is not None:
            attribute_paths[stage] = explicit[stage]

        else:
            attribute_paths[stage] = discover_attribute_checkpoint(
                root=attribute_root, input_dim=(STAGE_INPUT_DIMS[stage]), stage=stage
            )

    attribute_heads = {}

    for stage in ["stage2", "stage3", "stage4"]:
        attribute_heads[stage] = load_attribute_head(
            checkpoint_path=(attribute_paths[stage]),
            stage=stage,
            input_dim=(STAGE_INPUT_DIMS[stage]),
            device=device,
        )

    # ======================================================
    # Gates
    # ======================================================

    (g2_auth_model, g2_auth_mean, g2_auth_std, _) = load_gate(
        checkpoint_path=Path(args.g2_auth_checkpoint),
        gate_class=AuthRiskGate,
        expected_dim=6,
        default_hidden1=32,
        default_hidden2=16,
        device=device,
        name="G2_auth",
    )

    (g2_face_model, g2_face_mean, g2_face_std, _) = load_gate(
        checkpoint_path=Path(args.g2_face_checkpoint),
        gate_class=FaceRiskGate,
        expected_dim=154,
        default_hidden1=64,
        default_hidden2=32,
        device=device,
        name="G2_face",
    )

    (g3_auth_model, g3_auth_mean, g3_auth_std, g3_auth_checkpoint) = load_gate(
        checkpoint_path=Path(args.g3_auth_checkpoint),
        gate_class=AuthRiskGate,
        expected_dim=12,
        default_hidden1=32,
        default_hidden2=16,
        device=device,
        name="G3_auth current_transition_12d",
    )

    if g3_auth_checkpoint.get("candidate_name") != ("current_transition_12d"):
        raise RuntimeError("G3_auth is not current_transition_12d.")

    (g3_face_model, g3_face_mean, g3_face_std, _) = load_gate(
        checkpoint_path=Path(args.g3_face_checkpoint),
        gate_class=FaceRiskGate,
        expected_dim=166,
        default_hidden1=64,
        default_hidden2=32,
        device=device,
        name="G3_face",
    )

    # ======================================================
    # Frozen Face prior
    # ======================================================

    face_prior = load_face_prior(prior_path)

    # ======================================================
    # Dataset normalization
    # ======================================================

    (face_mean, face_std) = fas_model.get_face_input_normalization()

    (context_mean, context_std) = fas_model.get_context_input_normalization()

    # ======================================================
    # Dataset
    # ======================================================

    dataset_class = CelebASpoofMultiScaleContextDataset
    if args.with_attributes:
        from datasets.celeba_spoof_attributes import (
            CelebASpoofMultiScaleContextAttributeDataset,
        )

        dataset_class = CelebASpoofMultiScaleContextAttributeDataset

    test_dataset = dataset_class(
        root=str(root),
        split="test",
        face_input_size=(face_input_size),
        context_low_input_size=(context_low_size),
        context_high_input_size=(context_high_size),
        face_mean=(face_mean),
        face_std=(face_std),
        context_mean=(context_mean),
        context_std=(context_std),
        train=False,
        crop_margin=float(fas_checkpoint["crop_margin"]),
        bbox_reference_size=224,
        bbox_cache_path=str(bbox_cache_path),
    )

    if len(test_dataset) != EXPECTED_TEST_SIZE:
        raise RuntimeError(
            f"Official Test size mismatch: {len(test_dataset)} vs {EXPECTED_TEST_SIZE}"
        )

    invalid_indices = validate_official_test_bbox_report(
        report_path=(bbox_report_path), expected_total_records=(EXPECTED_TEST_SIZE)
    )

    validate_bbox_cache(
        bbox_cache_path=(bbox_cache_path),
        invalid_indices=(invalid_indices),
        total_records=(EXPECTED_TEST_SIZE),
    )

    loader_kwargs = {
        "batch_size": (args.batch_size),
        "shuffle": False,
        "num_workers": (args.num_workers),
        "pin_memory": (device.type == "cuda"),
        "persistent_workers": (args.num_workers > 0),
        "drop_last": False,
    }

    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor

    loader = DataLoader(test_dataset, **loader_kwargs)

    # ======================================================
    # Storage
    # ======================================================

    labels_all = []

    original_index_all = []

    score2_all = []
    score3_all = []
    score4_all = []

    pred2_all = []
    pred3_all = []
    pred4_all = []

    r2_auth_all = []
    r2_face_all = []
    r3_auth_all = []
    r3_face_all = []

    exit_stage_all = []
    final_pred_all = []
    final_score_all = []

    # Attribute final-output buffers
    attr2_logits_all = []
    attr3_logits_all = []
    attr4_logits_all = []

    gt_attributes_all = []
    gt_attribute_valid_all = []

    # ======================================================
    # Official Test inference
    # ======================================================

    print()
    print("=" * 110)
    print("OFFICIAL TEST DYNAMIC CASCADE INFERENCE")
    print("=" * 110)

    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            face = batch["face_image"].to(device, non_blocking=True)

            context_low = batch["context_low_image"].to(device, non_blocking=True)

            context_high = batch["context_high_image"].to(device, non_blocking=True)

            labels = batch["label"].detach().cpu().numpy().astype(np.uint8)

            # --------------------------------------------------
            # Base FAS
            # --------------------------------------------------

            output = fas_model(
                face=face, context_low=context_low, context_high=context_high
            )

            logit2_t = output["stage2_logit"].float()

            logit3_t = output["stage3_logit"].float()

            logit4_t = output["stage4_logit"].float()

            score2_t = torch.sigmoid(logit2_t)

            score3_t = torch.sigmoid(logit3_t)

            score4_t = torch.sigmoid(logit4_t)

            logit2 = logit2_t.cpu().numpy().astype(np.float32)

            logit3 = logit3_t.cpu().numpy().astype(np.float32)

            score2 = score2_t.cpu().numpy().astype(np.float32)

            score3 = score3_t.cpu().numpy().astype(np.float32)

            score4 = score4_t.cpu().numpy().astype(np.float32)

            # --------------------------------------------------
            # Stage predictions use frozen DEV thresholds.
            # --------------------------------------------------

            pred2 = (score2 >= theta2).astype(np.uint8)

            pred3 = (score3 >= theta3).astype(np.uint8)

            pred4 = (score4 >= theta4).astype(np.uint8)

            # --------------------------------------------------
            # Attribute heads use stage face features,
            # exactly matching Formal head training.
            # --------------------------------------------------

            attr2 = attribute_heads["stage2"](output["stage2_face_feature"])

            attr3 = attribute_heads["stage3"](output["stage3_face_feature"])

            attr4 = attribute_heads["stage4"](output["stage4_face_feature"])

            emb2 = attr2["embedding"].float().cpu().numpy().astype(np.float32)

            emb3 = attr3["embedding"].float().cpu().numpy().astype(np.float32)

            attr_logits2 = attr2["logits"].float().cpu().numpy().astype(np.float32)

            attr_logits3 = attr3["logits"].float().cpu().numpy().astype(np.float32)

            attr_logits4 = attr4["logits"].float().cpu().numpy().astype(np.float32)

            # --------------------------------------------------
            # Auth Gate features
            # --------------------------------------------------

            phi2 = build_auth_state(score2, logit2, theta2)

            phi3 = build_auth_state(score3, logit3, theta3)

            transition = build_transition(
                current=phi3, previous=phi2, spec=(transition_spec)
            )

            g3_auth_12d = np.concatenate([phi3, transition], axis=1).astype(np.float32)

            if g3_auth_12d.shape[1] != 12:
                raise RuntimeError("G3_auth feature dim != 12.")

            # --------------------------------------------------
            # Face Gate features
            # --------------------------------------------------

            (x2_face, x3_face, _, _) = build_face_features(
                embedding2=emb2,
                embedding3=emb3,
                logits2=(attr_logits2),
                logits3=(attr_logits3),
                prior=(face_prior),
            )

            # --------------------------------------------------
            # Frozen risk scores
            # --------------------------------------------------

            r2_auth = gate_score(g2_auth_model, phi2, g2_auth_mean, g2_auth_std, device)

            r2_face = gate_score(
                g2_face_model, x2_face, g2_face_mean, g2_face_std, device
            )

            r3_auth = gate_score(
                g3_auth_model, g3_auth_12d, g3_auth_mean, g3_auth_std, device
            )

            r3_face = gate_score(
                g3_face_model, x3_face, g3_face_mean, g3_face_std, device
            )

            # ==================================================
            # Stage 2 and Stage 3 controllers
            # ==================================================

            batch_size = len(labels)
            exit_stage = choose_exit_stage(
                pred2=pred2,
                pred3=pred3,
                r2_auth=r2_auth,
                r2_face=r2_face,
                r3_auth=r3_auth,
                r3_face=r3_face,
                tau2_auth=tau2_auth,
                tau2_face=tau2_face,
                tau3_auth=tau3_auth,
                tau3_face=tau3_face,
            )
            exit2 = exit_stage == 2
            exit3 = exit_stage == 3
            continue3 = exit_stage == 4

            final_pred = np.empty(batch_size, dtype=np.uint8)

            final_score = np.empty(batch_size, dtype=np.float32)

            final_pred[exit2] = pred2[exit2]

            final_score[exit2] = score2[exit2]

            final_pred[exit3] = pred3[exit3]

            final_score[exit3] = score3[exit3]

            final_pred[continue3] = pred4[continue3]

            final_score[continue3] = score4[continue3]

            # --------------------------------------------------
            # Metadata
            # --------------------------------------------------

            if "original_index" in batch:
                original_index = np.asarray(batch["original_index"], dtype=np.int64)

            else:
                offset = (batch_index - 1) * args.batch_size

                original_index = np.arange(offset, offset + batch_size, dtype=np.int64)

            # --------------------------------------------------
            # Optional GT face attributes
            # --------------------------------------------------

            gt_attr = None

            for key in ["face_attributes", "attributes", "attribute_labels"]:
                if key in batch:
                    value = batch[key]

                    if isinstance(value, torch.Tensor):
                        value = value.detach().cpu().numpy()

                    value = np.asarray(value)

                    if value.ndim == 2 and value.shape[1] == NUM_ATTRIBUTES:
                        gt_attr = value.astype(np.uint8)

                        break

            if gt_attr is not None:
                gt_attributes_all.append(gt_attr)

                valid = labels == 0
                if "face_attribute_mask" in batch:
                    valid &= np.asarray(
                        batch["face_attribute_mask"], dtype=bool
                    ).reshape(-1)
                gt_attribute_valid_all.append(valid.astype(np.uint8))

            # --------------------------------------------------
            # Store
            # --------------------------------------------------

            labels_all.append(labels)

            original_index_all.append(original_index)

            score2_all.append(score2)
            score3_all.append(score3)
            score4_all.append(score4)

            pred2_all.append(pred2)
            pred3_all.append(pred3)
            pred4_all.append(pred4)

            r2_auth_all.append(r2_auth)
            r2_face_all.append(r2_face)
            r3_auth_all.append(r3_auth)
            r3_face_all.append(r3_face)

            exit_stage_all.append(exit_stage)

            final_pred_all.append(final_pred)

            final_score_all.append(final_score)

            attr2_logits_all.append(attr_logits2)
            attr3_logits_all.append(attr_logits3)
            attr4_logits_all.append(attr_logits4)

            if batch_index == 1 or batch_index % 100 == 0 or batch_index == len(loader):
                print(f"[TEST] {batch_index}/{len(loader)} batches")

    # ======================================================
    # Concatenate
    # ======================================================

    labels = np.concatenate(labels_all)

    original_index = np.concatenate(original_index_all)

    score2 = np.concatenate(score2_all)

    score3 = np.concatenate(score3_all)

    score4 = np.concatenate(score4_all)

    pred2 = np.concatenate(pred2_all)

    pred3 = np.concatenate(pred3_all)

    pred4 = np.concatenate(pred4_all)

    r2_auth = np.concatenate(r2_auth_all)

    r2_face = np.concatenate(r2_face_all)

    r3_auth = np.concatenate(r3_auth_all)

    r3_face = np.concatenate(r3_face_all)

    exit_stage = np.concatenate(exit_stage_all)

    final_pred = np.concatenate(final_pred_all)

    final_score = np.concatenate(final_score_all)

    attr2_logits = np.concatenate(attr2_logits_all, axis=0)

    attr3_logits = np.concatenate(attr3_logits_all, axis=0)

    attr4_logits = np.concatenate(attr4_logits_all, axis=0)

    n = len(labels)

    if n != EXPECTED_TEST_SIZE:
        raise RuntimeError(f"Test count mismatch: {n} vs {EXPECTED_TEST_SIZE}")

    live_count = int((labels == 0).sum())

    spoof_count = int((labels == 1).sum())

    if live_count != EXPECTED_LIVE:
        raise RuntimeError(f"Live count mismatch: {live_count}")

    if spoof_count != EXPECTED_SPOOF:
        raise RuntimeError(f"Spoof count mismatch: {spoof_count}")

    # ======================================================
    # Metrics
    # ======================================================

    static2_metrics = hard_auth_metrics(labels, pred2)

    static3_metrics = hard_auth_metrics(labels, pred3)

    static4_metrics = hard_auth_metrics(labels, pred4)

    dynamic_metrics = hard_auth_metrics(labels, final_pred)

    dynamic_ranking = ranking_metrics(labels, final_score)

    # ======================================================
    # Path distribution
    # ======================================================

    exit2_mask = exit_stage == 2

    exit3_mask = exit_stage == 3

    stage4_mask = exit_stage == 4

    path_distribution = {}

    for stage, mask in [
        ("stage2", exit2_mask),
        ("stage3", exit3_mask),
        ("stage4", stage4_mask),
    ]:
        path_distribution[stage] = {
            "samples": int(mask.sum()),
            "fraction": float(mask.mean()),
            "live": int((mask & (labels == 0)).sum()),
            "spoof": int((mask & (labels == 1)).sum()),
        }

    # ======================================================
    # Error location
    # ======================================================

    error_mask = final_pred != labels

    attack_error = (labels == 1) & (final_pred == 0)

    bona_error = (labels == 0) & (final_pred == 1)

    error_location = {}

    for stage, mask in [
        ("stage2", exit2_mask),
        ("stage3", exit3_mask),
        ("stage4", stage4_mask),
    ]:
        error_location[stage] = {
            "all_errors": int((mask & error_mask).sum()),
            "spoof_to_live": int((mask & attack_error).sum()),
            "live_to_spoof": int((mask & bona_error).sum()),
        }

    # ======================================================
    # Stage-count compute proxy
    # ======================================================

    average_exit_stage = float(exit_stage.mean())

    normalized_stage_count = average_exit_stage / 4.0

    stage_count_reduction = 1.0 - normalized_stage_count

    compute_proxy = {
        "average_exit_stage": (average_exit_stage),
        "normalized_stage_count_vs_all_stage4": (float(normalized_stage_count)),
        "stage_count_reduction_proxy": (float(stage_count_reduction)),
        "warning": ("This is NOT measured FLOPs, latency, or energy reduction."),
    }

    # ======================================================
    # Optional dynamic Face quality
    # ======================================================

    face_metrics = {"available": False}

    if args.with_attributes and len(gt_attributes_all) != len(labels_all):
        raise RuntimeError("The test annotations do not cover every batch.")
    if gt_attributes_all:
        gt_attributes = np.concatenate(gt_attributes_all, axis=0)

        gt_valid = np.concatenate(gt_attribute_valid_all).astype(bool)

        if len(gt_attributes) == n:
            dynamic_attr_logits = np.empty((n, NUM_ATTRIBUTES), dtype=np.float32)

            dynamic_attr_logits[exit2_mask] = attr2_logits[exit2_mask]

            dynamic_attr_logits[exit3_mask] = attr3_logits[exit3_mask]

            dynamic_attr_logits[stage4_mask] = attr4_logits[stage4_mask]

            dynamic_attr_pred = (dynamic_attr_logits >= 0.0).astype(np.uint8)

            live_rows = gt_valid & (labels == 0)

            operational_live_rows = live_rows & (final_pred == 0)

            # Public release bridge to scripts.evaluate_attribute_predictions.
            if args.with_attributes:
                if int(live_rows.sum()) != EXPECTED_LIVE:
                    raise RuntimeError("Missing attribute labels on genuine test rows.")
                np.savez_compressed(
                    output_dir / "official_test_attribute_predictions.npz",
                    attribute_gt=gt_attributes[live_rows],
                    exit_stage=exit_stage[live_rows],
                    final_fas_prediction=final_pred[live_rows],
                    stage2_attribute_probability=sigmoid_np(attr2_logits[live_rows]),
                    stage3_attribute_probability=sigmoid_np(attr3_logits[live_rows]),
                    stage4_attribute_probability=sigmoid_np(attr4_logits[live_rows]),
                    dynamic_attribute_probability=sigmoid_np(
                        dynamic_attr_logits[live_rows]
                    ),
                )

            def face_error_summary(mask):

                if int(mask.sum()) == 0:
                    return None

                error = (dynamic_attr_pred[mask] != gt_attributes[mask]).astype(
                    np.float32
                )

                per_sample = error.mean(axis=1)

                return {
                    "samples": int(mask.sum()),
                    "mean_attribute_error": float(error.mean()),
                    "mean_sample_face_risk": float(per_sample.mean()),
                    "median_sample_face_risk": float(np.median(per_sample)),
                }

            face_metrics = {
                "available": True,
                "gt_live": (face_error_summary(live_rows)),
                "gt_live_finally_accepted_live": (
                    face_error_summary(operational_live_rows)
                ),
            }

    # ======================================================
    # Save per-sample CSV
    # ======================================================

    result_df = pd.DataFrame(
        {
            "original_index": (original_index),
            "label": (labels),
            "stage2_score": (score2),
            "stage2_prediction": (pred2),
            "stage3_score": (score3),
            "stage3_prediction": (pred3),
            "stage4_score": (score4),
            "stage4_prediction": (pred4),
            "g2_auth_risk": (r2_auth),
            "g2_face_risk": (r2_face),
            "g3_auth_risk": (r3_auth),
            "g3_face_risk": (r3_face),
            "exit_stage": (exit_stage),
            "final_score": (final_score),
            "final_prediction": (final_pred),
            "correct": (final_pred == labels).astype(np.uint8),
        }
    )

    csv_path = output_dir / "official_test_dynamic_predictions.csv"

    result_df.to_csv(csv_path, index=False)

    # ======================================================
    # Save compact NPZ
    # ======================================================

    np.savez_compressed(
        output_dir / "official_test_dynamic_scores.npz",
        original_index=(original_index),
        label=(labels),
        stage2_score=(score2),
        stage3_score=(score3),
        stage4_score=(score4),
        g2_auth_risk=(r2_auth),
        g2_face_risk=(r2_face),
        g3_auth_risk=(r3_auth),
        g3_face_risk=(r3_face),
        exit_stage=(exit_stage),
        final_score=(final_score),
        final_prediction=(final_pred),
    )

    # ======================================================
    # Summary
    # ======================================================

    summary = {
        "experiment": ("formal_k3_dynamic_early_exit_official_test"),
        "protocol": (
            "Independent CelebA-Spoof Official Test; "
            "all four gate models and all four gate "
            "thresholds frozen before Test evaluation."
        ),
        "test_samples": int(n),
        "test_live": int(live_count),
        "test_spoof": int(spoof_count),
        "fas_dev_thresholds": {
            "stage2": float(theta2),
            "stage3": float(theta3),
            "stage4": float(theta4),
        },
        "gate_thresholds": {
            "tau2_auth": float(tau2_auth),
            "tau2_face": float(tau2_face),
            "tau3_auth": float(tau3_auth),
            "tau3_face": float(tau3_face),
        },
        "g3_auth": {
            "candidate": ("current_transition_12d"),
            "transition_schema": (transition_spec),
            "reference_schema_source": str(reference_x3),
        },
        "auth": {
            "static_stage2": (static2_metrics),
            "static_stage3": (static3_metrics),
            "static_stage4": (static4_metrics),
            "dynamic": (dynamic_metrics),
            "dynamic_ranking_diagnostic": (dynamic_ranking),
            "dynamic_error_location": (error_location),
        },
        "path_distribution": (path_distribution),
        "compute_proxy": (compute_proxy),
        "face": (face_metrics),
        "attribute_checkpoints": {
            key: str(value) for key, value in attribute_paths.items()
        },
        "important_notes": [
            ("No Test threshold tuning is performed."),
            (
                "Formal dynamic APCER/BPCER/ACER "
                "are computed from routed hard decisions."
            ),
            (
                "The routed-score AUC/EER is a "
                "ranking diagnostic because the cascade "
                "uses stage-specific FAS thresholds."
            ),
            (
                "The stage-count efficiency result is "
                "a compute proxy only; this script still "
                "executes the full backbone for every "
                "sample to obtain counterfactual "
                "Stage2/3/4 outputs."
            ),
        ],
    }

    summary_path = output_dir / "official_test_dynamic_summary.json"

    save_json(summary_path, summary)

    # ======================================================
    # Console
    # ======================================================

    print()
    print("=" * 110)
    print("DYNAMIC EARLY-EXIT OFFICIAL TEST COMPLETE")
    print("=" * 110)

    print()
    print("Frozen gates:")
    print("  tau2_auth =", tau2_auth)
    print("  tau2_face =", tau2_face)
    print("  tau3_auth =", tau3_auth)
    print("  tau3_face =", tau3_face)

    print()
    print("PATH DISTRIBUTION")

    for stage in ["stage2", "stage3", "stage4"]:
        result = path_distribution[stage]

        print(f"  {stage}: {result['samples']} ({result['fraction']:.6f})")

    print()
    print("STATIC STAGE4")

    print("  Accuracy =", f"{static4_metrics['accuracy']:.9f}")

    print("  APCER    =", f"{static4_metrics['apcer']:.9f}")

    print("  BPCER    =", f"{static4_metrics['bpcer']:.9f}")

    print("  ACER     =", f"{static4_metrics['acer']:.9f}")

    print()
    print("DYNAMIC CASCADE")

    print("  Accuracy =", f"{dynamic_metrics['accuracy']:.9f}")

    print("  APCER    =", f"{dynamic_metrics['apcer']:.9f}")

    print("  BPCER    =", f"{dynamic_metrics['bpcer']:.9f}")

    print("  ACER     =", f"{dynamic_metrics['acer']:.9f}")

    print("  AUC*     =", f"{dynamic_ranking['auc']:.9f}")

    print("  EER*     =", f"{dynamic_ranking['eer']:.9f}")

    print()
    print("ERROR LOCATION")

    for stage in ["stage2", "stage3", "stage4"]:
        result = error_location[stage]

        print(
            f"  {stage}: "
            f"errors={result['all_errors']}, "
            f"S->L={result['spoof_to_live']}, "
            f"L->S={result['live_to_spoof']}"
        )

    print()
    print("STAGE-COUNT COMPUTE PROXY")

    print("  Average exit stage =", compute_proxy["average_exit_stage"])

    print(
        "  Normalized vs all-S4 =",
        compute_proxy["normalized_stage_count_vs_all_stage4"],
    )

    print("  Reduction proxy =", compute_proxy["stage_count_reduction_proxy"])

    if face_metrics.get("available", False):
        print()
        print("FACE QUALITY")

        print("  GT Live:", face_metrics["gt_live"])

        print(
            "  GT Live finally accepted Live:",
            face_metrics["gt_live_finally_accepted_live"],
        )

    else:
        print()
        print("FACE QUALITY:")
        print(
            "  GT attribute tensor was not exposed "
            "by the dataset batch; routing itself "
            "was still evaluated normally."
        )

    print()
    print("Saved:")
    print(" ", csv_path)
    print(" ", summary_path)
    print(" ", output_dir / "official_test_dynamic_scores.npz")


if __name__ == "__main__":
    main()
