from __future__ import annotations

# ==========================================================
# Project root bootstrap
# ==========================================================

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ==========================================================
# Imports
# ==========================================================

import argparse
import csv
import json
import random
import time
from itertools import islice
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from sklearn.metrics import average_precision_score, roc_auc_score

from torch.utils.data import DataLoader, Dataset

from tqdm.auto import tqdm

from datasets.celeba_spoof_attributes import (
    FACE_ATTRIBUTE_NAMES,
    NUM_FACE_ATTRIBUTES,
    CelebASpoofMultiScaleContextAttributeDataset,
)

from engine.multistage_protocol import oof_provenance
from models.auth_multistage_context import MultiStageContextAuthModel

from models.face_attribute_heads import MultiStageFaceAttributeHeads


# ==========================================================
# Reproducibility
# ==========================================================


def seed_everything(seed: int) -> None:
    seed = int(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================================
# Limited-run candidate-index selection
# ==========================================================


def select_limited_candidate_indices(
    *,
    indices: np.ndarray,
    max_batches: Optional[int],
    batch_size: int,
    multiplier: float,
    seed: int,
    name: str,
) -> np.ndarray:

    indices = np.asarray(indices, dtype=np.int64)

    if max_batches is None:
        return indices

    if max_batches <= 0:
        raise ValueError(f"{name}: max_batches must be > 0.")

    if batch_size <= 0:
        raise ValueError(f"{name}: batch_size must be > 0.")

    if multiplier <= 1.0:
        raise ValueError("limited-index-multiplier must be > 1.0.")

    requested_count = int(np.ceil(max_batches * batch_size * multiplier))

    candidate_count = min(len(indices), requested_count)

    rng = np.random.default_rng(seed)

    selected = rng.choice(indices, size=candidate_count, replace=False)

    selected = np.sort(selected)

    print(
        f"[Limited Dataset] {name}: {len(indices)} -> {len(selected)} candidate records"
    )

    return selected


# ==========================================================
# Live-only Attribute Dataset View
# ==========================================================


class FaceAttributeTrainingView(Dataset):
    def __init__(self, base_dataset, local_indices):

        self.base_dataset = base_dataset

        self.local_indices = np.asarray(local_indices, dtype=np.int64)

        if self.local_indices.ndim != 1:
            raise ValueError("local_indices must be 1-D.")

        if len(self.local_indices) == 0:
            raise ValueError("FaceAttributeTrainingView cannot be empty.")

    def __len__(self) -> int:
        return len(self.local_indices)

    def __getitem__(self, index: int):

        local_index = int(self.local_indices[index])

        sample = self.base_dataset[local_index]

        return {
            "face_image": (sample["face_image"]),
            "face_attributes": (sample["face_attributes"]),
            "face_attribute_mask": (sample["face_attribute_mask"]),
        }


# ==========================================================
# Original-B checkpoint guard
# ==========================================================


def validate_baseline_b_checkpoint(
    checkpoint: dict, *, require_original_b: bool = False
) -> None:

    required_keys = [
        "model",
        "backbone",
        "context_dim",
        "hidden_dim",
        "dropout",
        "face_input_size",
        "context_low_input_size",
        "context_high_input_size",
        "crop_margin",
        "dev_results",
    ]

    for key in required_keys:
        if key not in checkpoint:
            raise KeyError(f"Baseline checkpoint missing required field: {key}")

    configuration = (
        int(checkpoint["face_input_size"]),
        int(checkpoint["context_low_input_size"]),
        int(checkpoint["context_high_input_size"]),
    )

    expected_configuration = (224, 112, 224)

    if configuration != expected_configuration:
        raise RuntimeError(
            "Checkpoint configuration does not "
            "match original Experiment B.\n"
            f"Expected: {expected_configuration}\n"
            f"Actual:   {configuration}"
        )

    expected_thresholds = {"stage2": 0.672, "stage3": 0.001, "stage4": 0.891}

    dev_results = checkpoint["dev_results"]

    for stage, expected in expected_thresholds.items():
        if stage not in dev_results:
            raise KeyError(f"dev_results missing {stage}.")

        if "threshold" not in dev_results[stage]:
            raise KeyError(f"{stage} missing threshold.")

        actual = float(dev_results[stage]["threshold"])

        if not np.isfinite(actual) or not 0.0 <= actual <= 1.0:
            raise ValueError(f"{stage} has an invalid DEV threshold: {actual}")
        if require_original_b and abs(actual - expected) > 1e-6:
            raise RuntimeError(
                "Checkpoint threshold fingerprint "
                "does not match Original B.\n"
                f"{stage}: "
                f"expected={expected}, "
                f"actual={actual}"
            )


# ==========================================================
# Frozen Experiment-B model
# ==========================================================


def build_frozen_baseline(checkpoint: dict, device: torch.device):

    model = MultiStageContextAuthModel(
        backbone_name=(checkpoint["backbone"]),
        pretrained=False,
        context_dim=int(checkpoint["context_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        dropout=float(checkpoint["dropout"]),
    )

    load_result = model.load_state_dict(checkpoint["model"], strict=True)

    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            "Strict Baseline-B loading failed.\n"
            f"Missing={load_result.missing_keys}\n"
            f"Unexpected="
            f"{load_result.unexpected_keys}"
        )

    for parameter in model.parameters():
        parameter.requires_grad = False

    model.eval()
    model = model.to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if trainable != 0:
        raise RuntimeError("Baseline B is not fully frozen.")

    return model


# ==========================================================
# Frozen Face feature extraction
# ==========================================================


def extract_frozen_face_features(base_model, face: torch.Tensor):

    with torch.no_grad():
        stage_features = base_model.backbone(face)

        f2 = base_model._global_pool(stage_features["stage2"])

        f3 = base_model._global_pool(stage_features["stage3"])

        f4 = base_model._global_pool(stage_features["stage4"])

    return (f2, f3, f4)


# ==========================================================
# Attribute class imbalance
# ==========================================================


def compute_pos_weight(attributes: np.ndarray, cap: float):

    attributes = np.asarray(attributes, dtype=np.float64)

    if attributes.ndim != 2 or attributes.shape[1] != NUM_FACE_ATTRIBUTES:
        raise ValueError(f"Expected attribute matrix [N, 40], got {attributes.shape}.")

    num_samples = int(attributes.shape[0])

    positive = attributes.sum(axis=0)

    negative = num_samples - positive

    if np.any(positive <= 0):
        bad = np.where(positive <= 0)[0]

        raise RuntimeError(
            f"Attributes with zero positive training samples: {bad.tolist()}"
        )

    if np.any(negative <= 0):
        bad = np.where(negative <= 0)[0]

        raise RuntimeError(
            f"Attributes with zero negative training samples: {bad.tolist()}"
        )

    raw_weight = negative / positive

    if cap > 0:
        used_weight = np.minimum(raw_weight, float(cap))

    else:
        used_weight = raw_weight.copy()

    return (
        positive.astype(np.int64),
        negative.astype(np.int64),
        raw_weight.astype(np.float32),
        used_weight.astype(np.float32),
    )


# ==========================================================
# Masked BCE
# ==========================================================


def masked_attribute_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor,
) -> torch.Tensor:

    if logits.shape != targets.shape:
        raise RuntimeError(
            "Attribute logits/targets "
            "shape mismatch: "
            f"{tuple(logits.shape)} vs "
            f"{tuple(targets.shape)}"
        )

    if logits.ndim != 2:
        raise RuntimeError("Attribute logits must be [B, K].")

    if logits.shape[1] != NUM_FACE_ATTRIBUTES:
        raise RuntimeError("Expected 40 attribute logits.")

    if mask.ndim != 1:
        raise RuntimeError("Attribute mask must be [B].")

    element_loss = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight, reduction="none"
    )

    expanded_mask = mask.float()[:, None]

    denominator = expanded_mask.sum() * NUM_FACE_ATTRIBUTES

    if denominator.item() <= 0:
        raise RuntimeError("Batch contains no valid attribute supervision.")

    return (element_loss * expanded_mask).sum() / denominator


# ==========================================================
# Metrics
# ==========================================================


def compute_attribute_metrics(targets: np.ndarray, scores: np.ndarray):

    targets = np.asarray(targets, dtype=np.int64)

    scores = np.asarray(scores, dtype=np.float64)

    if targets.shape != scores.shape:
        raise ValueError("targets/scores shape mismatch.")

    if targets.ndim != 2 or targets.shape[1] != NUM_FACE_ATTRIBUTES:
        raise ValueError("Expected [N, 40] targets.")

    if not np.isfinite(scores).all():
        raise RuntimeError("Attribute scores contain non-finite values.")

    predictions = (scores >= 0.5).astype(np.int64)

    per_attribute = []

    auc_values = []
    ap_values = []
    balanced_values = []
    f1_values = []

    for k in range(NUM_FACE_ATTRIBUTES):
        y = targets[:, k]
        s = scores[:, k]
        p = predictions[:, k]

        positives = int((y == 1).sum())

        negatives = int((y == 0).sum())

        if positives > 0 and negatives > 0:
            auc = float(roc_auc_score(y, s))

            ap = float(average_precision_score(y, s))

        else:
            auc = float("nan")
            ap = float("nan")

        tp = int(((p == 1) & (y == 1)).sum())

        tn = int(((p == 0) & (y == 0)).sum())

        fp = int(((p == 1) & (y == 0)).sum())

        fn = int(((p == 0) & (y == 1)).sum())

        positive_recall = tp / positives if positives > 0 else float("nan")

        negative_recall = tn / negatives if negatives > 0 else float("nan")

        balanced_accuracy = 0.5 * (positive_recall + negative_recall)

        f1_denominator = 2 * tp + fp + fn

        f1 = 2 * tp / f1_denominator if f1_denominator > 0 else 0.0

        auc_values.append(auc)
        ap_values.append(ap)
        balanced_values.append(balanced_accuracy)
        f1_values.append(f1)

        per_attribute.append(
            {
                "index": int(k),
                "attribute": (FACE_ATTRIBUTE_NAMES[k]),
                "positive": positives,
                "negative": negatives,
                "positive_rate": float(positives / (positives + negatives)),
                "auc": auc,
                "average_precision": ap,
                "positive_recall_at_0.5": (float(positive_recall)),
                "negative_recall_at_0.5": (float(negative_recall)),
                "balanced_accuracy_at_0.5": (float(balanced_accuracy)),
                "f1_at_0.5": float(f1),
            }
        )

    aggregate = {
        "macro_auc": float(np.nanmean(auc_values)),
        "macro_average_precision": float(np.nanmean(ap_values)),
        "mean_balanced_accuracy_at_0.5": (float(np.nanmean(balanced_values))),
        "macro_f1_at_0.5": float(np.nanmean(f1_values)),
        "bit_accuracy_at_0.5": float((predictions == targets).mean()),
        "num_samples": int(targets.shape[0]),
    }

    return (aggregate, per_attribute)


# ==========================================================
# Train one epoch
# ==========================================================


def train_one_epoch(
    *,
    base_model,
    attribute_heads,
    dataloader,
    optimizer,
    pos_weight,
    device,
    stage_weights,
    scaler,
    amp,
    grad_clip,
    epoch,
    log_interval,
    max_batches: Optional[int] = None,
):

    base_model.eval()
    attribute_heads.train()

    running = {
        "total_loss": 0.0,
        "stage2_loss": 0.0,
        "stage3_loss": 0.0,
        "stage4_loss": 0.0,
        "stage2_correct_bits": 0,
        "stage3_correct_bits": 0,
        "stage4_correct_bits": 0,
        "num_samples": 0,
        "num_batches": 0,
    }

    full_batch_count = len(dataloader)

    if max_batches is None:
        planned_batch_count = full_batch_count

        data_iterator = iter(dataloader)

    else:
        planned_batch_count = min(full_batch_count, int(max_batches))

        data_iterator = islice(dataloader, planned_batch_count)

    progress = tqdm(
        data_iterator,
        total=planned_batch_count,
        desc=f"Train Epoch {epoch:02d}",
        dynamic_ncols=True,
        leave=True,
        mininterval=0.5,
    )

    for batch_index, batch in enumerate(progress, start=1):
        face = batch["face_image"].to(device, non_blocking=True)

        targets = batch["face_attributes"].to(device, non_blocking=True).float()

        mask = batch["face_attribute_mask"].to(device, non_blocking=True).float()

        if not bool(torch.all(mask > 0.5).item()):
            raise RuntimeError(
                "Live-only Attribute DataLoader contains masked samples."
            )

        optimizer.zero_grad(set_to_none=True)

        autocast_enabled = bool(amp) and device.type == "cuda"

        with torch.autocast(device_type=device.type, enabled=autocast_enabled):
            (f2, f3, f4) = extract_frozen_face_features(base_model, face)

            output = attribute_heads(
                stage2_face_feature=f2, stage3_face_feature=f3, stage4_face_feature=f4
            )

            logits2 = output["stage2_attribute_logits"]

            logits3 = output["stage3_attribute_logits"]

            logits4 = output["stage4_attribute_logits"]

            loss2 = masked_attribute_bce(logits2, targets, mask, pos_weight)

            loss3 = masked_attribute_bce(logits3, targets, mask, pos_weight)

            loss4 = masked_attribute_bce(logits4, targets, mask, pos_weight)

            total_loss = (
                stage_weights[0] * loss2
                + stage_weights[1] * loss3
                + stage_weights[2] * loss4
            )

        if not torch.isfinite(total_loss):
            raise RuntimeError(
                f"Non-finite training loss.\nepoch={epoch}, batch={batch_index}"
            )

        # --------------------------------------------------
        # Backward
        # --------------------------------------------------

        if scaler is not None:
            scaler.scale(total_loss).backward()

            scaler.unscale_(optimizer)

            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    attribute_heads.parameters(), max_norm=float(grad_clip)
                )

            scaler.step(optimizer)

            scaler.update()

        else:
            total_loss.backward()

            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    attribute_heads.parameters(), max_norm=float(grad_clip)
                )

            optimizer.step()

        # --------------------------------------------------
        # Statistics
        # --------------------------------------------------

        batch_size = int(targets.shape[0])

        with torch.no_grad():
            target_bool = targets >= 0.5

            pred2 = torch.sigmoid(logits2.float()) >= 0.5

            pred3 = torch.sigmoid(logits3.float()) >= 0.5

            pred4 = torch.sigmoid(logits4.float()) >= 0.5

            correct2 = int((pred2 == target_bool).sum().item())

            correct3 = int((pred3 == target_bool).sum().item())

            correct4 = int((pred4 == target_bool).sum().item())

        running["total_loss"] += float(total_loss.item()) * batch_size

        running["stage2_loss"] += float(loss2.item()) * batch_size

        running["stage3_loss"] += float(loss3.item()) * batch_size

        running["stage4_loss"] += float(loss4.item()) * batch_size

        running["stage2_correct_bits"] += correct2

        running["stage3_correct_bits"] += correct3

        running["stage4_correct_bits"] += correct4

        running["num_samples"] += batch_size

        running["num_batches"] += 1

        # --------------------------------------------------
        # tqdm postfix
        #
        # Progress itself updates every batch.
        # Postfix only refreshes every log_interval batches
        # to reduce terminal overhead.
        # --------------------------------------------------

        if (
            batch_index == 1
            or batch_index % log_interval == 0
            or batch_index == planned_batch_count
        ):
            avg_loss = running["total_loss"] / running["num_samples"]

            progress.set_postfix(
                loss=(f"{total_loss.item():.4f}"),
                avg=(f"{avg_loss:.4f}"),
                L2=(f"{loss2.item():.4f}"),
                L3=(f"{loss3.item():.4f}"),
                L4=(f"{loss4.item():.4f}"),
                lr=(f"{optimizer.param_groups[0]['lr']:.2e}"),
            )

    progress.close()

    num_samples = int(running["num_samples"])

    num_batches = int(running["num_batches"])

    if num_samples <= 0 or num_batches <= 0:
        raise RuntimeError("Training processed zero samples/batches.")

    total_bits = num_samples * NUM_FACE_ATTRIBUTES

    return {
        "loss": (running["total_loss"] / num_samples),
        "stage2_loss": (running["stage2_loss"] / num_samples),
        "stage3_loss": (running["stage3_loss"] / num_samples),
        "stage4_loss": (running["stage4_loss"] / num_samples),
        "stage2_bit_accuracy_at_0.5": (running["stage2_correct_bits"] / total_bits),
        "stage3_bit_accuracy_at_0.5": (running["stage3_correct_bits"] / total_bits),
        "stage4_bit_accuracy_at_0.5": (running["stage4_correct_bits"] / total_bits),
        "num_samples": (num_samples),
        "num_batches": (num_batches),
    }


# ==========================================================
# DEV evaluation
# ==========================================================


@torch.no_grad()
def evaluate(
    *,
    base_model,
    attribute_heads,
    dataloader,
    pos_weight,
    device,
    stage_weights,
    amp,
    max_batches: Optional[int] = None,
):

    base_model.eval()
    attribute_heads.eval()

    targets_all = []

    score2_all = []
    score3_all = []
    score4_all = []

    loss_sums = {"total": 0.0, "stage2": 0.0, "stage3": 0.0, "stage4": 0.0}

    num_samples = 0
    num_batches = 0

    full_batch_count = len(dataloader)

    if max_batches is None:
        planned_batch_count = full_batch_count

        data_iterator = iter(dataloader)

    else:
        planned_batch_count = min(full_batch_count, int(max_batches))

        data_iterator = islice(dataloader, planned_batch_count)

    progress = tqdm(
        data_iterator,
        total=planned_batch_count,
        desc="DEV",
        dynamic_ncols=True,
        leave=False,
        mininterval=0.5,
    )

    for batch in progress:
        face = batch["face_image"].to(device, non_blocking=True)

        targets = batch["face_attributes"].to(device, non_blocking=True).float()

        mask = batch["face_attribute_mask"].to(device, non_blocking=True).float()

        if not bool(torch.all(mask > 0.5).item()):
            raise RuntimeError("DEV Live-only DataLoader contains masked samples.")

        autocast_enabled = bool(amp) and device.type == "cuda"

        with torch.autocast(device_type=device.type, enabled=autocast_enabled):
            (f2, f3, f4) = extract_frozen_face_features(base_model, face)

            output = attribute_heads(
                stage2_face_feature=f2, stage3_face_feature=f3, stage4_face_feature=f4
            )

            logits2 = output["stage2_attribute_logits"]

            logits3 = output["stage3_attribute_logits"]

            logits4 = output["stage4_attribute_logits"]

            loss2 = masked_attribute_bce(logits2, targets, mask, pos_weight)

            loss3 = masked_attribute_bce(logits3, targets, mask, pos_weight)

            loss4 = masked_attribute_bce(logits4, targets, mask, pos_weight)

            total_loss = (
                stage_weights[0] * loss2
                + stage_weights[1] * loss3
                + stage_weights[2] * loss4
            )

        batch_size = int(targets.shape[0])

        loss_sums["total"] += float(total_loss.item()) * batch_size

        loss_sums["stage2"] += float(loss2.item()) * batch_size

        loss_sums["stage3"] += float(loss3.item()) * batch_size

        loss_sums["stage4"] += float(loss4.item()) * batch_size

        num_samples += batch_size
        num_batches += 1

        targets_all.append(targets.cpu().numpy().astype(np.int64))

        score2_all.append(torch.sigmoid(logits2.float()).cpu().numpy())

        score3_all.append(torch.sigmoid(logits3.float()).cpu().numpy())

        score4_all.append(torch.sigmoid(logits4.float()).cpu().numpy())

        progress.set_postfix(loss=(f"{total_loss.item():.4f}"))

    progress.close()

    if num_samples <= 0 or num_batches <= 0:
        raise RuntimeError("DEV processed zero samples/batches.")

    targets_all = np.concatenate(targets_all, axis=0)

    scores = {
        "stage2": np.concatenate(score2_all, axis=0),
        "stage3": np.concatenate(score3_all, axis=0),
        "stage4": np.concatenate(score4_all, axis=0),
    }

    results = {}
    per_attribute = {}

    for stage in ["stage2", "stage3", "stage4"]:
        (aggregate, detail) = compute_attribute_metrics(targets_all, scores[stage])

        results[stage] = aggregate
        per_attribute[stage] = detail

    results["loss"] = {
        "total": (loss_sums["total"] / num_samples),
        "stage2": (loss_sums["stage2"] / num_samples),
        "stage3": (loss_sums["stage3"] / num_samples),
        "stage4": (loss_sums["stage4"] / num_samples),
        "num_samples": int(num_samples),
        "num_batches": int(num_batches),
    }

    return (results, per_attribute)


# ==========================================================
# Save helpers
# ==========================================================


def save_json(path: Path, data) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_csv(path: Path, rows: List[dict]) -> None:

    if len(rows) == 0:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))

        writer.writeheader()
        writer.writerows(rows)


# ==========================================================
# Main
# ==========================================================


def attribute_training_split(split_path, bbox_cache_path, checkpoint, fold_id=None):
    """Restrict supervision to the exact rows available to the frozen model.

    The final model uses the original Train / DEV split, minus invalid boxes.
    For a temporary model, its fold identity and both row hashes must match.
    No held-out subject may be used for fitting or selecting attribute heads.
    """
    cache = np.load(bbox_cache_path, mmap_mode="r", allow_pickle=False)
    if cache.ndim != 2 or cache.shape[1] != 4:
        raise ValueError("Expected an annotation-aligned [N, 4] bbox cache.")
    valid = np.isfinite(cache).all(axis=1) & (cache[:, 2:] > 0).all(axis=1)
    with np.load(split_path, allow_pickle=False) as split:
        if fold_id is None:
            if (
                "oof_fold" in checkpoint
                or checkpoint.get("experiment") == "oof_temporary_b"
            ):
                raise ValueError("A temporary checkpoint requires --fold-id.")
            train = split["train_idx"].astype(np.int64)
            dev = split["dev_idx"].astype(np.int64)
            if not np.array_equal(
                np.sort(np.concatenate((train, dev))), np.arange(len(cache))
            ):
                raise ValueError(
                    "The split must partition the full annotation-aligned cache."
                )
            return train[valid[train]], dev[valid[dev]], {}

        train = split[f"fold{fold_id}_train_idx"].astype(np.int64)
        held = split[f"fold{fold_id}_holdout_idx"].astype(np.int64)
        dev = split["valid_original_dev_idx"].astype(np.int64)
        original = split["valid_original_train_idx"].astype(np.int64)
        if not np.array_equal(
            np.sort(np.concatenate((train, held))), np.sort(original)
        ):
            raise ValueError(
                "Train and held-out rows must partition the original valid Train split."
            )
        if not np.array_equal(
            np.sort(np.concatenate((original, dev))), np.flatnonzero(valid)
        ):
            raise ValueError(
                "OOF rows do not partition the valid annotation-aligned cache."
            )
        metadata = oof_provenance(fold_id, train, dev)
        for key, value in metadata.items():
            if checkpoint.get(key) != value:
                raise ValueError(
                    f"Frozen checkpoint has a missing or mismatched {key}. Train this fold first."
                )
        return train, dev, {**metadata, "oof_folds_path": str(split_path)}


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Train Stage2/3/4 Face Attribute Heads on a frozen Experiment-B checkpoint."
        )
    )

    # ======================================================
    # Paths
    # ======================================================

    parser.add_argument("--root", type=str, default="data/CelebA-Spoof")

    parser.add_argument(
        "--base-checkpoint",
        help="Defaults to the corresponding full or temporary checkpoint.",
    )
    parser.add_argument(
        "--fold-id",
        type=int,
        help="Fit on one temporary training fold and the original DEV split.",
    )
    parser.add_argument(
        "--oof-folds-path", help="OOF partition NPZ. Requires --fold-id."
    )
    parser.add_argument("--split-path", help="Train/DEV NPZ for full model fitting.")
    parser.add_argument(
        "--bbox-cache-path",
        type=str,
        default=("outputs/bbox_cache/celeba_spoof_train_bbox.npy"),
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        help="Defaults to the corresponding full or temporary attribute directory.",
    )

    # ======================================================
    # Architecture
    # ======================================================

    parser.add_argument("--projection-dim", type=int, default=128)

    parser.add_argument("--attribute-dropout", type=float, default=0.10)

    # ======================================================
    # Training
    # ======================================================

    parser.add_argument("--epochs", type=int, default=12)

    parser.add_argument("--batch-size", type=int, default=128)

    parser.add_argument("--lr", type=float, default=1e-3)

    parser.add_argument("--weight-decay", type=float, default=1e-4)

    parser.add_argument("--pos-weight-cap", type=float, default=20.0)

    parser.add_argument("--grad-clip", type=float, default=5.0)

    parser.add_argument("--stage2-weight", type=float, default=1.0 / 3.0)

    parser.add_argument("--stage3-weight", type=float, default=1.0 / 3.0)

    parser.add_argument("--stage4-weight", type=float, default=1.0 / 3.0)

    parser.add_argument("--early-stop-patience", type=int, default=4)

    # ======================================================
    # Limited / dry-run
    # ======================================================

    parser.add_argument("--max-train-batches", type=int, default=None)

    parser.add_argument("--max-dev-batches", type=int, default=None)

    parser.add_argument("--limited-index-multiplier", type=float, default=4.0)

    # ======================================================
    # Loader
    # ======================================================

    parser.add_argument("--num-workers", type=int, default=16)

    parser.add_argument("--prefetch-factor", type=int, default=2)

    # ======================================================
    # Runtime
    # ======================================================

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--amp", action="store_true")

    parser.add_argument(
        "--log-interval",
        type=int,
        default=20,
        help=(
            "How often to refresh detailed tqdm postfix. "
            "Progress bar itself updates every batch."
        ),
    )

    parser.add_argument(
        "--require-original-b",
        action="store_true",
        help="Also check DEV thresholds against the original Experiment B fingerprint.",
    )
    args = parser.parse_args()
    if args.fold_id is None:
        if args.oof_folds_path:
            parser.error("--oof-folds-path requires --fold-id.")
        args.split_path = args.split_path or "outputs/splits/train_dev.npz"
        args.output_dir = args.output_dir or "outputs/face_attribute_heads_B_seed42"
        base_dir = Path(
            "outputs/multistage_context_112_112_224_efficientformerv2_s0_seed42"
        )
    else:
        if args.fold_id < 0 or args.split_path or args.require_original_b:
            parser.error(
                "Use a non-negative --fold-id with --oof-folds-path and a temporary checkpoint."
            )
        base_dir = Path(f"outputs/oof_gate_B_seed42/temporary_b/fold{args.fold_id}")
        args.split_path = args.oof_folds_path or "outputs/splits/oof.npz"
        args.output_dir = args.output_dir or str(base_dir / "attributes")
    args.base_checkpoint = args.base_checkpoint or str(
        base_dir / "checkpoints" / "best_auc.pt"
    )

    # ======================================================
    # Validation
    # ======================================================

    if args.epochs <= 0:
        raise ValueError("epochs must be positive.")

    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive.")

    if args.lr <= 0:
        raise ValueError("lr must be positive.")

    if args.num_workers < 0:
        raise ValueError("num-workers cannot be negative.")

    if args.log_interval <= 0:
        raise ValueError("log-interval must be positive.")

    if args.max_train_batches is not None and args.max_train_batches <= 0:
        raise ValueError("max-train-batches must be > 0.")

    if args.max_dev_batches is not None and args.max_dev_batches <= 0:
        raise ValueError("max-dev-batches must be > 0.")

    stage_weights = (
        float(args.stage2_weight),
        float(args.stage3_weight),
        float(args.stage4_weight),
    )

    if any(weight < 0 for weight in stage_weights):
        raise ValueError("Stage weights cannot be negative.")

    if abs(sum(stage_weights) - 1.0) > 1e-8:
        raise ValueError("Stage weights must sum to 1.0.")

    # ======================================================
    # Runtime
    # ======================================================

    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.amp and device.type != "cuda":
        raise RuntimeError("--amp requires CUDA.")

    limited_batch_mode = (
        args.max_train_batches is not None or args.max_dev_batches is not None
    )

    print()
    print("=" * 100)
    print("RUNTIME")
    print("=" * 100)

    print("Device:", device)

    if device.type == "cuda":
        print("CUDA device:", torch.cuda.get_device_name(0))

    print("AMP:", args.amp)

    print("Seed:", args.seed)

    print("Max train batches:", args.max_train_batches)

    print("Max DEV batches:", args.max_dev_batches)

    if limited_batch_mode:
        print("[Mode] LIMITED-BATCH / DRY-RUN")
    else:
        print("[Mode] FULL TRAINING")

    # ======================================================
    # Output
    # ======================================================

    output_dir = Path(args.output_dir)

    checkpoint_dir = output_dir / "checkpoints"

    metrics_dir = output_dir / "metrics"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    metrics_dir.mkdir(parents=True, exist_ok=True)

    # ======================================================
    # Baseline checkpoint
    # ======================================================

    base_checkpoint_path = Path(args.base_checkpoint)

    if not base_checkpoint_path.exists():
        raise FileNotFoundError(
            f"Baseline B checkpoint not found: {base_checkpoint_path}"
        )

    checkpoint = torch.load(base_checkpoint_path, map_location="cpu", weights_only=True)

    validate_baseline_b_checkpoint(
        checkpoint, require_original_b=args.require_original_b
    )

    print()
    print("=" * 100)
    print("BASELINE B")
    print("=" * 100)

    print("Checkpoint:", base_checkpoint_path)

    print("Backbone:", checkpoint["backbone"])

    print("Base epoch:", checkpoint.get("epoch"))

    print("Face input:", checkpoint["face_input_size"])

    print("Context Low:", checkpoint["context_low_input_size"])

    print("Context High:", checkpoint["context_high_input_size"])

    if args.require_original_b:
        print("Original Baseline-B threshold fingerprint: VERIFIED")
    else:
        print("Using the supplied checkpoint's DEV thresholds.")

    # ======================================================
    # Frozen B
    # ======================================================

    base_model = build_frozen_baseline(checkpoint, device)

    print()
    print("Stage2 Face dim:", base_model.stage2_dim)

    print("Stage3 Face dim:", base_model.stage3_dim)

    print("Stage4 Face dim:", base_model.stage4_dim)

    print(
        "Baseline trainable params:",
        sum(p.numel() for p in base_model.parameters() if p.requires_grad),
    )

    # ======================================================
    # Normalization
    # ======================================================

    (face_mean, face_std) = base_model.get_face_input_normalization()

    (context_mean, context_std) = base_model.get_context_input_normalization()

    # ======================================================
    # Split
    # ======================================================

    split_path = Path(args.split_path)

    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_path}")

    full_train_idx, full_dev_idx, provenance = attribute_training_split(
        split_path, args.bbox_cache_path, checkpoint, args.fold_id
    )

    index_overlap = np.intersect1d(full_train_idx, full_dev_idx)

    if len(index_overlap) != 0:
        raise RuntimeError("Train/DEV index overlap detected.")

    print()
    print("=" * 100)
    print("SPLIT")
    print("=" * 100)

    print("Full Train indices:", len(full_train_idx))

    print("Full DEV indices:", len(full_dev_idx))

    print("Index overlap:", len(index_overlap))

    # ======================================================
    # Optional pre-Dataset reduction
    # ======================================================

    train_idx = select_limited_candidate_indices(
        indices=full_train_idx,
        max_batches=(args.max_train_batches),
        batch_size=(args.batch_size),
        multiplier=(args.limited_index_multiplier),
        seed=(args.seed + 1001),
        name="Train",
    )

    dev_idx = select_limited_candidate_indices(
        indices=full_dev_idx,
        max_batches=(args.max_dev_batches),
        batch_size=(args.batch_size),
        multiplier=(args.limited_index_multiplier),
        seed=(args.seed + 2001),
        name="DEV",
    )

    # ======================================================
    # Dataset
    # ======================================================

    common_dataset_args = {
        "root": args.root,
        "split": "train",
        "face_input_size": int(checkpoint["face_input_size"]),
        "context_low_input_size": int(checkpoint["context_low_input_size"]),
        "context_high_input_size": int(checkpoint["context_high_input_size"]),
        "face_mean": face_mean,
        "face_std": face_std,
        "context_mean": context_mean,
        "context_std": context_std,
        "crop_margin": float(checkpoint["crop_margin"]),
        "bbox_reference_size": 224,
        "bbox_cache_path": (args.bbox_cache_path),
        "strict_annotation_check": True,
    }

    print()
    print("[Dataset] Building Train...")

    train_full = CelebASpoofMultiScaleContextAttributeDataset(
        indices=train_idx, train=True, **common_dataset_args
    )

    print()
    print("[Dataset] Building DEV...")

    dev_full = CelebASpoofMultiScaleContextAttributeDataset(
        indices=dev_idx, train=False, **common_dataset_args
    )

    # ======================================================
    # Subject overlap
    # ======================================================

    train_subjects = set(train_full.subject_ids)

    dev_subjects = set(dev_full.subject_ids)

    subject_overlap = train_subjects & dev_subjects

    print()
    print("Train subjects:", len(train_subjects))

    print("DEV subjects:", len(dev_subjects))

    print("Subject-ID overlap:", len(subject_overlap))

    if len(subject_overlap) != 0:
        raise RuntimeError("Train/DEV subject-ID overlap detected.")

    # ======================================================
    # Live-only supervision
    # ======================================================

    train_labels = np.asarray(train_full.labels, dtype=np.int64)

    dev_labels = np.asarray(dev_full.labels, dtype=np.int64)

    train_live_local = np.flatnonzero(train_labels == 0)

    dev_live_local = np.flatnonzero(dev_labels == 0)

    print()
    print("=" * 100)
    print("LIVE-ONLY ATTRIBUTE SUPERVISION")
    print("=" * 100)

    print("Train candidate records:", len(train_full))

    print("Train Live:", len(train_live_local))

    print("DEV candidate records:", len(dev_full))

    print("DEV Live:", len(dev_live_local))

    if args.max_train_batches is not None:
        required_train_live = args.max_train_batches * args.batch_size

        if len(train_live_local) < required_train_live:
            raise RuntimeError(
                "Not enough Live Train samples "
                "in limited candidate pool.\n"
                f"Required: {required_train_live}\n"
                f"Available: "
                f"{len(train_live_local)}\n"
                "Increase "
                "--limited-index-multiplier."
            )

    if args.max_dev_batches is not None:
        required_dev_live = args.max_dev_batches * args.batch_size

        if len(dev_live_local) < required_dev_live:
            raise RuntimeError(
                "Not enough Live DEV samples "
                "in limited candidate pool.\n"
                f"Required: {required_dev_live}\n"
                f"Available: "
                f"{len(dev_live_local)}\n"
                "Increase "
                "--limited-index-multiplier."
            )

    train_dataset = FaceAttributeTrainingView(train_full, train_live_local)

    dev_dataset = FaceAttributeTrainingView(dev_full, dev_live_local)

    # ======================================================
    # pos_weight
    # ======================================================

    train_attribute_matrix = train_full.face_attributes[train_live_local]

    (positive_counts, negative_counts, raw_pos_weight, used_pos_weight) = (
        compute_pos_weight(train_attribute_matrix, cap=args.pos_weight_cap)
    )

    pos_weight = torch.tensor(used_pos_weight, dtype=torch.float32, device=device)

    pos_weight_rows = []

    print()
    print("=" * 100)
    print("ATTRIBUTE CLASS BALANCE")
    print("=" * 100)

    print(
        f"{'idx':>3} "
        f"{'attribute':<25} "
        f"{'pos':>8} "
        f"{'neg':>8} "
        f"{'raw_w':>10} "
        f"{'used_w':>10}"
    )

    for k in range(NUM_FACE_ATTRIBUTES):
        row = {
            "index": int(k),
            "attribute": (FACE_ATTRIBUTE_NAMES[k]),
            "positive": int(positive_counts[k]),
            "negative": int(negative_counts[k]),
            "raw_pos_weight": float(raw_pos_weight[k]),
            "used_pos_weight": float(used_pos_weight[k]),
        }

        pos_weight_rows.append(row)

        print(
            f"{k:>3} "
            f"{FACE_ATTRIBUTE_NAMES[k]:<25} "
            f"{positive_counts[k]:>8} "
            f"{negative_counts[k]:>8} "
            f"{raw_pos_weight[k]:>10.4f} "
            f"{used_pos_weight[k]:>10.4f}"
        )

    save_csv(metrics_dir / "train_attribute_pos_weights.csv", pos_weight_rows)

    # ======================================================
    # DataLoader
    # ======================================================

    train_loader_kwargs = {
        "batch_size": (args.batch_size),
        "shuffle": True,
        "num_workers": (args.num_workers),
        "pin_memory": (device.type == "cuda"),
        "drop_last": False,
        "persistent_workers": (args.num_workers > 0),
    }

    dev_loader_kwargs = {
        "batch_size": (args.batch_size),
        "shuffle": False,
        "num_workers": (args.num_workers),
        "pin_memory": (device.type == "cuda"),
        "drop_last": False,
        "persistent_workers": (args.num_workers > 0),
    }

    if args.num_workers > 0:
        train_loader_kwargs["prefetch_factor"] = int(args.prefetch_factor)

        dev_loader_kwargs["prefetch_factor"] = int(args.prefetch_factor)

    train_loader = DataLoader(train_dataset, **train_loader_kwargs)

    dev_loader = DataLoader(dev_dataset, **dev_loader_kwargs)

    print()
    print("=" * 100)
    print("DATALOADER")
    print("=" * 100)

    print("Available Train batches:", len(train_loader))

    print("Available DEV batches:", len(dev_loader))

    # ======================================================
    # Attribute Heads
    # ======================================================

    attribute_heads = MultiStageFaceAttributeHeads(
        stage2_dim=(base_model.stage2_dim),
        stage3_dim=(base_model.stage3_dim),
        stage4_dim=(base_model.stage4_dim),
        num_attributes=(NUM_FACE_ATTRIBUTES),
        projection_dim=(args.projection_dim),
        dropout=(args.attribute_dropout),
    ).to(device)

    total_attribute_parameters = sum(p.numel() for p in attribute_heads.parameters())

    trainable_attribute_parameters = sum(
        p.numel() for p in attribute_heads.parameters() if p.requires_grad
    )

    if total_attribute_parameters != trainable_attribute_parameters:
        raise RuntimeError("Unexpected frozen parameters inside Attribute Heads.")

    print()
    print("=" * 100)
    print("ATTRIBUTE HEADS")
    print("=" * 100)

    print("Projection dim:", args.projection_dim)

    print("Total parameters:", f"{total_attribute_parameters:,}")

    print("Trainable parameters:", f"{trainable_attribute_parameters:,}")

    # ======================================================
    # Optimizer / scheduler
    # ======================================================

    optimizer = torch.optim.AdamW(
        attribute_heads.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(args.epochs), eta_min=(float(args.lr) * 0.05)
    )

    scaler = None

    if args.amp:
        scaler = torch.amp.GradScaler("cuda")

    # ======================================================
    # Config
    # ======================================================

    run_config = {
        **provenance,
        "experiment": ("frozen_B_face_attribute_heads"),
        "limited_batch_mode": bool(limited_batch_mode),
        "max_train_batches": (args.max_train_batches),
        "max_dev_batches": (args.max_dev_batches),
        "base_checkpoint": str(base_checkpoint_path),
        "backbone": (checkpoint["backbone"]),
        "stage2_dim": int(base_model.stage2_dim),
        "stage3_dim": int(base_model.stage3_dim),
        "stage4_dim": int(base_model.stage4_dim),
        "projection_dim": int(args.projection_dim),
        "num_attributes": int(NUM_FACE_ATTRIBUTES),
        "attribute_names": list(FACE_ATTRIBUTE_NAMES),
        "stage_weights": list(stage_weights),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "pos_weight_cap": float(args.pos_weight_cap),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "train_live_samples": int(len(train_dataset)),
        "dev_live_samples": int(len(dev_dataset)),
        "seed": int(args.seed),
        "amp": bool(args.amp),
    }

    save_json(output_dir / "run_config.json", run_config)

    # ======================================================
    # Training loop
    # ======================================================

    history = []

    best_score = -float("inf")
    best_epoch = -1

    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        print()
        print("=" * 100)
        print(f"EPOCH {epoch}/{args.epochs}")
        print("=" * 100)

        epoch_start = time.time()

        train_metrics = train_one_epoch(
            base_model=(base_model),
            attribute_heads=(attribute_heads),
            dataloader=(train_loader),
            optimizer=(optimizer),
            pos_weight=(pos_weight),
            device=(device),
            stage_weights=(stage_weights),
            scaler=(scaler),
            amp=(args.amp),
            grad_clip=(args.grad_clip),
            epoch=epoch,
            log_interval=(args.log_interval),
            max_batches=(args.max_train_batches),
        )

        (dev_metrics, dev_per_attribute) = evaluate(
            base_model=(base_model),
            attribute_heads=(attribute_heads),
            dataloader=(dev_loader),
            pos_weight=(pos_weight),
            device=(device),
            stage_weights=(stage_weights),
            amp=(args.amp),
            max_batches=(args.max_dev_batches),
        )

        stage_auc_values = np.asarray(
            [
                dev_metrics["stage2"]["macro_auc"],
                dev_metrics["stage3"]["macro_auc"],
                dev_metrics["stage4"]["macro_auc"],
            ],
            dtype=np.float64,
        )

        if not np.isfinite(stage_auc_values).all():
            raise RuntimeError(f"Non-finite DEV Macro-AUC {stage_auc_values.tolist()}.")

        selection_score = float(stage_auc_values.mean())

        epoch_time = time.time() - epoch_start

        print()
        print(
            "[Train] "
            f"loss="
            f"{train_metrics['loss']:.6f} "
            f"samples="
            f"{train_metrics['num_samples']} "
            f"batches="
            f"{train_metrics['num_batches']}"
        )

        for stage in ["stage2", "stage3", "stage4"]:
            metrics = dev_metrics[stage]

            print(
                f"[DEV] {stage}: "
                f"AUC="
                f"{metrics['macro_auc']:.6f} "
                f"mAP="
                f"{metrics['macro_average_precision']:.6f} "
                f"mBA@0.5="
                f"{metrics['mean_balanced_accuracy_at_0.5']:.6f} "
                f"F1@0.5="
                f"{metrics['macro_f1_at_0.5']:.6f} "
                f"BitAcc@0.5="
                f"{metrics['bit_accuracy_at_0.5']:.6f}"
            )

        print("[DEV] Mean Stage Macro-AUC:", f"{selection_score:.6f}")

        print("[Epoch] Time:", f"{epoch_time:.1f}s")

        epoch_record = {
            "epoch": int(epoch),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train": train_metrics,
            "dev": dev_metrics,
            "selection_score": float(selection_score),
            "epoch_seconds": float(epoch_time),
        }

        history.append(epoch_record)

        save_json(output_dir / "history.json", history)

        checkpoint_payload = {
            **provenance,
            "experiment": ("frozen_B_face_attribute_heads"),
            "limited_batch_mode": bool(limited_batch_mode),
            "epoch": int(epoch),
            "base_checkpoint": str(base_checkpoint_path),
            "base_backbone": (checkpoint["backbone"]),
            "base_epoch": (checkpoint.get("epoch")),
            "stage2_dim": int(base_model.stage2_dim),
            "stage3_dim": int(base_model.stage3_dim),
            "stage4_dim": int(base_model.stage4_dim),
            "projection_dim": int(args.projection_dim),
            "attribute_dropout": float(args.attribute_dropout),
            "num_attributes": int(NUM_FACE_ATTRIBUTES),
            "attribute_names": list(FACE_ATTRIBUTE_NAMES),
            "attribute_heads": (attribute_heads.state_dict()),
            "optimizer": (optimizer.state_dict()),
            "scheduler": (scheduler.state_dict()),
            "scaler": (scaler.state_dict() if scaler is not None else None),
            "pos_weight": (used_pos_weight.tolist()),
            "stage_weights": list(stage_weights),
            "split_path": str(args.split_path),
            "train_live_samples": int(len(train_dataset)),
            "dev_live_samples": int(len(dev_dataset)),
            "train_metrics": (train_metrics),
            "dev_metrics": (dev_metrics),
            "selection_score": float(selection_score),
            "history": history,
        }

        torch.save(checkpoint_payload, checkpoint_dir / "last.pt")

        improved = selection_score > best_score + 1e-6

        if improved:
            best_score = selection_score
            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(checkpoint_payload, checkpoint_dir / "best_mean_macro_auc.pt")

            for stage in ["stage2", "stage3", "stage4"]:
                save_csv(
                    metrics_dir / (f"best_{stage}_per_attribute.csv"),
                    dev_per_attribute[stage],
                )

            save_json(
                output_dir / "best_summary.json",
                {
                    "best_epoch": int(best_epoch),
                    "best_mean_macro_auc": float(best_score),
                    "dev_metrics": (dev_metrics),
                    "limited_batch_mode": bool(limited_batch_mode),
                },
            )

            print(
                "[BEST] New best checkpoint: "
                f"epoch={best_epoch}, "
                f"score={best_score:.6f}"
            )

        else:
            epochs_without_improvement += 1

            print(
                "[EarlyStop] "
                "No improvement: "
                f"{epochs_without_improvement}/"
                f"{args.early_stop_patience}"
            )

        scheduler.step()

        if (
            args.early_stop_patience > 0
            and epochs_without_improvement >= args.early_stop_patience
        ):
            print()
            print("[EarlyStop] Triggered.")

            break

    # ======================================================
    # Final
    # ======================================================

    print()
    print("=" * 100)
    print("TRAINING COMPLETE")
    print("=" * 100)

    print("Best epoch:", best_epoch)

    print("Best mean Macro-AUC:", f"{best_score:.6f}")

    print("Best checkpoint:", checkpoint_dir / "best_mean_macro_auc.pt")

    if limited_batch_mode:
        print()
        print(
            "NOTE: limited-batch mode was used. This is a dry-run, not a formal result."
        )


if __name__ == "__main__":
    main()
