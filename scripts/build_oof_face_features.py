from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from numpy.lib.format import open_memmap


# ==========================================================
# Project root
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from datasets.celeba_spoof_attributes import FACE_ATTRIBUTE_NAMES, NUM_FACE_ATTRIBUTES


# ==========================================================
# Constants
# ==========================================================

GROUP_ORDER = ["S2-ready", "S3-mature", "S4-benefit", "Persistently-hard"]


# ==========================================================
# Helpers
# ==========================================================


def sigmoid_np(logits: np.ndarray) -> np.ndarray:

    logits = np.asarray(logits, dtype=np.float32)

    logits = np.clip(logits, -30.0, 30.0)

    return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)


def binary_entropy(probability: np.ndarray) -> np.ndarray:
    """
    Normalized binary entropy:

        H(p) =
        -[p log p + (1-p) log(1-p)] / log 2

    Range:
        [0, 1]
    """

    p = np.clip(probability, 1e-6, 1.0 - 1e-6)

    entropy = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)) / np.log(2.0)

    return entropy.astype(np.float32)


def margin_from_half(probability: np.ndarray) -> np.ndarray:
    """
    Raw margin:

        |p - 0.5|

    Range:
        [0, 0.5]
    """

    return np.abs(probability - 0.5).astype(np.float32)


def current_attribute_stats(
    *,
    probability: np.ndarray,
    entropy: np.ndarray,
    margin: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """
    Four statistics for one attribute group:

        mean probability
        mean entropy
        max entropy
        mean margin
    """

    if mask.sum() <= 0:
        raise RuntimeError("Attribute group mask is empty.")

    p = probability[:, mask]

    h = entropy[:, mask]

    m = margin[:, mask]

    return np.stack(
        [p.mean(axis=1), h.mean(axis=1), h.max(axis=1), m.mean(axis=1)], axis=1
    ).astype(np.float32)


def transition_stats(
    *, probability2: np.ndarray, probability3: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """
    Two S2 -> S3 transition statistics:

        mean |p3 - p2|
        prediction flip rate
    """

    if mask.sum() <= 0:
        raise RuntimeError("Transition mask is empty.")

    p2 = probability2[:, mask]

    p3 = probability3[:, mask]

    absolute_delta = np.abs(p3 - p2)

    prediction2 = p2 >= 0.5

    prediction3 = p3 >= 0.5

    flip = (prediction2 != prediction3).astype(np.float32)

    return np.stack([absolute_delta.mean(axis=1), flip.mean(axis=1)], axis=1).astype(
        np.float32
    )


def weighted_mean(*, values: np.ndarray, weights: np.ndarray) -> np.ndarray:

    weights = np.asarray(weights, dtype=np.float32)

    denominator = float(weights.sum())

    if denominator <= 0:
        raise RuntimeError("Weighted feature has zero total prior weight.")

    return ((values * weights[None, :]).sum(axis=1) / denominator).astype(np.float32)


def safe_replace(source: Path, target: Path):

    if target.exists():
        target.unlink()

    os.replace(source, target)


def summarize_target(target: np.ndarray, valid_mask: np.ndarray):
    values = target[valid_mask]

    return {
        "num_valid": int(len(values)),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "p25": float(np.quantile(values, 0.25)),
        "p50": float(np.quantile(values, 0.50)),
        "p75": float(np.quantile(values, 0.75)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(values.max()),
        "zero_error_fraction": float((values == 0.0).mean()),
    }


# ==========================================================
# Feature names
# ==========================================================


def build_stage2_feature_names():

    names = [f"attribute_embedding_{index:03d}" for index in range(128)]

    for group in GROUP_ORDER:
        slug = group.lower().replace("-", "_")

        names.extend(
            [
                f"{slug}_mean_probability",
                f"{slug}_mean_entropy",
                f"{slug}_max_entropy",
                f"{slug}_mean_margin",
            ]
        )

    for category in ["stable", "boundary"]:
        names.extend(
            [
                f"{category}_mean_probability",
                f"{category}_mean_entropy",
                f"{category}_max_entropy",
                f"{category}_mean_margin",
            ]
        )

    names.extend(["deep_weighted_mean_entropy", "deep_weighted_mean_margin"])

    if len(names) != 154:
        raise RuntimeError(f"Stage2 schema dimension is {len(names)}, expected 154.")

    return names


def build_stage3_feature_names():

    names = [f"attribute_embedding_{index:03d}" for index in range(128)]

    # Current-stage statistics
    for group in GROUP_ORDER:
        slug = group.lower().replace("-", "_")

        names.extend(
            [
                f"{slug}_mean_probability",
                f"{slug}_mean_entropy",
                f"{slug}_max_entropy",
                f"{slug}_mean_margin",
            ]
        )

    for category in ["stable", "boundary"]:
        names.extend(
            [
                f"{category}_mean_probability",
                f"{category}_mean_entropy",
                f"{category}_max_entropy",
                f"{category}_mean_margin",
            ]
        )

    # S2 -> S3 transition statistics
    for group in GROUP_ORDER:
        slug = group.lower().replace("-", "_")

        names.extend([f"{slug}_mean_abs_delta_s2_s3", f"{slug}_flip_rate_s2_s3"])

    for category in ["stable", "boundary"]:
        names.extend(
            [f"{category}_mean_abs_delta_s2_s3", f"{category}_flip_rate_s2_s3"]
        )

    names.extend(
        ["s4value_weighted_mean_s3_entropy", "s4value_weighted_mean_abs_delta_s2_s3"]
    )

    if len(names) != 166:
        raise RuntimeError(f"Stage3 schema dimension is {len(names)}, expected 166.")

    return names


# ==========================================================
# Main
# ==========================================================


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Build Fold-specific OOF Face-Gate "
            "features from temporary attribute outputs."
        )
    )

    parser.add_argument("--attribute-oof-dir", type=str, required=True)

    parser.add_argument("--auth-oof-dir", type=str, required=True)

    parser.add_argument(
        "--prior-csv",
        type=str,
        default=(
            "outputs/"
            "face_attribute_heads_B_seed42_formal/"
            "analysis/"
            "gate_prior/"
            "gate_attribute_prior.csv"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=("outputs/oof_gate_B_seed42/gate_features/fold0_pilot"),
    )

    parser.add_argument("--chunk-size", type=int, default=8192)

    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    attribute_dir = Path(args.attribute_oof_dir)

    auth_dir = Path(args.auth_oof_dir)

    prior_path = Path(args.prior_csv)

    output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "manifest.json"

    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{manifest_path} already exists. Use --overwrite only if intended."
        )

    # ======================================================
    # Required files
    # ======================================================

    required_attribute_files = [
        "original_index.npy",
        "label.npy",
        "stage2_attribute_embedding.npy",
        "stage3_attribute_embedding.npy",
        "stage2_attribute_logits.npy",
        "stage3_attribute_logits.npy",
        "face_attribute_mask.npy",
        "stage2_attribute_error.npy",
        "stage3_attribute_error.npy",
    ]

    for filename in required_attribute_files:
        path = attribute_dir / filename

        if not path.exists():
            raise FileNotFoundError(f"Missing Attribute OOF file: {path}")

    required_auth_files = ["original_index.npy", "label.npy"]

    for filename in required_auth_files:
        path = auth_dir / filename

        if not path.exists():
            raise FileNotFoundError(f"Missing Auth OOF file: {path}")

    if not prior_path.exists():
        raise FileNotFoundError(f"Gate prior CSV not found: {prior_path}")

    # ======================================================
    # Alignment
    # ======================================================

    attribute_index = np.load(attribute_dir / "original_index.npy").astype(np.int64)

    auth_index = np.load(auth_dir / "original_index.npy").astype(np.int64)

    attribute_label = np.load(attribute_dir / "label.npy").astype(np.int64)

    auth_label = np.load(auth_dir / "label.npy").astype(np.int64)

    if not np.array_equal(attribute_index, auth_index):
        raise RuntimeError("Attribute/Auth original_index alignment failed.")

    if not np.array_equal(attribute_label, auth_label):
        raise RuntimeError("Attribute/Auth label alignment failed.")

    if len(np.unique(attribute_index)) != len(attribute_index):
        raise RuntimeError("Duplicate original_index.")

    num_samples = len(attribute_index)

    print()

    print("=" * 100)

    print("OOF FACE-GATE FEATURE CONSTRUCTION")

    print("=" * 100)

    print("Samples:", num_samples)

    print("[Alignment] Auth / Attribute original_index: VERIFIED")

    print("[Alignment] Auth / Attribute labels: VERIFIED")

    # ======================================================
    # Load and align prior
    # ======================================================

    prior = pd.read_csv(prior_path)

    required_prior_columns = [
        "attribute",
        "default_group",
        "consensus_ratio",
        "s2_headroom",
        "s4_gain_over_s3",
        "prior_strength",
    ]

    missing_columns = [
        column for column in required_prior_columns if column not in prior.columns
    ]

    if missing_columns:
        raise RuntimeError(f"Gate prior missing columns: {missing_columns}")

    if prior["attribute"].duplicated().any():
        raise RuntimeError("Duplicate attribute names inside gate prior.")

    prior = prior.set_index("attribute")

    missing_attributes = [
        name for name in FACE_ATTRIBUTE_NAMES if name not in prior.index
    ]

    if missing_attributes:
        raise RuntimeError(f"Prior missing attributes: {missing_attributes}")

    # Critical:
    # force prior into the EXACT same order as
    # the 40 Attribute Head logits.
    prior = prior.loc[list(FACE_ATTRIBUTE_NAMES)].reset_index()

    if len(prior) != NUM_FACE_ATTRIBUTES:
        raise RuntimeError("Expected 40 aligned prior rows.")

    # ======================================================
    # Attribute masks
    # ======================================================

    default_group = prior["default_group"].astype(str).to_numpy()

    masks = {}

    for group in GROUP_ORDER:
        masks[group] = default_group == group

        if masks[group].sum() <= 0:
            raise RuntimeError(f"Prior group is empty: {group}")

    prior_strength = prior["prior_strength"].astype(str).str.lower().to_numpy()

    stable_mask = prior_strength == "strong"

    # Current canonical prior:
    # strong -> stable
    # non-strong -> boundary / operating-point-sensitive
    boundary_mask = ~stable_mask

    if stable_mask.sum() <= 0:
        raise RuntimeError("Stable prior mask is empty.")

    if boundary_mask.sum() <= 0:
        raise RuntimeError("Boundary prior mask is empty.")

    consensus_ratio = prior["consensus_ratio"].to_numpy(dtype=np.float32)

    s2_headroom = prior["s2_headroom"].to_numpy(dtype=np.float32)

    s4_gain = prior["s4_gain_over_s3"].to_numpy(dtype=np.float32)

    # ------------------------------------------------------
    # Continuous prior weights
    # ------------------------------------------------------

    deep_weight = (s2_headroom * consensus_ratio).astype(np.float32)

    s4_value_weight = (np.maximum(s4_gain, 0.0) * consensus_ratio).astype(np.float32)

    if deep_weight.sum() <= 0:
        raise RuntimeError("deep_weight has zero sum.")

    if s4_value_weight.sum() <= 0:
        raise RuntimeError("s4_value_weight has zero sum.")

    print()

    print("Default groups:", {group: int(masks[group].sum()) for group in GROUP_ORDER})

    print("Stable attributes:", int(stable_mask.sum()))

    print("Boundary attributes:", int(boundary_mask.sum()))

    print("Deep-weight sum:", float(deep_weight.sum()))

    print("S4-value-weight sum:", float(s4_value_weight.sum()))

    # ======================================================
    # Input arrays
    # ======================================================

    embedding2 = np.load(
        attribute_dir / "stage2_attribute_embedding.npy", mmap_mode="r"
    )

    embedding3 = np.load(
        attribute_dir / "stage3_attribute_embedding.npy", mmap_mode="r"
    )

    logits2 = np.load(attribute_dir / "stage2_attribute_logits.npy", mmap_mode="r")

    logits3 = np.load(attribute_dir / "stage3_attribute_logits.npy", mmap_mode="r")

    expected_input_shapes = {
        "embedding2": (num_samples, 128),
        "embedding3": (num_samples, 128),
        "logits2": (num_samples, 40),
        "logits3": (num_samples, 40),
    }

    actual_arrays = {
        "embedding2": embedding2,
        "embedding3": embedding3,
        "logits2": logits2,
        "logits3": logits3,
    }

    for name, expected_shape in expected_input_shapes.items():
        actual_shape = tuple(actual_arrays[name].shape)

        if actual_shape != expected_shape:
            raise RuntimeError(
                f"{name} shape mismatch: {actual_shape} vs {expected_shape}"
            )

    # ======================================================
    # Output feature schema
    # ======================================================

    stage2_names = build_stage2_feature_names()

    stage3_names = build_stage3_feature_names()

    stage2_dim = len(stage2_names)

    stage3_dim = len(stage3_names)

    if stage2_dim != 154:
        raise RuntimeError("Stage2 Face Gate dimension must be 154.")

    if stage3_dim != 166:
        raise RuntimeError("Stage3 Face Gate dimension must be 166.")

    # ======================================================
    # Memmaps
    # ======================================================

    x2_tmp = output_dir / ".x2_face.tmp.npy"

    x3_tmp = output_dir / ".x3_face.tmp.npy"

    x2_path = output_dir / "x2_face.npy"

    x3_path = output_dir / "x3_face.npy"

    for path in [x2_tmp, x3_tmp]:
        if path.exists():
            path.unlink()

    x2 = open_memmap(
        x2_tmp, mode="w+", dtype=np.float32, shape=(num_samples, stage2_dim)
    )

    x3 = open_memmap(
        x3_tmp, mode="w+", dtype=np.float32, shape=(num_samples, stage3_dim)
    )

    # ======================================================
    # Chunked feature construction
    # ======================================================

    chunk_size = int(args.chunk_size)

    if chunk_size <= 0:
        raise ValueError("--chunk-size must be positive.")

    print()

    print("Constructing Face Gate features...")

    for start in range(0, num_samples, chunk_size):
        end = min(start + chunk_size, num_samples)

        z2 = np.asarray(embedding2[start:end], dtype=np.float32)

        z3 = np.asarray(embedding3[start:end], dtype=np.float32)

        l2 = np.asarray(logits2[start:end], dtype=np.float32)

        l3 = np.asarray(logits3[start:end], dtype=np.float32)

        if not np.isfinite(z2).all():
            raise RuntimeError("Non-finite Stage2 embedding.")

        if not np.isfinite(z3).all():
            raise RuntimeError("Non-finite Stage3 embedding.")

        if not np.isfinite(l2).all():
            raise RuntimeError("Non-finite Stage2 logits.")

        if not np.isfinite(l3).all():
            raise RuntimeError("Non-finite Stage3 logits.")

        p2 = sigmoid_np(l2)

        p3 = sigmoid_np(l3)

        h2 = binary_entropy(p2)

        h3 = binary_entropy(p3)

        m2 = margin_from_half(p2)

        m3 = margin_from_half(p3)

        # ==================================================
        # G2 Face features
        # ==================================================

        stage2_parts = [z2]

        # 4 default groups * 4 = 16
        for group in GROUP_ORDER:
            stage2_parts.append(
                current_attribute_stats(
                    probability=p2, entropy=h2, margin=m2, mask=masks[group]
                )
            )

        # stable + boundary:
        # 2 * 4 = 8
        stage2_parts.append(
            current_attribute_stats(
                probability=p2, entropy=h2, margin=m2, mask=stable_mask
            )
        )

        stage2_parts.append(
            current_attribute_stats(
                probability=p2, entropy=h2, margin=m2, mask=boundary_mask
            )
        )

        # continuous prior:
        # 2
        stage2_weighted = np.stack(
            [
                weighted_mean(values=h2, weights=deep_weight),
                weighted_mean(values=m2, weights=deep_weight),
            ],
            axis=1,
        ).astype(np.float32)

        stage2_parts.append(stage2_weighted)

        stage2_chunk = np.concatenate(stage2_parts, axis=1)

        if stage2_chunk.shape[1] != 154:
            raise RuntimeError(f"Stage2 chunk dimension mismatch: {stage2_chunk.shape}")

        # ==================================================
        # G3 Face features
        # ==================================================

        stage3_parts = [z3]

        # current S3:
        # 4 groups * 4 = 16
        for group in GROUP_ORDER:
            stage3_parts.append(
                current_attribute_stats(
                    probability=p3, entropy=h3, margin=m3, mask=masks[group]
                )
            )

        # stable + boundary:
        # 8
        stage3_parts.append(
            current_attribute_stats(
                probability=p3, entropy=h3, margin=m3, mask=stable_mask
            )
        )

        stage3_parts.append(
            current_attribute_stats(
                probability=p3, entropy=h3, margin=m3, mask=boundary_mask
            )
        )

        # transition by 4 groups:
        # 4 * 2 = 8
        for group in GROUP_ORDER:
            stage3_parts.append(
                transition_stats(probability2=p2, probability3=p3, mask=masks[group])
            )

        # stable/boundary transitions:
        # 2 * 2 = 4
        stage3_parts.append(
            transition_stats(probability2=p2, probability3=p3, mask=stable_mask)
        )

        stage3_parts.append(
            transition_stats(probability2=p2, probability3=p3, mask=boundary_mask)
        )

        # s4-value continuous prior:
        # 2
        abs_delta = np.abs(p3 - p2).astype(np.float32)

        stage3_weighted = np.stack(
            [
                weighted_mean(values=h3, weights=(s4_value_weight)),
                weighted_mean(values=abs_delta, weights=(s4_value_weight)),
            ],
            axis=1,
        ).astype(np.float32)

        stage3_parts.append(stage3_weighted)

        stage3_chunk = np.concatenate(stage3_parts, axis=1)

        if stage3_chunk.shape[1] != 166:
            raise RuntimeError(f"Stage3 chunk dimension mismatch: {stage3_chunk.shape}")

        # --------------------------------------------------
        # Final finite checks
        # --------------------------------------------------

        if not np.isfinite(stage2_chunk).all():
            raise RuntimeError("Non-finite x2 Face Gate features.")

        if not np.isfinite(stage3_chunk).all():
            raise RuntimeError("Non-finite x3 Face Gate features.")

        x2[start:end] = stage2_chunk

        x3[start:end] = stage3_chunk

        if start == 0 or end == num_samples or end % (chunk_size * 5) == 0:
            print(f"  {end}/{num_samples}")

    x2.flush()
    x3.flush()

    del x2
    del x3

    safe_replace(x2_tmp, x2_path)

    safe_replace(x3_tmp, x3_path)

    # ======================================================
    # Face risk supervision
    # ======================================================
    #
    # Attributes are GT-valid ONLY for Live.
    #
    # Continuous pilot target:
    #
    #   e_face^(l)
    #       = mean_k I[a_hat_l,k != a_k]
    #
    # i.e. normalized attribute error rate.
    #
    # Spoof rows:
    #   target = -1
    #   target_mask = 0
    #
    # We keep the original 40-dimensional error matrices
    # separately; this scalar does NOT destroy them.
    # ======================================================

    attribute_mask = np.load(attribute_dir / "face_attribute_mask.npy").astype(np.uint8)

    error2 = np.load(attribute_dir / "stage2_attribute_error.npy", mmap_mode="r")

    error3 = np.load(attribute_dir / "stage3_attribute_error.npy", mmap_mode="r")

    if attribute_mask.shape != (num_samples,):
        raise RuntimeError("Attribute mask shape mismatch.")

    live_mask = attribute_mask == 1

    spoof_mask = ~live_mask

    # Validate target encoding
    if not np.all(np.isin(np.asarray(error2[live_mask]), [0, 1])):
        raise RuntimeError("Stage2 Live attribute errors are not binary.")

    if not np.all(np.isin(np.asarray(error3[live_mask]), [0, 1])):
        raise RuntimeError("Stage3 Live attribute errors are not binary.")

    if not np.all(np.asarray(error2[spoof_mask]) == -1):
        raise RuntimeError("Stage2 Spoof attribute errors must be masked as -1.")

    if not np.all(np.asarray(error3[spoof_mask]) == -1):
        raise RuntimeError("Stage3 Spoof attribute errors must be masked as -1.")

    target2 = np.full(num_samples, -1.0, dtype=np.float32)

    target3 = np.full(num_samples, -1.0, dtype=np.float32)

    target2[live_mask] = np.asarray(error2[live_mask], dtype=np.float32).mean(axis=1)

    target3[live_mask] = np.asarray(error3[live_mask], dtype=np.float32).mean(axis=1)

    np.save(output_dir / "stage2_face_risk_target.npy", target2)

    np.save(output_dir / "stage3_face_risk_target.npy", target3)

    np.save(output_dir / "face_risk_target_mask.npy", attribute_mask)

    np.save(output_dir / "original_index.npy", attribute_index)

    np.save(output_dir / "label.npy", attribute_label)

    # ======================================================
    # Final output validation
    # ======================================================

    x2_final = np.load(x2_path, mmap_mode="r")

    x3_final = np.load(x3_path, mmap_mode="r")

    if x2_final.shape != (num_samples, 154):
        raise RuntimeError(f"x2 shape invalid: {x2_final.shape}")

    if x3_final.shape != (num_samples, 166):
        raise RuntimeError(f"x3 shape invalid: {x3_final.shape}")

    if not np.isfinite(x2_final).all():
        raise RuntimeError("x2 contains non-finite values.")

    if not np.isfinite(x3_final).all():
        raise RuntimeError("x3 contains non-finite values.")

    # ======================================================
    # Schema
    # ======================================================

    schema = {
        "stage2": {
            "dimension": 154,
            "feature_names": (stage2_names),
            "formula": (
                "128 embedding + "
                "16 default-group current stats + "
                "8 stable/boundary current stats + "
                "2 deep-weighted stats"
            ),
        },
        "stage3": {
            "dimension": 166,
            "feature_names": (stage3_names),
            "formula": (
                "128 embedding + "
                "16 default-group current stats + "
                "8 stable/boundary current stats + "
                "8 group transition stats + "
                "4 stable/boundary transition stats + "
                "2 S4-value-weighted stats"
            ),
        },
        "current_stats": [
            "mean_probability",
            "mean_entropy",
            "max_entropy",
            "mean_margin",
        ],
        "transition_stats": ["mean_abs_delta_s2_s3", "flip_rate_s2_s3"],
        "entropy": ("normalized binary entropy / log(2)"),
        "margin": ("abs(probability - 0.5)"),
        "deep_weight": ("s2_headroom * consensus_ratio"),
        "s4_value_weight": ("max(s4_gain_over_s3, 0) * consensus_ratio"),
        "stage4_input_used": False,
    }

    with (output_dir / "feature_schema.json").open("w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2, ensure_ascii=False)

    # ======================================================
    # Target summaries
    # ======================================================

    target2_summary = summarize_target(target2, live_mask)

    target3_summary = summarize_target(target3, live_mask)

    target_summary = {
        "definition": ("mean of 40 binary attribute errors; Live only"),
        "spoof_encoding": (-1.0),
        "num_live": int(live_mask.sum()),
        "num_spoof_masked": int(spoof_mask.sum()),
        "stage2": (target2_summary),
        "stage3": (target3_summary),
    }

    with (output_dir / "face_risk_target_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(target_summary, f, indent=2, ensure_ascii=False)

    # ======================================================
    # Manifest
    # ======================================================

    manifest = {
        "experiment": ("oof_face_gate_feature_pilot"),
        "pilot": True,
        "num_samples": int(num_samples),
        "num_live_face_target": int(live_mask.sum()),
        "num_spoof_face_target_masked": int(spoof_mask.sum()),
        "attribute_oof_dir": str(attribute_dir.resolve()),
        "auth_oof_dir": str(auth_dir.resolve()),
        "prior_csv": str(prior_path.resolve()),
        "prior_scope": ("canonical full-B prior; pilot only"),
        "auth_attribute_alignment": True,
        "stage2_feature_shape": [int(num_samples), 154],
        "stage3_feature_shape": [int(num_samples), 166],
        "stage4_information_used": False,
        "face_target_valid_only_for_live": True,
        "stage2_target_summary": (target2_summary),
        "stage3_target_summary": (target3_summary),
    }

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # ======================================================
    # Print
    # ======================================================

    print()

    print("=" * 100)

    print("OOF FACE-GATE FEATURE CONSTRUCTION COMPLETE")

    print("=" * 100)

    print("Samples:", num_samples)

    print("x2_face:", tuple(x2_final.shape), x2_final.dtype)

    print("x3_face:", tuple(x3_final.shape), x3_final.dtype)

    print()

    print("Live Face-risk targets:", int(live_mask.sum()))

    print("Spoof Face-risk targets masked:", int(spoof_mask.sum()))

    print()

    print("Stage2 Face-risk target:")

    print(json.dumps(target2_summary, indent=2))

    print()

    print("Stage3 Face-risk target:")

    print(json.dumps(target3_summary, indent=2))

    print()

    print("Stage4 information used:", False)

    print("Auth/Attribute row alignment:", "VERIFIED")

    print()

    print("x2:", x2_path)

    print("x3:", x3_path)

    print("Schema:", output_dir / "feature_schema.json")

    print("Manifest:", manifest_path)

    print("=" * 100)


if __name__ == "__main__":
    main()
