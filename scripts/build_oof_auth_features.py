from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from numpy.lib.format import open_memmap


# ==========================================================
# Project root
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ==========================================================
# Constants
# ==========================================================

CURRENT_SCALAR_NAMES = [
    "spoof_probability",
    "auth_logit",
    "normalized_binary_entropy",
    "signed_distance_to_dev_threshold",
    "absolute_distance_to_dev_threshold",
    "predicted_spoof",
]

TRANSITION_NAMES = [
    "probability_delta_s2_s3",
    "absolute_probability_delta_s2_s3",
    "logit_delta_s2_s3",
    "absolute_logit_delta_s2_s3",
    "entropy_delta_s2_s3",
    "prediction_flip_s2_s3",
]


# ==========================================================
# Helpers
# ==========================================================


def load_checkpoint(path: Path):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")

    if not isinstance(checkpoint, dict):
        raise RuntimeError("Checkpoint must be a dictionary.")

    return checkpoint


def sigmoid_np(logit: np.ndarray) -> np.ndarray:

    logit = np.asarray(logit, dtype=np.float64)

    logit = np.clip(logit, -50.0, 50.0)

    return (1.0 / (1.0 + np.exp(-logit))).astype(np.float32)


def logit_np(probability: np.ndarray) -> np.ndarray:

    p = np.clip(np.asarray(probability, dtype=np.float64), 1e-7, 1.0 - 1e-7)

    return (np.log(p / (1.0 - p))).astype(np.float32)


def binary_entropy_np(probability: np.ndarray) -> np.ndarray:
    """
    Normalized binary entropy.

        H(p) =
        -p log p -(1-p) log(1-p)
        -------------------------
                 log 2

    Range:
        [0,1]
    """

    p = np.clip(np.asarray(probability, dtype=np.float64), 1e-7, 1.0 - 1e-7)

    entropy = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)) / np.log(2.0)

    return entropy.astype(np.float32)


def list_npy_files(directory: Path):

    return sorted(path.name for path in directory.glob("*.npy"))


def resolve_optional_npy(directory: Path, candidates):

    for name in candidates:
        path = directory / name

        if path.exists():
            return path

    return None


def require_npy(directory: Path, filename: str):

    path = directory / filename

    if not path.exists():
        available = list_npy_files(directory)

        raise FileNotFoundError(
            f"Missing required file:\n  {path}\n\nAvailable .npy files:\n  {available}"
        )

    return path


def flatten_vector(array, *, name, num_samples):

    array = np.asarray(array)

    if array.ndim == 2:
        if array.shape[1] != 1:
            raise RuntimeError(f"{name} expected [N] or [N,1], got {array.shape}")

        array = array[:, 0]

    if array.ndim != 1:
        raise RuntimeError(f"{name} expected 1-D, got {array.shape}")

    if len(array) != num_samples:
        raise RuntimeError(f"{name} length mismatch: {len(array)} vs {num_samples}")

    return array


def get_dev_threshold(*, checkpoint, stage):
    """
    Prefer the fold-specific DEV threshold stored
    in the Temporary-B checkpoint.
    """

    dev_results = checkpoint.get("dev_results")

    if isinstance(dev_results, dict):
        stage_result = dev_results.get(stage)

        if isinstance(stage_result, dict):
            if "threshold" in stage_result:
                return float(stage_result["threshold"])

    # ------------------------------------------------------
    # Compatibility fallbacks
    # ------------------------------------------------------

    thresholds = checkpoint.get("thresholds")

    if isinstance(thresholds, dict) and stage in thresholds:
        return float(thresholds[stage])

    key = f"{stage}_threshold"

    if key in checkpoint:
        return float(checkpoint[key])

    raise RuntimeError(
        f"Cannot find DEV threshold for {stage} in Temporary-B checkpoint."
    )


def load_score_and_logit(*, directory, stage, num_samples):
    """
    Support several possible filenames.

    If only score exists -> derive logit.
    If only logit exists -> derive score.
    If both exist -> verify consistency.
    """

    score_path = resolve_optional_npy(
        directory,
        [
            f"{stage}_score.npy",
            f"{stage}_scores.npy",
            f"{stage}_probability.npy",
            f"{stage}_probabilities.npy",
            f"{stage}_prob.npy",
            f"{stage}_auth_score.npy",
            f"{stage}_spoof_score.npy",
        ],
    )

    logit_path = resolve_optional_npy(
        directory,
        [f"{stage}_logit.npy", f"{stage}_logits.npy", f"{stage}_auth_logit.npy"],
    )

    if score_path is None and logit_path is None:
        available = list_npy_files(directory)

        raise FileNotFoundError(
            f"Could not find {stage} "
            f"score or logit file.\n\n"
            f"Available .npy files:\n"
            f"{available}"
        )

    score = None
    logit = None

    if score_path is not None:
        score = flatten_vector(
            np.load(score_path, mmap_mode="r"),
            name=(f"{stage} score"),
            num_samples=(num_samples),
        ).astype(np.float32)

        if not np.isfinite(score).all():
            raise RuntimeError(f"{stage} score contains non-finite values.")

        if score.min() < -1e-6 or score.max() > 1.0 + 1e-6:
            raise RuntimeError(
                f"{stage} score is not "
                f"a probability: "
                f"min={score.min()}, "
                f"max={score.max()}"
            )

        score = np.clip(score, 0.0, 1.0)

    if logit_path is not None:
        logit = flatten_vector(
            np.load(logit_path, mmap_mode="r"),
            name=(f"{stage} logit"),
            num_samples=(num_samples),
        ).astype(np.float32)

        if not np.isfinite(logit).all():
            raise RuntimeError(f"{stage} logit contains non-finite values.")

    # ------------------------------------------------------
    # Derive missing representation
    # ------------------------------------------------------

    if score is None:
        score = sigmoid_np(logit)

        score_source = f"sigmoid({logit_path.name})"

    else:
        score_source = score_path.name

    if logit is None:
        logit = logit_np(score)

        logit_source = f"logit({score_path.name})"

    else:
        logit_source = logit_path.name

    # ------------------------------------------------------
    # If both raw files exist, verify consistency.
    # ------------------------------------------------------

    if score_path is not None and logit_path is not None:
        score_from_logit = sigmoid_np(logit)

        max_difference = float(np.max(np.abs(score - score_from_logit)))

        if max_difference > 1e-4:
            raise RuntimeError(
                f"{stage} raw score/logit mismatch: max abs diff={max_difference:.8f}"
            )

        print(
            f"[{stage}] score/logit consistency: "
            f"VERIFIED "
            f"(max abs diff={max_difference:.8f})"
        )

    return (
        score.astype(np.float32),
        logit.astype(np.float32),
        {"score_source": (score_source), "logit_source": (logit_source)},
    )


def build_current_scalars(*, score, logit, threshold):
    entropy = binary_entropy_np(score)

    signed_distance = (score - float(threshold)).astype(np.float32)

    absolute_distance = np.abs(signed_distance).astype(np.float32)

    prediction = (score >= float(threshold)).astype(np.float32)

    feature = np.stack(
        [score, logit, entropy, signed_distance, absolute_distance, prediction], axis=1
    ).astype(np.float32)

    return (feature, entropy, prediction.astype(np.uint8))


def safe_replace(source: Path, target: Path):

    if target.exists():
        target.unlink()

    os.replace(source, target)


def summarize_auth_target(*, label, prediction):
    label = np.asarray(label, dtype=np.uint8)

    prediction = np.asarray(prediction, dtype=np.uint8)

    error = prediction != label

    spoof_mask = label == 1

    live_mask = label == 0

    spoof_to_live = spoof_mask & (prediction == 0)

    live_to_spoof = live_mask & (prediction == 1)

    return {
        "num_samples": int(len(label)),
        "errors": int(error.sum()),
        "error_rate": float(error.mean()),
        "spoof_to_live": int(spoof_to_live.sum()),
        "spoof_to_live_rate_among_spoof": float(
            spoof_to_live.sum() / max(1, spoof_mask.sum())
        ),
        "live_to_spoof": int(live_to_spoof.sum()),
        "live_to_spoof_rate_among_live": float(
            live_to_spoof.sum() / max(1, live_mask.sum())
        ),
        "live_samples": int(live_mask.sum()),
        "spoof_samples": int(spoof_mask.sum()),
    }


# ==========================================================
# Main
# ==========================================================


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Build Fold-specific OOF Auth Gate features "
            "from Temporary-B held-out outputs."
        )
    )

    parser.add_argument("--auth-oof-dir", type=str, required=True)

    parser.add_argument(
        "--face-gate-dir",
        type=str,
        required=True,
        help=(
            "Previously built Face-Gate feature directory. "
            "Used only for exact original_index/label alignment."
        ),
    )

    parser.add_argument(
        "--base-checkpoint",
        type=str,
        required=True,
        help=(
            "Fold-specific Temporary-B best checkpoint. "
            "Its fixed-DEV thresholds are used."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=("outputs/oof_gate_B_seed42/auth_gate_features/fold0_pilot"),
    )

    parser.add_argument("--chunk-size", type=int, default=8192)

    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    auth_dir = Path(args.auth_oof_dir)

    face_gate_dir = Path(args.face_gate_dir)

    checkpoint_path = Path(args.base_checkpoint)

    output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "manifest.json"

    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{manifest_path} already exists. Use --overwrite only if intended."
        )

    # ======================================================
    # Load Temporary-B metadata
    # ======================================================

    checkpoint = load_checkpoint(checkpoint_path)

    experiment = checkpoint.get("experiment")

    if experiment is not None and experiment != "oof_temporary_b":
        raise RuntimeError(
            f"Expected Temporary-B checkpoint, got experiment={experiment}"
        )

    threshold2 = get_dev_threshold(checkpoint=(checkpoint), stage="stage2")

    threshold3 = get_dev_threshold(checkpoint=(checkpoint), stage="stage3")

    if not (0.0 <= threshold2 <= 1.0):
        raise RuntimeError(f"Invalid Stage2 threshold: {threshold2}")

    if not (0.0 <= threshold3 <= 1.0):
        raise RuntimeError(f"Invalid Stage3 threshold: {threshold3}")

    print()

    print("=" * 100)

    print("OOF AUTH-GATE FEATURE CONSTRUCTION")

    print("=" * 100)

    print("Temporary-B checkpoint:", checkpoint_path)

    print("Stage2 DEV threshold:", threshold2)

    print("Stage3 DEV threshold:", threshold3)

    # ======================================================
    # Core alignment arrays
    # ======================================================

    auth_index = np.load(require_npy(auth_dir, "original_index.npy")).astype(np.int64)

    label = np.load(require_npy(auth_dir, "label.npy")).astype(np.uint8)

    if auth_index.ndim != 1:
        raise RuntimeError("Auth original_index must be 1-D.")

    if label.ndim != 1:
        label = label.reshape(-1)

    num_samples = len(auth_index)

    if len(label) != num_samples:
        raise RuntimeError("Auth label length mismatch.")

    if not np.all(np.isin(label, [0, 1])):
        raise RuntimeError("Auth labels must be 0/1.")

    if len(np.unique(auth_index)) != num_samples:
        raise RuntimeError("Duplicate Auth original_index.")

    # ======================================================
    # Exact alignment with Face Gate dataset
    # ======================================================

    face_index = np.load(require_npy(face_gate_dir, "original_index.npy")).astype(
        np.int64
    )

    face_label = np.load(require_npy(face_gate_dir, "label.npy")).astype(np.uint8)

    if not np.array_equal(auth_index, face_index):
        raise RuntimeError("Auth / Face-Gate original_index mismatch.")

    if not np.array_equal(label, face_label):
        raise RuntimeError("Auth / Face-Gate label mismatch.")

    print()

    print("Samples:", num_samples)

    print("[Alignment] Auth / Face-Gate original_index: VERIFIED")

    print("[Alignment] Auth / Face-Gate labels: VERIFIED")

    # ======================================================
    # Fused features
    # ======================================================

    fused2 = np.load(require_npy(auth_dir, "stage2_fused_feature.npy"), mmap_mode="r")

    fused3 = np.load(require_npy(auth_dir, "stage3_fused_feature.npy"), mmap_mode="r")

    if fused2.shape != (num_samples, 176):
        raise RuntimeError(f"Stage2 fused feature shape mismatch: {fused2.shape}")

    if fused3.shape != (num_samples, 224):
        raise RuntimeError(f"Stage3 fused feature shape mismatch: {fused3.shape}")

    print("Stage2 fused feature:", fused2.shape, fused2.dtype)

    print("Stage3 fused feature:", fused3.shape, fused3.dtype)

    # ======================================================
    # Scores / logits
    # ======================================================

    (score2, logit2, stage2_sources) = load_score_and_logit(
        directory=(auth_dir), stage="stage2", num_samples=(num_samples)
    )

    (score3, logit3, stage3_sources) = load_score_and_logit(
        directory=(auth_dir), stage="stage3", num_samples=(num_samples)
    )

    # ======================================================
    # Current-stage scalar state
    # ======================================================

    (scalar2, entropy2, prediction2) = build_current_scalars(
        score=(score2), logit=(logit2), threshold=(threshold2)
    )

    (scalar3, entropy3, prediction3) = build_current_scalars(
        score=(score3), logit=(logit3), threshold=(threshold3)
    )

    # ======================================================
    # Stage2 -> Stage3 transition
    # ======================================================

    probability_delta = (score3 - score2).astype(np.float32)

    logit_delta = (logit3 - logit2).astype(np.float32)

    entropy_delta = (entropy3 - entropy2).astype(np.float32)

    prediction_flip = (prediction3 != prediction2).astype(np.float32)

    transition23 = np.stack(
        [
            probability_delta,
            np.abs(probability_delta),
            logit_delta,
            np.abs(logit_delta),
            entropy_delta,
            prediction_flip,
        ],
        axis=1,
    ).astype(np.float32)

    # ======================================================
    # Dimensions
    # ======================================================

    stage2_dim = 176 + 6

    stage3_dim = 224 + 6 + 6 + 6

    if stage2_dim != 182:
        raise RuntimeError("Stage2 Auth Gate dim must be 182.")

    if stage3_dim != 242:
        raise RuntimeError("Stage3 Auth Gate dim must be 242.")

    # ======================================================
    # Feature names
    # ======================================================

    stage2_names = [f"stage2_fused_{index:03d}" for index in range(176)] + [
        f"stage2_{name}" for name in CURRENT_SCALAR_NAMES
    ]

    stage3_names = (
        [f"stage3_fused_{index:03d}" for index in range(224)]
        + [f"stage3_{name}" for name in CURRENT_SCALAR_NAMES]
        + [f"stage2_{name}" for name in CURRENT_SCALAR_NAMES]
        + TRANSITION_NAMES
    )

    if len(stage2_names) != 182:
        raise RuntimeError("Stage2 Auth feature schema mismatch.")

    if len(stage3_names) != 242:
        raise RuntimeError("Stage3 Auth feature schema mismatch.")

    # ======================================================
    # Output memmaps
    # ======================================================

    x2_tmp = output_dir / ".x2_auth.tmp.npy"

    x3_tmp = output_dir / ".x3_auth.tmp.npy"

    x2_path = output_dir / "x2_auth.npy"

    x3_path = output_dir / "x3_auth.npy"

    for path in [x2_tmp, x3_tmp]:
        if path.exists():
            path.unlink()

    x2 = open_memmap(x2_tmp, mode="w+", dtype=np.float32, shape=(num_samples, 182))

    x3 = open_memmap(x3_tmp, mode="w+", dtype=np.float32, shape=(num_samples, 242))

    chunk_size = int(args.chunk_size)

    if chunk_size <= 0:
        raise ValueError("--chunk-size must be positive.")

    print()

    print("Constructing Auth Gate features...")

    for start in range(0, num_samples, chunk_size):
        end = min(start + chunk_size, num_samples)

        u2 = np.asarray(fused2[start:end], dtype=np.float32)

        u3 = np.asarray(fused3[start:end], dtype=np.float32)

        if not np.isfinite(u2).all():
            raise RuntimeError("Non-finite Stage2 fused features.")

        if not np.isfinite(u3).all():
            raise RuntimeError("Non-finite Stage3 fused features.")

        x2_chunk = np.concatenate([u2, scalar2[start:end]], axis=1).astype(np.float32)

        x3_chunk = np.concatenate(
            [u3, scalar3[start:end], scalar2[start:end], transition23[start:end]],
            axis=1,
        ).astype(np.float32)

        if x2_chunk.shape[1] != 182:
            raise RuntimeError("x2_auth chunk dimension mismatch.")

        if x3_chunk.shape[1] != 242:
            raise RuntimeError("x3_auth chunk dimension mismatch.")

        if not np.isfinite(x2_chunk).all():
            raise RuntimeError("Non-finite x2_auth.")

        if not np.isfinite(x3_chunk).all():
            raise RuntimeError("Non-finite x3_auth.")

        x2[start:end] = x2_chunk

        x3[start:end] = x3_chunk

        if start == 0 or end == num_samples or end % (chunk_size * 5) == 0:
            print(f"  {end}/{num_samples}")

    x2.flush()
    x3.flush()

    del x2
    del x3

    safe_replace(x2_tmp, x2_path)

    safe_replace(x3_tmp, x3_path)

    # ======================================================
    # Auth risk targets
    # ======================================================

    risk2 = (prediction2 != label).astype(np.uint8)

    risk3 = (prediction3 != label).astype(np.uint8)

    # Security-critical subtype:
    # GT Spoof=1, predicted Live=0
    spoof_to_live2 = ((label == 1) & (prediction2 == 0)).astype(np.uint8)

    spoof_to_live3 = ((label == 1) & (prediction3 == 0)).astype(np.uint8)

    live_to_spoof2 = ((label == 0) & (prediction2 == 1)).astype(np.uint8)

    live_to_spoof3 = ((label == 0) & (prediction3 == 1)).astype(np.uint8)

    # ======================================================
    # Target consistency
    # ======================================================

    if not np.array_equal(risk2, (spoof_to_live2 | live_to_spoof2).astype(np.uint8)):
        raise RuntimeError("Stage2 error subtype decomposition failed.")

    if not np.array_equal(risk3, (spoof_to_live3 | live_to_spoof3).astype(np.uint8)):
        raise RuntimeError("Stage3 error subtype decomposition failed.")

    # ======================================================
    # Save targets / diagnostics
    # ======================================================

    np.save(output_dir / "original_index.npy", auth_index)

    np.save(output_dir / "label.npy", label)

    np.save(output_dir / "stage2_auth_score.npy", score2.astype(np.float32))

    np.save(output_dir / "stage3_auth_score.npy", score3.astype(np.float32))

    np.save(output_dir / "stage2_auth_prediction.npy", prediction2.astype(np.uint8))

    np.save(output_dir / "stage3_auth_prediction.npy", prediction3.astype(np.uint8))

    np.save(output_dir / "stage2_auth_risk_target.npy", risk2)

    np.save(output_dir / "stage3_auth_risk_target.npy", risk3)

    np.save(output_dir / "stage2_spoof_to_live_target.npy", spoof_to_live2)

    np.save(output_dir / "stage3_spoof_to_live_target.npy", spoof_to_live3)

    np.save(output_dir / "stage2_live_to_spoof_target.npy", live_to_spoof2)

    np.save(output_dir / "stage3_live_to_spoof_target.npy", live_to_spoof3)

    # ======================================================
    # Target summaries
    # ======================================================

    summary2 = summarize_auth_target(label=(label), prediction=(prediction2))

    summary3 = summarize_auth_target(label=(label), prediction=(prediction3))

    # S2 -> S3 current-risk transition
    repaired23 = (risk2 == 1) & (risk3 == 0)

    degraded23 = (risk2 == 0) & (risk3 == 1)

    persistent23 = (risk2 == 1) & (risk3 == 1)

    correct_both23 = (risk2 == 0) & (risk3 == 0)

    transition_summary = {
        "correct_both": int(correct_both23.sum()),
        "repair_s2_wrong_s3_correct": int(repaired23.sum()),
        "degrade_s2_correct_s3_wrong": int(degraded23.sum()),
        "persistent_wrong": int(persistent23.sum()),
    }

    target_summary = {
        "stage2": (summary2),
        "stage3": (summary3),
        "stage2_to_stage3": (transition_summary),
    }

    with (output_dir / "auth_risk_target_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(target_summary, f, indent=2, ensure_ascii=False)

    # ======================================================
    # Feature schema
    # ======================================================

    feature_schema = {
        "stage2": {
            "dimension": 182,
            "feature_names": (stage2_names),
            "formula": (
                "176 Stage2 fused features + 6 Stage2 current Auth-state features"
            ),
            "gate_time_information_only": True,
        },
        "stage3": {
            "dimension": 242,
            "feature_names": (stage3_names),
            "formula": (
                "224 Stage3 fused features "
                "+ 6 Stage3 current Auth-state features "
                "+ 6 Stage2 Auth-state features "
                "+ 6 Stage2->Stage3 transition features"
            ),
            "gate_time_information_only": True,
        },
        "current_auth_state": (CURRENT_SCALAR_NAMES),
        "stage2_to_stage3_transition": (TRANSITION_NAMES),
        "score_semantics": ("P(Spoof)"),
        "label_semantics": {"0": "Live", "1": "Spoof"},
        "stage2_dev_threshold": float(threshold2),
        "stage3_dev_threshold": float(threshold3),
        "stage4_information_used": False,
    }

    with (output_dir / "feature_schema.json").open("w", encoding="utf-8") as f:
        json.dump(feature_schema, f, indent=2, ensure_ascii=False)

    # ======================================================
    # Final validation
    # ======================================================

    x2_final = np.load(x2_path, mmap_mode="r")

    x3_final = np.load(x3_path, mmap_mode="r")

    if x2_final.shape != (num_samples, 182):
        raise RuntimeError(f"x2_auth shape mismatch: {x2_final.shape}")

    if x3_final.shape != (num_samples, 242):
        raise RuntimeError(f"x3_auth shape mismatch: {x3_final.shape}")

    # Chunked finite check
    for start in range(0, num_samples, chunk_size):
        end = min(start + chunk_size, num_samples)

        if not np.isfinite(x2_final[start:end]).all():
            raise RuntimeError("Final x2_auth contains non-finite values.")

        if not np.isfinite(x3_final[start:end]).all():
            raise RuntimeError("Final x3_auth contains non-finite values.")

    # ======================================================
    # Manifest
    # ======================================================

    manifest = {
        "experiment": ("oof_auth_gate_feature_pilot"),
        "pilot": True,
        "num_samples": int(num_samples),
        "auth_oof_dir": str(auth_dir.resolve()),
        "face_gate_dir": str(face_gate_dir.resolve()),
        "base_checkpoint": str(checkpoint_path.resolve()),
        "base_checkpoint_epoch": (checkpoint.get("epoch")),
        "stage2_threshold": float(threshold2),
        "stage3_threshold": float(threshold3),
        "stage2_sources": (stage2_sources),
        "stage3_sources": (stage3_sources),
        "auth_face_alignment": True,
        "stage2_feature_shape": [int(num_samples), 182],
        "stage3_feature_shape": [int(num_samples), 242],
        "stage4_information_used": False,
        "target_definition": (
            "1 iff current-stage Auth prediction "
            "is incorrect using that Temporary-B "
            "stage's fixed-DEV threshold"
        ),
        "target_summary": (target_summary),
    }

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # ======================================================
    # Console report
    # ======================================================

    print()

    print("=" * 100)

    print("OOF AUTH-GATE FEATURE CONSTRUCTION COMPLETE")

    print("=" * 100)

    print("Samples:", num_samples)

    print("x2_auth:", tuple(x2_final.shape), x2_final.dtype)

    print("x3_auth:", tuple(x3_final.shape), x3_final.dtype)

    print()

    print("Stage2 threshold:", threshold2)

    print(json.dumps(summary2, indent=2))

    print()

    print("Stage3 threshold:", threshold3)

    print(json.dumps(summary3, indent=2))

    print()

    print("S2 -> S3 Auth-risk transition:")

    print(json.dumps(transition_summary, indent=2))

    print()

    print("Stage4 information used:", False)

    print("Auth / Face-Gate row alignment:", "VERIFIED")

    print()

    print("x2:", x2_path)

    print("x3:", x3_path)

    print("Schema:", output_dir / "feature_schema.json")

    print("Manifest:", manifest_path)

    print("=" * 100)


if __name__ == "__main__":
    main()
