from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


# Numerical checks


def check_model_parameters_finite(model):
    bad_parameters = []

    for name, param in model.named_parameters():
        if not torch.isfinite(param.detach()).all():
            bad_parameters.append(name)

    if bad_parameters:
        raise RuntimeError(
            "Checkpoint contains non-finite "
            "model parameters. "
            f"First bad parameters: "
            f"{bad_parameters[:20]}"
        )

    print("[Model] All checkpoint parameters finite.")


def validate_test_predictions(predictions, output_dir: Path):
    if "score" not in predictions.columns:
        raise KeyError("Official Test predictions do not contain a 'score' column.")

    scores = predictions["score"].to_numpy(dtype=np.float64)

    finite_mask = np.isfinite(scores)

    num_bad = int((~finite_mask).sum())

    if num_bad > 0:
        bad_predictions = predictions.loc[~finite_mask].copy()

        bad_path = output_dir / "test_nonfinite_predictions.csv"

        raw_path = output_dir / "test_predictions_raw.csv"

        bad_predictions.to_csv(bad_path, index=False)

        predictions.to_csv(raw_path, index=False)

        raise RuntimeError(f"Official Test produced {num_bad} non-finite scores.")

    print(f"[Numerical Check] Official Test scores finite: {len(scores)}/{len(scores)}")

    return scores


def validate_test_labels(labels):
    labels = np.asarray(labels, dtype=np.int64)

    unique_labels = set(np.unique(labels).tolist())

    if unique_labels != {0, 1}:
        raise RuntimeError(
            "Official Test labels must contain "
            f"exactly {{0, 1}}, got "
            f"{sorted(unique_labels)}"
        )

    num_live = int((labels == 0).sum())

    num_spoof = int((labels == 1).sum())

    print("[Labels] Live:", num_live)

    print("[Labels] Spoof:", num_spoof)

    return (num_live, num_spoof)


# BBox cache validation


def validate_test_bbox_cache(bbox_cache_path: Path, expected_samples: int):
    if not bbox_cache_path.exists():
        raise FileNotFoundError(
            f"Official Test bbox cache not found: {bbox_cache_path}"
        )

    cache = np.load(bbox_cache_path, mmap_mode="r", allow_pickle=False)

    if cache.shape != (expected_samples, 4):
        raise RuntimeError(
            "Official Test bbox cache shape mismatch: "
            f"{cache.shape}, expected "
            f"({expected_samples}, 4)"
        )

    if not np.isfinite(cache).all():
        bad_rows = np.where(~np.isfinite(cache).all(axis=1))[0]

        raise RuntimeError(
            "Official Test bbox cache contains "
            "non-finite rows: "
            f"{bad_rows[:20].tolist()}"
        )

    if np.any(cache[:, 2:] <= 0):
        raise RuntimeError(
            "Official Test bbox cache contains non-positive width/height."
        )

    print("[BBox Cache] Validation passed.")

    print("[BBox Cache] Shape:", cache.shape)

    print("[BBox Cache] Invalid rows: 0")


# Main
