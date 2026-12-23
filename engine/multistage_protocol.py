"""Subject-disjoint splits, cached boxes and DEV threshold selection.

Recovered training utilities shared by both multi-stage training scripts.
"""

from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from torch.utils.data import WeightedRandomSampler
from metrics.fas_metrics import calculate_fas_metrics


def oof_provenance(fold_id, train_indices, dev_indices):
    """Bind a temporary model to its eligible rows, before live-only filtering."""

    def digest(indices):
        rows = np.sort(np.asarray(indices, dtype="<i8"))
        return hashlib.sha256(rows.tobytes()).hexdigest()

    return {
        "oof_fold": int(fold_id),
        "oof_train_indices_sha256": digest(train_indices),
        "oof_dev_indices_sha256": digest(dev_indices),
    }


def make_subject_disjoint_split(records, dev_ratio: float, seed: int):
    """
    Split Official Train into Train / Dev.

    Requirements:
        - Subject-disjoint
        - Approximately stratified by Live/Spoof
        - Official Test is never touched
    """

    labels = np.asarray([int(record["label"]) for record in records], dtype=np.int64)

    groups = np.asarray([str(record["subject_id"]) for record in records])

    indices = np.arange(len(records))

    n_splits = max(2, int(round(1.0 / dev_ratio)))

    try:
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )

        train_idx, dev_idx = next(splitter.split(indices, labels, groups))

    except Exception as exc:
        print(f"[WARNING] StratifiedGroupKFold failed: {exc}")

        print("[WARNING] Falling back to GroupShuffleSplit.")

        splitter = GroupShuffleSplit(n_splits=1, test_size=dev_ratio, random_state=seed)

        train_idx, dev_idx = next(splitter.split(indices, labels, groups))

    train_idx = np.asarray(train_idx, dtype=np.int64)

    dev_idx = np.asarray(dev_idx, dtype=np.int64)

    train_subjects = set(groups[train_idx])

    dev_subjects = set(groups[dev_idx])

    overlap = train_subjects & dev_subjects

    if overlap:
        raise RuntimeError("Subject leakage detected between Train and Dev.")

    return train_idx, dev_idx


def load_or_create_split(records, split_path: Path, dev_ratio: float, seed: int):
    """
    Reuse exactly the same Train/Dev split across
    different backbone experiments.
    """

    split_path.parent.mkdir(parents=True, exist_ok=True)

    if split_path.exists():
        print("[Split] Loading existing split:")
        print(split_path)

        data = np.load(split_path)

        train_idx = data["train_idx"].astype(np.int64)

        dev_idx = data["dev_idx"].astype(np.int64)

        return (train_idx, dev_idx)

    print("[Split] Creating new subject-disjoint split...")

    train_idx, dev_idx = make_subject_disjoint_split(
        records=records, dev_ratio=dev_ratio, seed=seed
    )

    np.savez_compressed(split_path, train_idx=train_idx, dev_idx=dev_idx)

    return (train_idx, dev_idx)


# Invalid BBox handling


def load_invalid_bbox_indices(invalid_report_path: Path | None, total_records: int):
    """
    Load invalid original annotation indices.

    The existing Train/Dev split file is NOT modified.
    Invalid samples are removed only at runtime.
    """

    if invalid_report_path is None:
        return np.asarray([], dtype=np.int64)

    if not invalid_report_path.exists():
        raise FileNotFoundError(f"Invalid bbox report not found: {invalid_report_path}")

    with invalid_report_path.open("r", encoding="utf-8") as f:
        report = json.load(f)

    if report.get("split") != "train":
        raise ValueError(
            f"E1 requires a TRAIN bbox invalid report, got split={report.get('split')}"
        )

    report_total = int(report.get("total_records", -1))

    if report_total != total_records:
        raise ValueError(
            "Invalid bbox report does not match "
            "current annotation length: "
            f"{report_total} vs {total_records}"
        )

    records = report.get("records", [])

    indices = np.asarray([int(item["index"]) for item in records], dtype=np.int64)

    if indices.size == 0:
        return indices

    if np.any(indices < 0):
        raise ValueError("Invalid bbox report contains negative indices.")

    if np.any(indices >= total_records):
        raise ValueError(
            "Invalid bbox report contains indices outside annotation range."
        )

    indices = np.unique(indices)

    return indices


def validate_bbox_cache(
    bbox_cache_path: Path | None, invalid_indices, total_records: int
):
    """
    Validate bbox cache before starting training.
    """

    if bbox_cache_path is None:
        return

    if not bbox_cache_path.exists():
        raise FileNotFoundError(f"BBox cache not found: {bbox_cache_path}")

    cache = np.load(bbox_cache_path, mmap_mode="r", allow_pickle=False)

    if cache.shape != (total_records, 4):
        raise ValueError(
            f"BBox cache shape mismatch: {cache.shape}, expected ({total_records}, 4)"
        )

    invalid_mask = ~np.isfinite(cache).all(axis=1)

    cache_invalid_indices = np.where(invalid_mask)[0].astype(np.int64)

    expected_invalid_indices = np.asarray(invalid_indices, dtype=np.int64)

    if not np.array_equal(
        np.sort(cache_invalid_indices), np.sort(expected_invalid_indices)
    ):
        raise RuntimeError(
            "BBox cache invalid rows do not match "
            "invalid bbox report.\n"
            f"Cache invalid: "
            f"{cache_invalid_indices.tolist()}\n"
            f"Report invalid: "
            f"{expected_invalid_indices.tolist()}"
        )

    valid_mask = ~invalid_mask

    if valid_mask.any():
        valid_bbox = cache[valid_mask]

        if not np.isfinite(valid_bbox).all():
            raise RuntimeError("Valid bbox rows contain non-finite values.")

        if np.any(valid_bbox[:, 2:] <= 0):
            raise RuntimeError(
                "BBox cache contains valid rows with non-positive width/height."
            )

    print("[BBox Cache] Validation passed.")

    print("[BBox Cache] Shape:", cache.shape)

    print("[BBox Cache] Invalid rows:", int(invalid_mask.sum()))


def filter_invalid_indices(indices, invalid_indices):
    """
    Remove invalid original annotation indices while
    preserving every other split index.
    """

    indices = np.asarray(indices, dtype=np.int64)

    invalid_indices = np.asarray(invalid_indices, dtype=np.int64)

    if invalid_indices.size == 0:
        return (indices, np.asarray([], dtype=np.int64))

    remove_mask = np.isin(indices, invalid_indices)

    removed = indices[remove_mask]

    filtered = indices[~remove_mask]

    return (filtered, removed)


# Balanced sampler


def build_balanced_sampler(records, indices, seed: int):
    """
    Each training epoch samples approximately:
        50% Live
        50% Spoof
    """

    labels = np.asarray([int(records[idx]["label"]) for idx in indices], dtype=np.int64)

    class_counts = np.bincount(labels, minlength=2)

    if np.any(class_counts == 0):
        raise RuntimeError("Balanced sampler received a split missing one class.")

    class_weights = 1.0 / class_counts.astype(np.float64)

    sample_weights = class_weights[labels]

    generator = torch.Generator()

    generator.manual_seed(seed)

    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(indices),
        replacement=True,
        generator=generator,
    )


def build_warmup_cosine_scheduler(
    optimizer, steps_per_epoch: int, epochs: int, warmup_epochs: int
):
    """
    Linear warmup + cosine decay.
    Scheduler is stepped once per optimizer update.
    """

    total_steps = steps_per_epoch * epochs

    warmup_steps = steps_per_epoch * warmup_epochs

    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)

        remaining_steps = max(1, total_steps - warmup_steps)

        progress = (step - warmup_steps) / remaining_steps

        progress = min(max(progress, 0.0), 1.0)

        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


# DEV threshold


def find_best_acer_threshold(labels, scores, num_steps: int = 1001):
    """
    Calibrate P(Spoof) threshold on DEV only.

    0 = Live
    1 = Spoof

    score >= threshold -> Spoof
    score < threshold  -> Live
    """

    labels = np.asarray(labels, dtype=np.int64)

    scores = np.asarray(scores, dtype=np.float64)

    if not np.isfinite(scores).all():
        raise RuntimeError("find_best_acer_threshold received non-finite scores.")

    live_mask = labels == 0

    spoof_mask = labels == 1

    num_live = int(live_mask.sum())

    num_spoof = int(spoof_mask.sum())

    if num_live == 0 or num_spoof == 0:
        raise RuntimeError("DEV split must contain both Live and Spoof samples.")

    thresholds = np.linspace(0.0, 1.0, num_steps)

    best_threshold = 0.5
    best_acer = float("inf")

    for threshold in thresholds:
        spoof_to_live = np.sum(scores[spoof_mask] < threshold)

        apcer = spoof_to_live / num_spoof

        live_to_spoof = np.sum(scores[live_mask] >= threshold)

        bpcer = live_to_spoof / num_live

        acer = (apcer + bpcer) / 2.0

        if acer < best_acer:
            best_acer = float(acer)

            best_threshold = float(threshold)

    best_metrics = calculate_fas_metrics(
        labels=labels, scores=scores, threshold=best_threshold
    )

    return (best_threshold, best_metrics)


# Split summary


def describe_split(records, indices):
    labels = [int(records[idx]["label"]) for idx in indices]

    subjects = {str(records[idx]["subject_id"]) for idx in indices}

    labels = np.asarray(labels, dtype=np.int64)

    return {
        "num_samples": int(len(indices)),
        "num_live": int((labels == 0).sum()),
        "num_spoof": int((labels == 1).sum()),
        "num_subjects": int(len(subjects)),
    }


# Numerical safety


def check_model_parameters_finite(model, epoch: int):
    """
    Make sure training did not create NaN / Inf parameters.
    """

    bad_parameters = []

    for name, param in model.named_parameters():
        if not torch.isfinite(param.detach()).all():
            bad_parameters.append(name)

    if bad_parameters:
        raise RuntimeError(
            "Non-finite model parameters "
            f"detected after Epoch {epoch}. "
            f"First bad parameters: "
            f"{bad_parameters[:20]}"
        )

    print(f"[Numerical Check] Epoch {epoch}: all model parameters are finite.")


def check_train_metrics_finite(train_metrics, epoch: int):
    """
    Basic sanity check for epoch-level training metrics.
    """

    for key in ("loss", "accuracy_at_0.5"):
        if key not in train_metrics:
            continue

        value = float(train_metrics[key])

        if not np.isfinite(value):
            raise RuntimeError(
                f"Non-finite training metric after Epoch {epoch}: {key}={value}"
            )


def validate_dev_predictions(
    dev_predictions: pd.DataFrame, output_dir: Path, epoch: int
):
    """
    Refuse to silently drop or replace non-finite DEV scores.

    If bad predictions exist, save the exact offending
    samples before raising an error.
    """

    if "score" not in dev_predictions.columns:
        raise KeyError("DEV predictions do not contain a 'score' column.")

    scores = dev_predictions["score"].to_numpy(dtype=np.float64)

    finite_mask = np.isfinite(scores)

    num_bad = int((~finite_mask).sum())

    if num_bad > 0:
        bad_predictions = dev_predictions.loc[~finite_mask].copy()

        bad_path = output_dir / (f"dev_nonfinite_predictions_epoch{epoch:03d}.csv")

        bad_predictions.to_csv(bad_path, index=False)

        # Also preserve all raw DEV predictions from
        # this failed evaluation for diagnosis.
        raw_path = output_dir / (f"dev_predictions_raw_epoch{epoch:03d}.csv")

        dev_predictions.to_csv(raw_path, index=False)

        print()
        print("[ERROR] Non-finite DEV scores detected:", num_bad)

        print("[ERROR] Offending samples saved to:", bad_path)

        print("[ERROR] Full raw DEV predictions saved to:", raw_path)

        print("[ERROR] First offending paths:")

        if "path" in bad_predictions.columns:
            for path in bad_predictions["path"].head(10).tolist():
                print("  ", path)

        raise RuntimeError(
            f"DEV produced {num_bad} "
            "non-finite scores. "
            "Threshold calibration was aborted."
        )

    print(f"[Numerical Check] DEV scores finite: {len(scores)}/{len(scores)}")

    return scores
