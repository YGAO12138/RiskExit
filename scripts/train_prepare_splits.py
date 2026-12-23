"""Prepare the annotation-aligned box cache and subject-disjoint partitions.

The OOF writer implements the input contract of train_oof_temporary_b. It
generates new folds and does not assume access to the original split files.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scripts.make_formal_oof_folds import assign_subjects_k3

from engine.bbox_cache import build_bbox_cache
from engine.multistage_protocol import (
    filter_invalid_indices,
    load_invalid_bbox_indices,
    load_or_create_split,
    validate_bbox_cache,
)


def subject_folds(records, train, dev, seed):
    groups = np.array([str(r["subject_id"]) for r in records])
    labels = np.array([int(r["label"]) for r in records])
    if np.intersect1d(groups[train], groups[dev]).size:
        raise ValueError("Train and DEV subjects overlap.")
    if len(np.unique(groups[train])) < 3:
        raise ValueError("Insufficient training subjects to form OOF folds.")
    if np.unique(labels[dev]).size != 2:
        raise ValueError("DEV must include both live and spoof samples.")
    result = {"valid_original_train_idx": train, "valid_original_dev_idx": dev}
    # Keep the original sorted-subject tie breaking and canonical row order.
    counts = {}
    for idx in train:
        stats = counts.setdefault(groups[idx], {"total": 0, "live": 0, "spoof": 0})
        stats["total"] += 1
        stats["spoof" if labels[idx] else "live"] += 1
    assignment, _, _, _ = assign_subjects_k3(
        subjects=sorted(counts), subject_stats=counts, seed=seed
    )
    fold_ids = np.asarray([assignment[groups[idx]] for idx in train])
    for i in range(3):
        held = train[fold_ids == i]
        fit = train[fold_ids != i]
        if len(held) == 0 or np.unique(labels[fit]).size != 2:
            raise ValueError(f"Fold {i} is empty or has a single training class.")
        result[f"fold{i}_train_idx"] = fit
        result[f"fold{i}_holdout_idx"] = held
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-ratio", type=float, default=0.10)
    args = parser.parse_args()
    if not 0 < args.dev_ratio < 1:
        parser.error("Use a DEV ratio between zero and one.")
    cache = args.output_dir / "bbox_cache" / f"celeba_spoof_{args.split}_bbox.npy"
    dataset = build_bbox_cache(args.root, args.split, cache, args.workers)
    if args.split == "test":
        return
    records = dataset.records
    invalid = load_invalid_bbox_indices(
        cache.with_name(cache.stem + "_invalid.json"), len(records)
    )
    validate_bbox_cache(cache, invalid, len(records))
    output = args.output_dir / "splits"
    train, dev = load_or_create_split(
        records, output / "train_dev.npz", args.dev_ratio, args.seed
    )
    if not np.array_equal(
        np.sort(np.concatenate([train, dev])), np.arange(len(records))
    ):
        raise ValueError(
            "Existing split does not partition the annotations. Use a new output directory."
        )
    valid_train, _ = filter_invalid_indices(train, invalid)
    valid_dev, _ = filter_invalid_indices(dev, invalid)
    partitions = subject_folds(records, valid_train, valid_dev, args.seed)
    np.savez_compressed(output / "oof.npz", **partitions)
    print(f"Prepared three subject-disjoint folds under {output}")


if __name__ == "__main__":
    main()
