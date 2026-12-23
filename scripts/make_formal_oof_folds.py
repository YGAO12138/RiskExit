from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


# Helpers


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def normalize_parts(path_string: str):
    s = str(path_string).replace("\\", "/")
    return [p for p in s.split("/") if p not in ("", ".")]


# Candidate subject-ID extractors
#
# We do NOT blindly assume which path component is subject.
# Existing 2-fold subject-wise pilot is used to validate it.


def build_subject_strategies():
    strategies = {}

    def after_marker(marker):
        def fn(path_string):
            parts = normalize_parts(path_string)
            lower = [p.lower() for p in parts]
            if marker not in lower:
                return None
            i = lower.index(marker)
            if i + 1 >= len(parts) - 0:
                return None
            return parts[i + 1]

        return fn

    strategies["component_after_train"] = after_marker("train")
    strategies["component_after_training"] = after_marker("training")

    def first_numeric_dir(path_string):
        parts = normalize_parts(path_string)
        dirs = parts[:-1]
        for p in dirs:
            if re.fullmatch(r"\d+", p):
                return p
        return None

    strategies["first_numeric_directory"] = first_numeric_dir

    def last_numeric_dir(path_string):
        parts = normalize_parts(path_string)
        dirs = parts[:-1]
        numeric = [p for p in dirs if re.fullmatch(r"\d+", p)]
        if not numeric:
            return None
        return numeric[-1]

    strategies["last_numeric_directory"] = last_numeric_dir

    # Generic directory component positions.
    #
    # filename itself is excluded.
    for component_index in range(0, 8):

        def make_forward(index):
            def fn(path_string):
                dirs = normalize_parts(path_string)[:-1]
                if index >= len(dirs):
                    return None
                return dirs[index]

            return fn

        strategies[f"directory_from_start_{component_index}"] = make_forward(
            component_index
        )
    for offset in range(1, 8):

        def make_backward(off):
            def fn(path_string):
                dirs = normalize_parts(path_string)[:-1]
                if off > len(dirs):
                    return None
                return dirs[-off]

            return fn

        strategies[f"directory_from_end_{offset}"] = make_backward(offset)
    return strategies


# Validate candidate subject strategy against old 2-fold
#
# Correct strategy should give:
#
# - exactly 7374 subjects
# - no subject split across Fold0/Fold1 holdouts
# - 3687 subjects in each pilot holdout


def validate_subject_strategy(
    *,
    paths,
    valid_train_idx,
    pilot_fold0_holdout,
    pilot_fold1_holdout,
    strategy_name,
    strategy_fn,
    expected_subjects,
):
    fold_membership = np.full(len(paths), -1, dtype=np.int8)
    fold_membership[pilot_fold0_holdout] = 0
    fold_membership[pilot_fold1_holdout] = 1
    subject_folds = {}
    subject_counts = defaultdict(int)
    missing = 0
    conflicts = 0
    for original_idx in valid_train_idx:
        subject = strategy_fn(paths[int(original_idx)])
        if subject is None:
            missing += 1
            continue
        subject = str(subject)
        fold = int(fold_membership[int(original_idx)])
        if fold not in (0, 1):
            return {
                "valid": False,
                "reason": ("sample missing from pilot holdout union"),
            }
        subject_counts[subject] += 1
        if subject not in subject_folds:
            subject_folds[subject] = fold
        elif subject_folds[subject] != fold:
            conflicts += 1
    unique_subjects = len(subject_folds)
    fold0_subjects = sum(1 for fold in subject_folds.values() if fold == 0)
    fold1_subjects = sum(1 for fold in subject_folds.values() if fold == 1)
    valid = (
        missing == 0
        and conflicts == 0
        and unique_subjects == expected_subjects
        and fold0_subjects == expected_subjects // 2
        and fold1_subjects == expected_subjects // 2
    )
    return {
        "valid": bool(valid),
        "strategy": (strategy_name),
        "missing_subject_ids": int(missing),
        "subject_conflicts": int(conflicts),
        "unique_subjects": int(unique_subjects),
        "fold0_subjects": int(fold0_subjects),
        "fold1_subjects": int(fold1_subjects),
    }


# K=3 balanced subject assignment
#
# Objective balances:
# - total samples
# - Live samples
# - Spoof samples
#
# while enforcing almost/equal subject capacity per fold.


def assign_subjects_k3(*, subjects, subject_stats, seed):
    k = 3
    rng = np.random.default_rng(seed)
    n_subjects = len(subjects)

    # 7374 / 3 = 2458 exactly here.
    base = n_subjects // k
    remainder = n_subjects % k
    capacities = np.asarray(
        [base + (1 if fold < remainder else 0) for fold in range(k)], dtype=np.int64
    )
    total_samples = sum(subject_stats[s]["total"] for s in subjects)
    total_live = sum(subject_stats[s]["live"] for s in subjects)
    total_spoof = sum(subject_stats[s]["spoof"] for s in subjects)
    target = np.asarray(
        [total_samples / k, total_live / k, total_spoof / k], dtype=np.float64
    )

    # Random tie key, then place large subjects first.
    random_tie = {s: float(rng.random()) for s in subjects}
    ordered_subjects = sorted(
        subjects,
        key=lambda s: (
            -subject_stats[s]["total"],
            -subject_stats[s]["spoof"],
            random_tie[s],
        ),
    )
    fold_counts = np.zeros((k, 3), dtype=np.float64)
    fold_subject_counts = np.zeros(k, dtype=np.int64)
    assignment = {}

    # Avoid division by zero.
    normalization = np.maximum(target, 1.0)
    for subject in ordered_subjects:
        vector = np.asarray(
            [
                subject_stats[subject]["total"],
                subject_stats[subject]["live"],
                subject_stats[subject]["spoof"],
            ],
            dtype=np.float64,
        )
        candidates = [
            fold for fold in range(k) if fold_subject_counts[fold] < capacities[fold]
        ]
        if not candidates:
            raise RuntimeError("No fold has remaining subject capacity.")
        best_fold = None
        best_key = None
        for fold in candidates:
            test_counts = fold_counts.copy()
            test_counts[fold] += vector

            # Global balance objective.
            deviation = (test_counts - target[None, :]) / normalization[None, :]
            objective = float(np.square(deviation).sum())

            # Tie-break:
            # prefer fewer samples, then fewer subjects.
            tie_key = (
                objective,
                float(fold_counts[fold, 0]),
                int(fold_subject_counts[fold]),
                int(fold),
            )
            if best_key is None or tie_key < best_key:
                best_key = tie_key
                best_fold = fold
        assignment[subject] = int(best_fold)
        fold_counts[best_fold] += vector
        fold_subject_counts[best_fold] += 1
    if not np.array_equal(fold_subject_counts, capacities):
        raise RuntimeError("Final subject capacities mismatch.")
    return (assignment, fold_counts, fold_subject_counts, target)


# Main


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metadata-path",
        default=("./data/CelebA-Spoof/metas/intra_test/train_label.json"),
    )
    parser.add_argument(
        "--split-path",
        default=("outputs/splits/celeba_spoof_intra_train_dev_seed42.npz"),
    )
    parser.add_argument(
        "--pilot-fold-path",
        default=(
            "outputs/oof_gate_B_seed42/"
            "subject_folds_2pilot/"
            "oof_subject_folds_2pilot.npz"
        ),
    )
    parser.add_argument(
        "--output-dir", default=("outputs/oof_gate_B_seed42/subject_folds_3formal")
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expected-subjects", type=int, default=7374)
    args = parser.parse_args()
    metadata_path = Path(args.metadata_path)
    split_path = Path(args.split_path)
    pilot_path = Path(args.pilot_fold_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print()
    print("=" * 110)
    print("FORMAL K=3 SUBJECT-WISE OOF FOLD BUILDER")
    print("=" * 110)
    print("Seed:", args.seed)

    # Load original split and existing pilot
    split = np.load(split_path)
    pilot = np.load(pilot_path)
    original_train_idx = split["train_idx"].astype(np.int64)
    original_dev_idx = split["dev_idx"].astype(np.int64)
    valid_train_idx = pilot["valid_original_train_idx"].astype(np.int64)
    valid_dev_idx = pilot["valid_original_dev_idx"].astype(np.int64)
    pilot_h0 = pilot["fold0_holdout_idx"].astype(np.int64)
    pilot_h1 = pilot["fold1_holdout_idx"].astype(np.int64)

    # Canonical index sanity
    if not np.array_equal(np.sort(original_train_idx), np.sort(valid_train_idx)):
        raise RuntimeError("Formal Train differs from pilot valid_original_train_idx.")
    if np.intersect1d(valid_train_idx, valid_dev_idx).size != 0:
        raise RuntimeError("Train/valid-DEV sample overlap.")
    if np.intersect1d(pilot_h0, pilot_h1).size != 0:
        raise RuntimeError("Pilot holdouts overlap.")
    pilot_union = np.sort(np.concatenate([pilot_h0, pilot_h1]))
    if not np.array_equal(pilot_union, np.sort(valid_train_idx)):
        raise RuntimeError("Pilot holdout union != valid original Train.")
    invalid_dev = np.setdiff1d(original_dev_idx, valid_dev_idx)
    print()
    print("Original Train:", len(original_train_idx))
    print("Valid Train:", len(valid_train_idx))
    print("Original DEV:", len(original_dev_idx))
    print("Valid DEV:", len(valid_dev_idx))
    print("Excluded invalid DEV rows:", invalid_dev.tolist())

    # Metadata
    print()
    print("[Load] Metadata:")
    print(metadata_path)
    metadata = load_json(metadata_path)
    if not isinstance(metadata, dict):
        raise RuntimeError("Expected train_label.json to be a JSON object/dict.")
    paths = list(metadata.keys())
    records = list(metadata.values())
    if len(paths) <= max(int(valid_train_idx.max()), int(valid_dev_idx.max())):
        raise RuntimeError("Metadata length is inconsistent with original indices.")
    print("Metadata records:", len(paths))

    # Auto-detect subject extractor using 2-fold pilot
    strategies = build_subject_strategies()
    valid_strategies = []
    print()
    print("=" * 110)
    print("SUBJECT-ID STRATEGY VALIDATION")
    print("=" * 110)
    for name, fn in strategies.items():
        result = validate_subject_strategy(
            paths=paths,
            valid_train_idx=(valid_train_idx),
            pilot_fold0_holdout=(pilot_h0),
            pilot_fold1_holdout=(pilot_h1),
            strategy_name=name,
            strategy_fn=fn,
            expected_subjects=(args.expected_subjects),
        )
        if result.get("valid", False):
            valid_strategies.append((name, fn, result))
            print("[VALID]", result)
    if len(valid_strategies) == 0:
        print()
        print(
            "No automatically tested path strategy "
            "exactly reproduced the known "
            "subject-wise 2-fold pilot."
        )
        print("Example metadata paths:")
        for i in valid_train_idx[:10]:
            print(int(i), paths[int(i)])
        raise RuntimeError("Could not establish subject-ID extraction.")

    # If multiple equivalent strategies exist,
    # use the first one; validation guarantees same
    # expected subject partition structure.
    strategy_name, subject_fn, strategy_report = valid_strategies[0]
    print()
    print("Selected subject strategy:", strategy_name)

    # Build subject IDs + labels
    subject_of_index = {}
    subject_stats = defaultdict(lambda: {"total": 0, "live": 0, "spoof": 0})
    train_subjects = set()
    dev_subjects = set()
    for original_idx in valid_train_idx:
        i = int(original_idx)
        subject = subject_fn(paths[i])
        if subject is None:
            raise RuntimeError(f"No subject for Train row {i}: {paths[i]}")
        subject = str(subject)
        record = records[i]
        if len(record) < 44:
            raise RuntimeError(f"Metadata row {i} has {len(record)} fields.")
        fas_label = int(record[43])
        if fas_label not in (0, 1):
            raise RuntimeError(f"Invalid FAS label at {i}: {fas_label}")
        subject_of_index[i] = subject
        train_subjects.add(subject)
        subject_stats[subject]["total"] += 1
        if fas_label == 0:
            subject_stats[subject]["live"] += 1
        else:
            subject_stats[subject]["spoof"] += 1

    # Check original Train/DEV subject disjointness.
    # This is important because temporary B uses fixed DEV.
    for original_idx in valid_dev_idx:
        i = int(original_idx)
        subject = subject_fn(paths[i])
        if subject is None:
            raise RuntimeError(f"No subject for DEV row {i}: {paths[i]}")
        dev_subjects.add(str(subject))
    train_dev_subject_overlap = sorted(train_subjects & dev_subjects)
    print()
    print("=" * 110)
    print("TRAIN / DEV SUBJECT CHECK")
    print("=" * 110)
    print("Train subjects:", len(train_subjects))
    print("DEV subjects:", len(dev_subjects))
    print("Train/DEV subject overlap:", len(train_dev_subject_overlap))
    if train_dev_subject_overlap:
        print("First overlapping subjects:", train_dev_subject_overlap[:20])
        raise RuntimeError(
            "Fixed DEV is NOT subject-disjoint "
            "from formal Train. Stop before formal OOF."
        )
    if len(train_subjects) != args.expected_subjects:
        raise RuntimeError(
            f"Expected {args.expected_subjects} "
            f"Train subjects, got "
            f"{len(train_subjects)}."
        )

    # Global class counts
    global_live = sum(x["live"] for x in subject_stats.values())
    global_spoof = sum(x["spoof"] for x in subject_stats.values())
    print()
    print("Formal Train samples:", len(valid_train_idx))
    print("  Live:", global_live)
    print("  Spoof:", global_spoof)
    if global_live + global_spoof != len(valid_train_idx):
        raise RuntimeError("Global class count mismatch.")

    # Assign subjects to formal K=3 folds
    subjects = sorted(train_subjects)
    (assignment, fold_counts, fold_subject_counts, target) = assign_subjects_k3(
        subjects=subjects, subject_stats=(subject_stats), seed=(args.seed)
    )

    # Build fold arrays preserving canonical Train order
    fold_holdout_idx = []
    fold_train_idx = []
    subject_array = np.asarray(
        [subject_of_index[int(i)] for i in valid_train_idx], dtype=object
    )
    for fold in range(3):
        holdout_mask = np.asarray(
            [assignment[subject] == fold for subject in subject_array], dtype=bool
        )
        holdout_idx = valid_train_idx[holdout_mask]
        train_idx = valid_train_idx[~holdout_mask]
        fold_holdout_idx.append(holdout_idx)
        fold_train_idx.append(train_idx)

    # Formal strict validation
    print()
    print("=" * 110)
    print("FORMAL K=3 VALIDATION")
    print("=" * 110)

    # Holdout pairwise disjoint
    for i in range(3):
        for j in range(i + 1, 3):
            overlap = np.intersect1d(fold_holdout_idx[i], fold_holdout_idx[j])
            if len(overlap) != 0:
                raise RuntimeError(f"Fold{i}/Fold{j} holdout overlap: {len(overlap)}")

    # Every sample appears exactly once as holdout
    all_holdout = np.concatenate(fold_holdout_idx)
    unique_holdout, counts = np.unique(all_holdout, return_counts=True)
    if not np.all(counts == 1):
        raise RuntimeError(
            "Some Train samples appear multiple times as formal holdout."
        )
    if not np.array_equal(np.sort(unique_holdout), np.sort(valid_train_idx)):
        raise RuntimeError("Formal holdout union does not cover complete valid Train.")

    # Per-fold Train/Holdout sample + subject disjointness
    report_folds = []
    for fold in range(3):
        holdout_idx = fold_holdout_idx[fold]
        train_idx = fold_train_idx[fold]
        sample_overlap = np.intersect1d(train_idx, holdout_idx)
        if len(sample_overlap) != 0:
            raise RuntimeError(f"Fold{fold} Train/Holdout sample overlap.")
        union = np.sort(np.concatenate([train_idx, holdout_idx]))
        if not np.array_equal(union, np.sort(valid_train_idx)):
            raise RuntimeError(f"Fold{fold} complement failure.")
        holdout_subjects = {subject_of_index[int(i)] for i in holdout_idx}
        train_subjects_fold = {subject_of_index[int(i)] for i in train_idx}
        subject_overlap = holdout_subjects & train_subjects_fold
        if subject_overlap:
            raise RuntimeError(f"Fold{fold}: Train/Holdout subject overlap.")

        # Class counts
        h_live = sum(subject_stats[s]["live"] for s in holdout_subjects)
        h_spoof = sum(subject_stats[s]["spoof"] for s in holdout_subjects)
        train_live = global_live - h_live
        train_spoof = global_spoof - h_spoof
        fold_report = {
            "fold": int(fold),
            "holdout_samples": int(len(holdout_idx)),
            "holdout_subjects": int(len(holdout_subjects)),
            "holdout_live": int(h_live),
            "holdout_spoof": int(h_spoof),
            "train_samples": int(len(train_idx)),
            "train_subjects": int(len(train_subjects_fold)),
            "train_live": int(train_live),
            "train_spoof": int(train_spoof),
            "train_holdout_sample_overlap": 0,
            "train_holdout_subject_overlap": 0,
        }
        report_folds.append(fold_report)
        print()
        print(f"Fold {fold}")
        print(
            f"  Holdout: {len(holdout_idx)} samples, {len(holdout_subjects)} subjects"
        )
        print(f"    Live={h_live} Spoof={h_spoof}")
        print(f"  Train: {len(train_idx)} samples, {len(train_subjects_fold)} subjects")
        print(f"    Live={train_live} Spoof={train_spoof}")
        print("  Sample overlap = 0")
        print("  Subject overlap = 0")

    # Save same schema style as 2pilot
    output_npz = output_dir / "oof_subject_folds_3formal.npz"
    np.savez(
        output_npz,
        fold0_train_idx=(fold_train_idx[0].astype(np.int64)),
        fold0_holdout_idx=(fold_holdout_idx[0].astype(np.int64)),
        fold1_train_idx=(fold_train_idx[1].astype(np.int64)),
        fold1_holdout_idx=(fold_holdout_idx[1].astype(np.int64)),
        fold2_train_idx=(fold_train_idx[2].astype(np.int64)),
        fold2_holdout_idx=(fold_holdout_idx[2].astype(np.int64)),
        valid_original_train_idx=(valid_train_idx.astype(np.int64)),
        valid_original_dev_idx=(valid_dev_idx.astype(np.int64)),
    )

    # Save subject assignment separately
    assignment_json = {str(subject): int(fold) for subject, fold in assignment.items()}
    save_json(output_dir / "subject_to_formal_fold.json", assignment_json)
    report = {
        "protocol": ("formal K=3 subject-wise OOF"),
        "seed": int(args.seed),
        "subject_id_strategy": (strategy_name),
        "pilot_validation": (strategy_report),
        "valid_train_samples": int(len(valid_train_idx)),
        "valid_dev_samples": int(len(valid_dev_idx)),
        "excluded_invalid_dev_indices": (invalid_dev.tolist()),
        "train_subjects": int(len(train_subjects)),
        "dev_subjects": int(len(dev_subjects)),
        "train_dev_subject_overlap": int(len(train_dev_subject_overlap)),
        "global_live": int(global_live),
        "global_spoof": int(global_spoof),
        "ideal_per_fold": {
            "samples": float(target[0]),
            "live": float(target[1]),
            "spoof": float(target[2]),
        },
        "folds": (report_folds),
        "strict_checks": {
            "pairwise_holdout_overlap": 0,
            "every_train_sample_holdout_once": True,
            "all_train_holdout_subject_overlap": 0,
            "train_dev_subject_overlap": 0,
        },
    }
    save_json(output_dir / "oof_subject_folds_3formal_report.json", report)

    # Final
    print()
    print("=" * 110)
    print("FORMAL K=3 SUBJECT-WISE OOF FOLDS COMPLETE")
    print("=" * 110)
    print("Every valid Train sample appears exactly once as holdout: YES")
    print("Pairwise holdout overlap: 0")
    print("Every Fold Train/Holdout subject overlap: 0")
    print("Formal Train/DEV subject overlap: 0")
    print()
    print("Saved:")
    print(output_npz)
    print(output_dir / "subject_to_formal_fold.json")
    print(output_dir / "oof_subject_folds_3formal_report.json")


if __name__ == "__main__":
    main()
