"""Assemble subject-disjoint gate data from three held-out exports.

Release helper. Use the freshly generated fold manifest for counts rather than
assuming another run's annotations, box validity or identity ordering.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from datasets.celeba_spoof import CelebASpoofDataset


def check_folds(folds, records, exports):
    ids = np.asarray(folds["valid_original_train_idx"])
    dev = np.asarray(folds["valid_original_dev_idx"])
    if ids.size != np.unique(ids).size or ids.min() < 0 or ids.max() >= len(records):
        raise ValueError("Invalid training indices.")
    ordered = np.sort(ids)
    subject = np.array([str(r["subject_id"]) for r in records])
    label = np.array([int(r["label"]) for r in records])
    if np.intersect1d(subject[dev], subject[ids]).size:
        raise ValueError("DEV identity leaked into the training pool.")
    parts = []
    for k, location in enumerate(exports):
        held = folds[f"fold{k}_holdout_idx"]
        fit = folds[f"fold{k}_train_idx"]
        if not np.array_equal(np.sort(np.concatenate([fit, held])), ordered):
            raise ValueError(f"Fold {k} does not partition the training pool.")
        if np.intersect1d(subject[held], subject[fit]).size:
            raise ValueError(f"Fold {k} contains an identity on both sides.")
        observed = np.load(location / "auth/original_index.npy")
        if not np.array_equal(np.sort(observed), np.sort(held)):
            raise ValueError(f"Wrong rows exported for fold {k}.")
        if not np.array_equal(label[observed], np.load(location / "auth/label.npy")):
            raise ValueError(f"Wrong labels exported for fold {k}.")
        parts.append(held)
    if not np.array_equal(np.sort(np.concatenate(parts)), ordered):
        raise ValueError("Every training row must appear in exactly one holdout.")
    return pd.DataFrame(
        {
            "original_index": ordered,
            "label": label[ordered],
            "subject_id": subject[ordered],
        }
    ), list(map(len, parts))


def run(script, *args):
    subprocess.run(
        [sys.executable, "-m", "scripts." + script, *map(str, args)], check=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    base = args.outputs
    project = base / "oof_gate_B_seed42"
    exports = [project / f"exports/fold{i}" for i in range(3)]
    data = CelebASpoofDataset(args.root, "train")
    with np.load(base / "splits/oof.npz") as folds:
        meta, sizes = check_folds(folds, data.records, exports)
    mapping = base / "splits/train_subjects.csv"
    meta.to_csv(mapping, index=False)
    auth, face = [], []
    for i, src in enumerate(exports):
        run_dir = project / f"gate_features/fold{i}"
        face.append(run_dir / "face")
        auth.append(run_dir / "auth")
        run(
            "build_oof_face_features",
            "--attribute-oof-dir",
            src / "attributes",
            "--auth-oof-dir",
            src / "auth",
            "--prior-csv",
            base / "gate_attribute_prior.csv",
            "--output-dir",
            face[i],
        )
        run(
            "build_oof_auth_features",
            "--auth-oof-dir",
            src / "auth",
            "--face-gate-dir",
            face[i],
            "--base-checkpoint",
            project / f"temporary_b/fold{i}/checkpoints/best_auc.pt",
            "--output-dir",
            auth[i],
        )
    schemas = [
        json.loads((a / "feature_schema.json").read_text())["stage3"] for a in auth
    ]
    if any(s != schemas[0] for s in schemas):
        raise ValueError("Stage 3 features differ between folds.")
    merged = base / "merged"
    run(
        "merge_oof_gate_dataset",
        "--fold-auth-dirs",
        *auth,
        "--fold-face-dirs",
        *face,
        "--expected-fold-sizes",
        *sizes,
        "--expected-total",
        len(meta),
        "--expected-live",
        int((meta.label == 0).sum()),
        "--expected-spoof",
        int((meta.label == 1).sum()),
        "--subject-map-csv",
        mapping,
        "--output-dir",
        merged,
    )
    # The original G3 candidate trainer also expects directional error flags.
    pred = np.load(merged / "x3_auth.npy", mmap_mode="r")[:, 229] >= 0.5
    label = np.load(merged / "label.npy")
    if not np.array_equal(
        pred != label, np.load(merged / "stage3_auth_risk_target.npy")
    ):
        raise ValueError("Merged predictions and Stage 3 risk targets disagree.")
    np.save(
        merged / "stage3_spoof_to_live_target.npy",
        ((label == 1) & ~pred).astype("uint8"),
    )
    np.save(
        merged / "stage3_live_to_spoof_target.npy",
        ((label == 0) & pred).astype("uint8"),
    )
    (merged / "feature_schema.json").write_text(
        json.dumps({"stage3": schemas[0]}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
