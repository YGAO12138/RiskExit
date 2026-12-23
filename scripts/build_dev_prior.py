"""Build an alternative attribute prior from full-run DEV AUCs only.

This public-release heuristic is not the historical prior generator. At the
central operating point, assign a hard attribute if its best AUC is below
0.75. Otherwise take the earliest stage within 0.01 AUC of its best stage.
Consensus measures sensitivity to the nine predetermined operating points
below, not agreement between independent training runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from datasets.celeba_spoof_attributes import FACE_ATTRIBUTE_NAMES
from scripts.build_oof_face_features import GROUP_ORDER

STAGES = ("stage2", "stage3", "stage4")
CUTOFFS = (0.70, 0.75, 0.80)
TOLERANCES = (0.005, 0.01, 0.02)


def read_dev_aucs(directory: Path) -> np.ndarray:
    """Read only the training script's selected DEV metrics and check provenance."""
    config = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
    summary = json.loads((directory / "best_summary.json").read_text(encoding="utf-8"))
    if (
        config.get("experiment") != "frozen_B_face_attribute_heads"
        or "oof_fold" in config
        or config.get("limited_batch_mode") is not False
        or summary.get("limited_batch_mode") is not False
    ):
        raise ValueError(
            "Use a full attribute run on Final B, without OOF or batch limits."
        )
    names = list(FACE_ATTRIBUTE_NAMES)
    if config.get("attribute_names") != names:
        raise ValueError("Training attribute order differs from the current dataset.")
    all_scores = []
    support = None
    for stage in STAGES:
        path = directory / "metrics" / f"best_{stage}_per_attribute.csv"
        frame = pd.read_csv(path)
        required = {"index", "attribute", "positive", "negative", "auc"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{stage}: missing columns {sorted(missing)}")
        if len(frame) != len(names) or set(frame.attribute) != set(names):
            raise ValueError(
                f"{stage}: expected each of the 40 attributes exactly once."
            )
        frame = frame.set_index("attribute").loc[names]
        if not np.array_equal(frame["index"], np.arange(len(names))):
            raise ValueError(f"{stage}: mismatched attribute indices.")
        counts = frame[["positive", "negative"]].to_numpy(dtype=float)
        if (
            not np.isfinite(counts).all()
            or (counts <= 0).any()
            or (counts != np.floor(counts)).any()
            or (counts.sum(axis=1) != config["dev_live_samples"]).any()
            or (support is not None and not np.array_equal(counts, support))
        ):
            raise ValueError(
                f"{stage}: inconsistent DEV counts or single-class attributes."
            )
        support = counts
        auc = frame["auc"].to_numpy(dtype=float)
        if not np.isfinite(auc).all() or ((auc < 0) | (auc > 1)).any():
            raise ValueError(f"{stage}: expected finite DEV AUCs in [0, 1].")
        reported = summary["dev_metrics"][stage]["macro_auc"]
        if not np.isclose(auc.mean(), reported, atol=1e-7, rtol=0):
            raise ValueError(
                f"{stage}: CSV does not match the selected epoch's DEV AUC."
            )
        all_scores.append(auc)
    return np.column_stack(all_scores)


def build_prior(directory: Path) -> pd.DataFrame:
    auc = read_dev_aucs(directory)
    best = auc.max(axis=1)

    def classify(cutoff, tolerance):
        ready = (best[:, None] - auc) <= tolerance + 1e-12
        return np.where(best < cutoff, 3, ready.argmax(axis=1))

    groups = classify(CUTOFFS[1], TOLERANCES[1])
    consensus = np.mean(
        [classify(c, t) == groups for c in CUTOFFS for t in TOLERANCES], axis=0
    )
    stable = consensus == 1
    headroom = best - auc[:, 0]
    gain = auc[:, 2] - auc[:, 1]
    if set(groups) != set(range(len(GROUP_ORDER))):
        absent = [name for i, name in enumerate(GROUP_ORDER) if i not in groups]
        raise ValueError(
            f"Empty prior groups {absent}; the fixed gate schema requires all four."
        )
    if not stable.any() or stable.all():
        raise ValueError(
            "The fixed gate schema requires both strong and boundary masks."
        )
    for name, weight in (("deep", headroom), ("stage4", np.maximum(gain, 0))):
        if np.sum((weight * consensus).astype(np.float32)) <= 0:
            raise ValueError(f"Zero total {name} weight in the DEV prior.")
    return pd.DataFrame(
        {
            "attribute": FACE_ATTRIBUTE_NAMES,
            "default_group": np.array(GROUP_ORDER)[groups],
            "consensus_ratio": consensus,
            "s2_headroom": headroom,
            "s4_gain_over_s3": gain,
            "prior_strength": np.where(stable, "strong", "boundary"),
            "method": "dev_auc_grid_v1",
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--attribute-dir",
        type=Path,
        default=Path("outputs/face_attribute_heads_B_seed42"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/gate_attribute_prior.csv")
    )
    args = parser.parse_args()
    prior = build_prior(args.attribute_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prior.to_csv(args.output, index=False)
    print(f"Wrote DEV AUC prior to {args.output}")
    print(prior["default_group"].value_counts().to_string())


if __name__ == "__main__":
    main()
