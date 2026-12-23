"""Synthetic data only. No measured prior is distributed with RiskExit."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from datasets.celeba_spoof_attributes import FACE_ATTRIBUTE_NAMES
from scripts.build_dev_prior import GROUP_ORDER, STAGES, build_prior
from scripts.eval_dynamic_official_test import load_face_prior


class PriorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.metrics = self.root / "metrics"
        self.metrics.mkdir()
        self.config = {
            "experiment": "frozen_B_face_attribute_heads",
            "limited_batch_mode": False,
            "attribute_names": FACE_ATTRIBUTE_NAMES,
            "dev_live_samples": 100,
        }
        self.write_fixture()

    def write_fixture(self, boundary=True, constant=False):
        (self.root / "run_config.json").write_text(json.dumps(self.config))
        summary = {"limited_batch_mode": False, "dev_metrics": {}}
        profiles = [
            (0.88, 0.88, 0.88),
            (0.61, 0.88, 0.88),
            (0.68, 0.70, 0.92),
            (0.55, 0.60, 0.65),
        ]
        scores = np.asarray(profiles * 10)
        if boundary:
            scores[0] = (0.76, 0.76, 0.76)
        if constant:
            scores[:] = 0.5
        for j, stage in enumerate(STAGES):
            table = pd.DataFrame(
                {
                    "index": range(len(FACE_ATTRIBUTE_NAMES)),
                    "attribute": FACE_ATTRIBUTE_NAMES,
                    "positive": 46,
                    "negative": 54,
                    "auc": scores[:, j],
                }
            )
            table.iloc[::-1].to_csv(
                self.metrics / f"best_{stage}_per_attribute.csv", index=False
            )
            summary["dev_metrics"][stage] = {"macro_auc": table.auc.mean()}
        (self.root / "best_summary.json").write_text(json.dumps(summary))

    def test_alignment_weights_and_evaluation_reader(self):
        result = build_prior(self.root)
        self.assertEqual(list(result.attribute), list(FACE_ATTRIBUTE_NAMES))
        self.assertEqual(list(result.default_group[:4]), list(GROUP_ORDER))
        self.assertAlmostEqual(result.loc[0, "consensus_ratio"], 2 / 3)
        self.assertAlmostEqual(result.loc[2, "s2_headroom"], 0.24)
        self.assertAlmostEqual(result.loc[2, "s4_gain_over_s3"], 0.22)
        path = self.root / "prior.csv"
        result.to_csv(path, index=False)
        prior = load_face_prior(path)
        self.assertEqual(prior["stable_mask"].sum(), 39)
        self.assertEqual(prior["boundary_mask"].sum(), 1)
        self.assertTrue(all(mask.sum() == 10 for mask in prior["masks"].values()))

    def test_missing_masks_and_groups_fail(self):
        self.write_fixture(boundary=False)
        with self.assertRaisesRegex(ValueError, "masks"):
            build_prior(self.root)
        self.write_fixture(constant=True)
        with self.assertRaisesRegex(ValueError, "groups"):
            build_prior(self.root)

    def test_invalid_data_fail(self):
        path = self.metrics / "best_stage4_per_attribute.csv"
        original = pd.read_csv(path)
        for col, bad in (
            ("attribute", "unknown"),
            ("positive", 0),
            ("auc", 1.3),
            ("auc", np.nan),
            ("index", 0),
        ):
            frame = original.copy()
            frame.loc[0, col] = bad
            frame.to_csv(path, index=False)
            with self.subTest(col=col, bad=bad), self.assertRaises(ValueError):
                build_prior(self.root)
        original.drop(columns=["auc"]).to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "missing columns"):
            build_prior(self.root)

    def test_limited_and_oof_runs_fail(self):
        for extra in ({"limited_batch_mode": True}, {"oof_fold": 0}):
            (self.root / "run_config.json").write_text(
                json.dumps({**self.config, **extra})
            )
            with self.assertRaisesRegex(ValueError, "full attribute run"):
                build_prior(self.root)


if __name__ == "__main__":
    unittest.main()
