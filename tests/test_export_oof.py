"""Check the fold boundary and the contracts of both downstream builders."""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image

from datasets.celeba_spoof_attributes import FACE_ATTRIBUTE_NAMES
from engine.multistage_protocol import oof_provenance
from models.auth_multistage_context import MultiStageContextAuthModel
from models.face_attribute_heads import MultiStageFaceAttributeHeads
from scripts import build_oof_auth_features, build_oof_face_features, export_oof


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.folds = dict(
            fold0_train_idx=np.array([0, 1]),
            fold0_holdout_idx=np.array([3, 2]),
            valid_original_train_idx=np.arange(4),
            valid_original_dev_idx=np.array([4, 5]),
        )
        self.provenance = oof_provenance(0, [0, 1], [4, 5])

    def test_reject_leaked_subject_and_unbound_model(self):
        with self.assertRaisesRegex(ValueError, "Subject leakage"):
            export_oof.check_fold(self.folds, 0, [0, 0, 0, 1, 2, 2], [self.provenance])
        with self.assertRaisesRegex(ValueError, "Checkpoint"):
            export_oof.check_fold(
                self.folds, 0, [0, 0, 1, 1, 2, 2], [self.provenance, {}]
            )

    def test_run_feature_builders(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            # Only held-out images exist. Train and DEV are deliberately absent.
            rows = []
            for i in range(6):
                path = f"sample{i}.png"
                if i in (2, 3):
                    Image.new("RGB", (64, 64), (i * 30, 30, 40)).save(root / path)
                rows.append(
                    dict(
                        path=path,
                        subject_id=str(i // 2),
                        labels=[0, 1] * 20 + [i % 2, 0, 0, i % 2],
                    )
                )
            (root / "train_label.json").write_text(json.dumps(rows))
            np.save(root / "box.npy", np.tile([10, 10, 180, 180], (6, 1)))
            np.savez(root / "folds.npz", **self.folds)
            model = MultiStageContextAuthModel("efficientformerv2_s0", pretrained=False)
            heads = MultiStageFaceAttributeHeads(48, 96, 176)
            fas = dict(
                self.provenance,
                model=model.state_dict(),
                backbone="efficientformerv2_s0",
                context_dim=128,
                hidden_dim=256,
                dropout=0.2,
                face_input_size=224,
                context_low_input_size=112,
                context_high_input_size=224,
                crop_margin=1.2,
                dev_results={f"stage{s}": {"threshold": 0.5} for s in (2, 3, 4)},
            )
            attr = dict(
                self.provenance,
                attribute_heads=heads.state_dict(),
                attribute_names=list(FACE_ATTRIBUTE_NAMES),
                projection_dim=128,
            )
            torch.save(fas, root / "fas.pt")
            torch.save(attr, root / "attr.pt")
            bundle = root / "out"
            export_oof.main(
                list(
                    map(
                        str,
                        [
                            "--root",
                            root,
                            "--fold-id",
                            0,
                            "--oof-folds-path",
                            root / "folds.npz",
                            "--bbox-cache-path",
                            root / "box.npy",
                            "--base-checkpoint",
                            root / "fas.pt",
                            "--attribute-checkpoint",
                            root / "attr.pt",
                            "--output-dir",
                            bundle,
                            "--device",
                            "cpu",
                            "--batch-size",
                            1,
                        ],
                    )
                )
            )
            prior = pd.DataFrame(
                dict(
                    attribute=FACE_ATTRIBUTE_NAMES,
                    default_group=build_oof_face_features.GROUP_ORDER * 10,
                    consensus_ratio=0.7,
                    s2_headroom=0.1,
                    s4_gain_over_s3=0.1,
                    prior_strength=["strong", "weak"] * 20,
                )
            )
            prior.to_csv(root / "prior.csv", index=False)
            for script, extra in (
                (
                    build_oof_face_features,
                    [
                        "--attribute-oof-dir",
                        bundle / "attributes",
                        "--prior-csv",
                        root / "prior.csv",
                        "--output-dir",
                        root / "face",
                    ],
                ),
                (
                    build_oof_auth_features,
                    [
                        "--base-checkpoint",
                        root / "fas.pt",
                        "--face-gate-dir",
                        root / "face",
                        "--output-dir",
                        root / "auth",
                    ],
                ),
            ):
                with patch.object(
                    sys,
                    "argv",
                    list(
                        map(str, ["build", "--auth-oof-dir", bundle / "auth", *extra])
                    ),
                ):
                    script.main()
            for stream, widths in (("auth", (182, 242)), ("face", (154, 166))):
                folder = root / stream
                np.testing.assert_array_equal(
                    np.load(folder / "original_index.npy"), [3, 2]
                )
                for stage, width in enumerate(widths, start=2):
                    self.assertEqual(
                        np.load(folder / f"x{stage}_{stream}.npy").shape, (2, width)
                    )
