"""Small offline regressions for split integrity and the three-stage objective."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from engine.evaluator_multistage_context import (
    collect_predictions_multistage_context,
    make_stage_prediction_frame,
)
from engine.multistage_protocol import (
    find_best_acer_threshold,
    filter_invalid_indices,
    validate_bbox_cache,
)
from engine.trainer_multistage_context import train_one_epoch_multistage_context
from scripts.train_prepare_splits import subject_folds
from scripts.train_face_attribute_heads import (
    validate_baseline_b_checkpoint,
    attribute_training_split,
)
from engine.multistage_protocol import oof_provenance


class ThreeHeads(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor([0.5, 1.0, 2.0]))

    def forward(self, face, context_low, context_high):
        return {
            "stage2_logit": self.scale[0] * face,
            "stage3_logit": self.scale[1] * context_low,
            "stage4_logit": self.scale[2] * context_high,
        }


class TrainingTests(unittest.TestCase):
    def test_subject_separation_and_coverage(self):
        rows = [{"subject_id": str(i), "label": y} for i in range(10) for y in (0, 1)]
        train, _ = filter_invalid_indices(np.arange(18), [1])
        dev = np.array([18, 19])
        folds = subject_folds(rows, train, dev, seed=42)
        seen = []
        for i in range(3):
            held = folds[f"fold{i}_holdout_idx"]
            fit = folds[f"fold{i}_train_idx"]
            self.assertTrue(set(held // 2).isdisjoint(set(fit // 2)))
            self.assertTrue(set(held // 2).isdisjoint(set(dev // 2)))
            np.testing.assert_array_equal(np.sort(np.r_[held, fit]), train)
            seen.extend(held)
        np.testing.assert_array_equal(np.sort(seen), train)
        with self.assertRaises(ValueError):
            subject_folds(rows, train, np.array([1, 18]), seed=42)

    def test_original_thresholds_are_optional_but_always_validated(self):
        checkpoint = {
            "model": {},
            "backbone": "efficientformerv2_s0",
            "context_dim": 128,
            "hidden_dim": 256,
            "dropout": 0.2,
            "face_input_size": 224,
            "context_low_input_size": 112,
            "context_high_input_size": 224,
            "crop_margin": 1.2,
            "dev_results": {
                "stage2": {"threshold": 0.672},
                "stage3": {"threshold": 0.001},
                "stage4": {"threshold": 0.891},
            },
        }
        validate_baseline_b_checkpoint(checkpoint, require_original_b=True)
        checkpoint["dev_results"]["stage2"]["threshold"] = 0.5
        validate_baseline_b_checkpoint(checkpoint)
        with self.assertRaises(RuntimeError):
            validate_baseline_b_checkpoint(checkpoint, require_original_b=True)
        checkpoint["dev_results"]["stage2"]["threshold"] = float("nan")
        with self.assertRaises(ValueError):
            validate_baseline_b_checkpoint(checkpoint)

    def test_temporary_model_must_match_training_and_dev_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            boxes = base / "boxes.npy"
            split = base / "oof.npz"
            np.save(boxes, np.ones((8, 4)))
            np.savez(
                split,
                fold1_train_idx=[0, 1, 2, 3],
                fold1_holdout_idx=[4, 5],
                valid_original_train_idx=np.arange(6),
                valid_original_dev_idx=[6, 7],
            )
            proof = oof_provenance(1, [3, 2, 0, 1], [7, 6])
            train, dev, _ = attribute_training_split(split, boxes, proof, 1)
            np.testing.assert_array_equal(train, [0, 1, 2, 3])
            np.testing.assert_array_equal(dev, [6, 7])
            for key in proof:
                with self.assertRaisesRegex(ValueError, key):
                    attribute_training_split(split, boxes, {**proof, key: None}, 1)
            with self.assertRaisesRegex(ValueError, "fold-id"):
                attribute_training_split(split, boxes, proof)

    def test_corrupt_box_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "boxes.npy"
            np.save(path, [[0, 1, 2, 3], [np.nan] * 4])
            validate_bbox_cache(path, [1], 2)
            with self.assertRaises(RuntimeError):
                validate_bbox_cache(path, [0], 2)

    def test_weighted_loss_backward_and_dev_scores(self):
        model = ThreeHeads()
        before = model.scale.detach().clone()
        x = torch.tensor([-1.0, 1.0])
        batch = dict(
            face_image=x,
            context_low_image=x,
            context_high_image=x,
            label=torch.tensor([0, 1]),
        )
        device = torch.device("cpu")
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        weights = (0.25, 0.25, 0.5)
        stats = train_one_epoch_multistage_context(
            model, [batch], torch.nn.BCEWithLogitsLoss(), optimizer, device, 1
        )
        expected = sum(
            w * torch.nn.functional.softplus(-s).item() for w, s in zip(weights, before)
        )
        self.assertAlmostEqual(stats["total_loss"], expected, places=6)
        self.assertTrue(torch.all(model.scale > before))
        predictions = collect_predictions_multistage_context(model, [batch], device)
        for stage in ("stage2", "stage3", "stage4"):
            frame = make_stage_prediction_frame(predictions, stage)
            threshold, metrics = find_best_acer_threshold(
                frame.label, frame.score, num_steps=3
            )
            self.assertEqual(threshold, 0.5)
            self.assertEqual(metrics["acer"], 0.0)
        with self.assertRaises(RuntimeError):
            find_best_acer_threshold([0, 1], [0.1, np.nan])


if __name__ == "__main__":
    unittest.main()
