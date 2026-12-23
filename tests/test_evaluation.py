"""Offline checks for the original controller and its CPU replay implementation."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from models.auth_multistage_context import MultiStageContextAuthModel
from models.auth_risk_gate import AuthRiskGate
from models.face_risk_gate import FaceRiskGate
from scripts import benchmark_dynamic_full_cpu as full
from scripts import benchmark_true_dynamic_latency_cpu as core
from scripts import eval_dynamic_official_test as evaluation
from scripts.demo import synthetic_prior
from scripts.eval_multistage_context_official_test import (
    validate_official_test_bbox_report,
)


class EvaluationTests(unittest.TestCase):
    def test_gate_policy(self):
        # Columns cover a spoof exit, live exit, two S3 exits, and two S4 fallbacks.
        # Equality to a threshold forces continuation, never an early exit.
        stages = evaluation.choose_exit_stage(
            pred2=np.array([1, 0, 1, 0, 0, 1]),
            pred3=np.array([0, 1, 1, 0, 0, 1]),
            r2_auth=np.array([0.1, 0.1, 0.5, 0.1, 0.1, 0.8]),
            r2_face=np.array([0.9, 0.1, 0.1, 0.5, 0.6, 0.1]),
            r3_auth=np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.5]),
            r3_face=np.array([0.1, 0.9, 0.9, 0.1, 0.5, 0.1]),
            tau2_auth=0.5,
            tau2_face=0.5,
            tau3_auth=0.5,
            tau3_face=0.5,
        )
        np.testing.assert_array_equal(stages, [2, 2, 3, 3, 4, 4])

    def test_class_conditional_errors(self):
        metrics = evaluation.hard_auth_metrics([0, 0, 1, 1, 1, 1], [0, 1, 0, 1, 1, 1])
        self.assertEqual(metrics["apcer"], 0.25)
        self.assertEqual(metrics["bpcer"], 0.5)
        self.assertEqual(metrics["acer"], 0.375)

    def test_bbox_report_rejects_filtered_test_set(self):
        with tempfile.TemporaryDirectory() as folder:
            report_path = Path(folder) / "report.json"
            report = dict(split="test", total_records=4, invalid_records=0, records=[])
            report_path.write_text(json.dumps(report))
            self.assertEqual(validate_official_test_bbox_report(report_path, 4), [])
            report["invalid_records"] = 1
            report_path.write_text(json.dumps(report))
            with self.assertRaises(RuntimeError):
                validate_official_test_bbox_report(report_path, 4)


class CpuReplayTests(unittest.TestCase):
    def test_eval_and_replay_agree_on_gate_features(self):
        prior = synthetic_prior()
        prior_np = {k: v.numpy() for k, v in prior.items() if k != "group_masks"}
        prior_np["masks"] = {k: v.numpy() for k, v in prior["group_masks"].items()}
        emb2, emb3 = torch.randn(2, 3, 128)
        logits2, logits3 = torch.randn(2, 3, 40)
        x2, x3, *_ = evaluation.build_face_features(
            embedding2=emb2.numpy(),
            embedding3=emb3.numpy(),
            logits2=logits2.numpy(),
            logits3=logits3.numpy(),
            prior=prior_np,
        )
        actual2, _ = full.build_x2_face(embedding2=emb2, logits2=logits2, prior=prior)
        actual3 = full.build_x3_face(
            embedding3=emb3, logits2=logits2, logits3=logits3, prior=prior
        )
        np.testing.assert_allclose(actual2.numpy(), x2, atol=1e-6)
        np.testing.assert_allclose(actual3.numpy(), x3, atol=1e-6)

    @torch.inference_mode()
    def test_staged_replay(self):
        # Routes S2/S3/S4 exercise both reuse and lazy computation of S2 attributes.
        replay = np.array([[[2, 0, 0], [3, 0, 1], [4, 1, 1]]])
        (plan,) = full.prepare_full_plans(replay=replay, device="cpu")
        self.assertEqual((plan["n_g3_reuse"], plan["n_g3_need"]), (1, 1))
        model = MultiStageContextAuthModel(
            "efficientformerv2_s0", pretrained=False
        ).eval()
        inputs = dict(
            face=torch.randn(3, 3, 224, 224),
            context_low=torch.randn(3, 3, 112, 112),
            context_high=torch.randn(3, 3, 224, 224),
        )
        reference = model(**inputs)
        backbone = model.backbone.model
        static = core.optimized_always_s4(
            model=model,
            backbone_inner=backbone,
            face=inputs["face"],
            context_high=inputs["context_high"],
        )
        torch.testing.assert_close(static, reference["stage4_logit"])
        args = dict(model=model, backbone_inner=backbone, plan=plan, **inputs)
        # The latency kernel returns a checksum of all computed logits.
        expected = sum(reference[f"stage{i}_logit"][i - 2 :].sum() for i in (2, 3, 4))
        torch.testing.assert_close(core.true_dynamic_core_forward(**args), expected)
        gates = {}
        for key, width in [
            ("g2_auth", 6),
            ("g3_auth", 12),
            ("g2_face", 154),
            ("g3_face", 166),
        ]:
            network = AuthRiskGate if key.endswith("auth") else FaceRiskGate
            gates[key] = network(
                input_dim=width, hidden_dim1=32, hidden_dim2=16, dropout=0.1
            ).eval()
            gates[key + "_mean"] = torch.zeros(width)
            gates[key + "_std"] = torch.ones(width)
        result = full.true_dynamic_full_forward(
            **args,
            **gates,
            threshold2=0.5,
            threshold3=0.5,
            tau2_auth=0.5,
            tau2_face=0.5,
            tau3_auth=0.5,
            tau3_face=0.5,
            prior=synthetic_prior(),
            attribute2=full.AttributeHeadCompat(48, 128, 40, 0).eval(),
            attribute3=full.AttributeHeadCompat(96, 128, 40, 0).eval(),
        )
        self.assertTrue(torch.isfinite(result).item())


if __name__ == "__main__":
    unittest.main()
