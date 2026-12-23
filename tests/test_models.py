"""Offline regression tests for the RiskExit model interfaces."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image
from torch import nn

from datasets.celeba_spoof_attributes import (
    FACE_ATTRIBUTE_NAMES,
    NUM_FACE_ATTRIBUTES,
    CelebASpoofMultiScaleContextAttributeDataset,
)
from models.auth_face_only import AuthFaceOnly
from models.auth_multistage_context import MultiStageContextAuthModel
from models.auth_risk_gate import AuthRiskGate
from models.face_attribute_heads import MultiStageFaceAttributeHeads
from models.face_risk_gate import FaceRiskGate


class ModelTests(unittest.TestCase):
    @torch.inference_mode()
    def test_multistage_context(self):
        model = MultiStageContextAuthModel(
            backbone_name="efficientformerv2_s0", pretrained=False
        ).eval()
        self.assertEqual(model.backbone.stage_channels, [32, 48, 96, 176])
        face = torch.randn(1, 3, 224, 224)
        low = torch.randn(1, 3, 112, 112)
        high = torch.randn(1, 3, 224, 224)
        output = model(face, low, high)

        for stage, width, context in ((2, 48, low), (3, 96, low), (4, 176, high)):
            with self.subTest(stage=stage):
                logit = output[f"stage{stage}_logit"]
                self.assertEqual(logit.shape, (1,))
                self.assertTrue(torch.isfinite(logit).all())
                feature = output[f"stage{stage}_face_feature"]
                self.assertEqual(feature.shape, (1, width))
                fused = output[f"stage{stage}_fused_feature"]
                self.assertEqual(fused.shape, (1, width + 128))
                torch.testing.assert_close(fused[:, :width], feature)
                torch.testing.assert_close(
                    fused[:, width:], model.context_encoder(context)
                )

        torch.testing.assert_close(output["logit"], output["stage4_logit"])

    @torch.inference_mode()
    def test_face_only_keeps_batch_dimension(self):
        model = AuthFaceOnly(pretrained=False).eval()
        self.assertEqual(len(model.input_mean), 3)
        self.assertEqual(len(model.input_std), 3)
        output = model(torch.randn(1, 3, 224, 224))
        self.assertEqual(output["logit"].shape, (1,))
        self.assertEqual(output["f4"].shape, (1, 176))

    def test_gate_counts_and_gradients(self):
        for gate_type, width, count in (
            (AuthRiskGate, 6, 865),
            (AuthRiskGate, 12, 1057),
            (FaceRiskGate, 154, 12225),
            (FaceRiskGate, 166, 12993),
        ):
            with self.subTest(gate=gate_type.__name__, width=width):
                gate = gate_type(input_dim=width)
                self.assertEqual(sum(p.numel() for p in gate.parameters()), count)
                logits = gate(torch.randn(3, width))
                self.assertEqual(logits.shape, (3,))
                target = torch.tensor([0.0, 1.0, 0.0])
                if gate_type is AuthRiskGate:
                    loss = nn.BCEWithLogitsLoss()(logits, target)
                else:
                    loss = nn.SmoothL1Loss()(logits.sigmoid(), target)
                loss.backward()
                for parameter in gate.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                gate.eval()
                self.assertEqual(gate(torch.randn(1, width)).shape, (1,))

    def test_attribute_heads(self):
        heads = MultiStageFaceAttributeHeads(48, 96, 176).eval()
        features = [torch.randn(2, width) for width in (48, 96, 176)]
        outputs = heads(*features)
        for stage, feature in enumerate(features, start=2):
            with self.subTest(stage=stage):
                embedding = outputs[f"stage{stage}_attribute_embedding"]
                logits = outputs[f"stage{stage}_attribute_logits"]
                self.assertEqual(embedding.shape, (2, 128))
                self.assertEqual(logits.shape, (2, 40))
                self.assertIn(
                    f"stage{stage}_head.projection.0.weight", heads.state_dict()
                )
                self.assertIn(
                    f"stage{stage}_head.classifier.weight", heads.state_dict()
                )
                direct = getattr(heads, f"stage{stage}_head")(feature)
                torch.testing.assert_close((embedding, logits), direct)

    def test_attribute_mask_and_subset_order(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new("RGB", (32, 32)).save(root / "sample.png")
            common = {
                "path": "sample.png",
                "bbox": [2, 2, 26, 26],
                "subject_id": "sample",
            }
            records = [
                {**common, "labels": [1, 0] * 20 + [0, 0, 0, 0]},
                {**common, "labels": [1] * 40 + [1, 0, 0, 1]},
            ]
            path = root / "test_label.json"
            path.write_text(json.dumps(records))
            kwargs = {
                "root": str(root),
                "split": "test",
                "train": False,
                "face_input_size": 32,
                "context_low_input_size": 16,
                "context_high_input_size": 32,
                "bbox_reference_size": 32,
                "face_mean": (0.5,) * 3,
                "face_std": (0.5,) * 3,
                "context_mean": (0.5,) * 3,
                "context_std": (0.5,) * 3,
            }
            data = CelebASpoofMultiScaleContextAttributeDataset(
                indices=[1, 0, 0], **kwargs
            )
            self.assertEqual(data.face_attribute_mask.tolist(), [0, 1, 1])
            self.assertEqual(data[0]["face_attributes"].sum().item(), 0)
            self.assertEqual(data[1]["face_attributes"].tolist(), [1, 0] * 20)
            self.assertEqual(data[2]["face_attribute_mask"].item(), 1.0)
            self.assertEqual(data[2]["original_index"], 0)
            path.write_text(json.dumps([{**common, "labels": [0]}]))
            with self.assertRaisesRegex(ValueError, "Missing 40"):
                CelebASpoofMultiScaleContextAttributeDataset(**kwargs)

    def test_attribute_schema(self):
        self.assertEqual(NUM_FACE_ATTRIBUTES, 40)
        self.assertEqual(len(set(FACE_ATTRIBUTE_NAMES)), 40)
        self.assertEqual(FACE_ATTRIBUTE_NAMES[15], "Eyeglasses")
        self.assertEqual(FACE_ATTRIBUTE_NAMES[35], "Wearing_Hat")
        self.assertEqual(FACE_ATTRIBUTE_NAMES[39], "Young")


if __name__ == "__main__":
    unittest.main()
