from __future__ import annotations

import torch

from models.auth_face_only import AuthFaceOnly
from utils.device import get_device


BACKBONES = ["mobilenetv3_large", "mobilevitv2_075", "efficientformerv2_s0"]


def main():
    device = get_device()
    print(f"Device: {device}")

    for backbone in BACKBONES:
        print("\n" + "=" * 80)
        print(f"Testing: {backbone}")
        print("=" * 80)

        model = AuthFaceOnly(backbone=backbone, pretrained=True).to(device)
        model.eval()

        x = torch.randn(2, 3, 224, 224, device=device)
        with torch.no_grad():
            out = model(x)

        print(f"Logit shape: {tuple(out['logit'].shape)}")
        print(f"Final feature shape: {tuple(out['f4'].shape)}")

        for name, feat in out["stage_features"].items():
            print(f"{name}: {tuple(feat.shape)}")

        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total / 1e6:.3f} M")
        print(f"Trainable parameters: {trainable / 1e6:.3f} M")
        print(f"Input mean: {model.input_mean}")
        print(f"Input std:  {model.input_std}")
        print(f"[SUCCESS] {backbone}")


if __name__ == "__main__":
    main()
