from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .backbones.timm_backbone import TimmBackbone
from .heads.auth_head import AuthHead


class AuthFaceOnly(nn.Module):
    """
    E1 baseline:
        face crop -> backbone B1-B4 -> GAP(stage4) -> AuthHead

    No context, Quality, Router, LoRA, Risk or Early Exit in phase 1.
    """

    def __init__(
        self,
        backbone: str = "efficientformerv2_s0",
        pretrained: bool = True,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.backbone = TimmBackbone(name=backbone, pretrained=pretrained)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.auth_head = AuthHead(
            in_dim=self.backbone.out_channels, hidden_dim=hidden_dim, dropout=dropout
        )

    @property
    def input_mean(self):
        return self.backbone.data_mean

    @property
    def input_std(self):
        return self.backbone.data_std

    def forward(self, face: torch.Tensor) -> dict[str, Any]:
        stage_features = self.backbone(face)
        f4_map = stage_features["stage4"]
        f4 = self.pool(f4_map).flatten(1)
        logit = self.auth_head(f4).squeeze(-1)
        return {"logit": logit, "f4": f4, "stage_features": stage_features}
