from __future__ import annotations

import torch
import torch.nn as nn

from models.backbones.context_tiny import TinyContextEncoder
from models.backbones.timm_backbone import TimmBackbone
from models.heads.auth_head import AuthHead


class FaceContextAuthModel(nn.Module):
    """
    E3 Face + Global Context authentication model.

    Architecture
    ------------

    Face branch:
        Face ROI
            ↓
        EfficientFormerV2-S0
            ↓
        Stage 4 feature map
            ↓
        GAP
            ↓
        f4

    Context branch:
        Full RGB image
            ↓
        TinyContextEncoder
            ↓
        GAP
            ↓
        c

    Fusion:
        z = Concat(f4, c)

    Authentication:
        z
            ↓
        Auth Head
            ↓
        Live / Spoof logit

    Important:
        - Direct concat only.
        - No projection.
        - No gate.
        - No manually assigned Face/Context weight.
        - Context encoder is trained jointly with the
          Face branch and Auth Head.
        - E2 weights are NOT loaded.
    """

    def __init__(
        self,
        backbone_name: str,
        pretrained: bool = True,
        context_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()

        # Face branch
        self.backbone = TimmBackbone(name=backbone_name, pretrained=pretrained)

        self.face_pool = nn.AdaptiveAvgPool2d(output_size=1)

        # Context branch
        #
        # Fresh initialization in E3.
        # Do NOT load E2 context weights.
        self.context_encoder = TinyContextEncoder(context_dim=context_dim)

        self.context_dim = int(context_dim)

        # Direct feature concatenation
        #
        # EfficientFormerV2-S0:
        #     f4 dim = backbone.out_channels
        #
        # Context:
        #     c dim = context_dim
        self.face_dim = int(self.backbone.out_channels)

        self.fused_dim = self.face_dim + self.context_dim

        # Authentication head
        self.auth_head = AuthHead(
            in_dim=self.fused_dim, hidden_dim=hidden_dim, dropout=dropout
        )

    def get_face_input_normalization(self):
        """
        Face branch uses the normalization required by
        the pretrained timm backbone.
        """

        return self.backbone.get_input_normalization()

    def get_context_input_normalization(self):
        """
        Context branch keeps exactly the same normalization
        definition used in E2.

        This does NOT load E2 model weights.
        """

        mean = (0.485, 0.456, 0.406)

        std = (0.229, 0.224, 0.225)

        return (mean, std)

    def forward(
        self, face: torch.Tensor, context: torch.Tensor
    ) -> dict[str, torch.Tensor]:

        # Face branch
        stage_features = self.backbone(face)

        f4_map = stage_features["stage4"]

        f4 = self.face_pool(f4_map)

        f4 = torch.flatten(f4, start_dim=1)

        # Context branch
        context_feature = self.context_encoder(context)

        # Original direct-concat fusion
        fused_feature = torch.cat([f4, context_feature], dim=1)

        # Authentication
        logit = self.auth_head(fused_feature)

        logit = logit.squeeze(dim=-1)

        return {
            "logit": logit,
            # Keep individual representations so later E4/E5
            # and feature analysis are easy.
            "face_feature": f4,
            "context_feature": context_feature,
            "fused_feature": fused_feature,
            # Preserve backbone intermediate features.
            "stage_features": stage_features,
        }
