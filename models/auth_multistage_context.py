from __future__ import annotations

import torch
from torch import nn

from models.backbones.context_tiny import TinyContextEncoder
from models.backbones.timm_backbone import TimmBackbone
from models.heads.auth_head import AuthHead


class MultiStageContextAuthModel(nn.Module):
    """
    Multi-stage Face + Global Context authentication model.

    Intended experiment B:

        Stage2:
            Face Stage2 feature + Context 112

        Stage3:
            Face Stage3 feature + Context 112

        Stage4:
            Face Stage4 feature + Context 224

    --------------------------------------------------------
    Face branch
    --------------------------------------------------------

        Face ROI
            ↓
        EfficientFormerV2-S0
            ↓
        Stage1
            ↓
        Stage2 -> GAP -> f2
            ↓
        Stage3 -> GAP -> f3
            ↓
        Stage4 -> GAP -> f4

    --------------------------------------------------------
    Context branch
    --------------------------------------------------------

        Full RGB
        ├── Resize 112 -> TinyContextEncoder -> c_low
        └── Resize 224 -> TinyContextEncoder -> c_high

    IMPORTANT:

        The SAME TinyContextEncoder parameters are used for
        both c_low and c_high.

        Therefore the high-resolution branch does NOT
        introduce a second Context encoder.

    --------------------------------------------------------
    Fusion
    --------------------------------------------------------

        Stage2:
            z2 = Concat(f2, c_low)

        Stage3:
            z3 = Concat(f3, c_low)

        Stage4:
            z4 = Concat(f4, c_high)

    --------------------------------------------------------
    Authentication
    --------------------------------------------------------

        z2 -> AuthHead2 -> logit2
        z3 -> AuthHead3 -> logit3
        z4 -> AuthHead4 -> logit4

    No:
        - Router
        - Gate
        - Projection
        - Dynamic Context weighting
        - Manually assigned Face/Context weight

    This structure is also intended to become the baseline
    for later Early Exit experiments.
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

        # Face backbone

        self.backbone = TimmBackbone(name=backbone_name, pretrained=pretrained)

        if len(self.backbone.stage_channels) != 4:
            raise RuntimeError(
                "Multi-stage model expects exactly four selected backbone stages."
            )

        (stage1_dim, stage2_dim, stage3_dim, stage4_dim) = [
            int(x) for x in self.backbone.stage_channels
        ]

        self.stage1_dim = stage1_dim
        self.stage2_dim = stage2_dim
        self.stage3_dim = stage3_dim
        self.stage4_dim = stage4_dim

        # Shared GAP for all Face stages.
        self.face_pool = nn.AdaptiveAvgPool2d(output_size=1)

        # Context encoder
        #
        # IMPORTANT:
        #
        # Only ONE encoder exists.
        #
        # It processes:
        #
        #     context_low  = 112 x 112
        #     context_high = 224 x 224
        #
        # using shared parameters.

        self.context_encoder = TinyContextEncoder(context_dim=context_dim)

        self.context_dim = int(context_dim)

        # Fused dimensions

        self.stage2_fused_dim = self.stage2_dim + self.context_dim

        self.stage3_fused_dim = self.stage3_dim + self.context_dim

        self.stage4_fused_dim = self.stage4_dim + self.context_dim

        # Stage-specific authentication heads
        #
        # Each stage owns an independent classifier.
        #
        # Later these naturally become Early Exit heads.

        self.stage2_auth_head = AuthHead(
            in_dim=self.stage2_fused_dim, hidden_dim=hidden_dim, dropout=dropout
        )

        self.stage3_auth_head = AuthHead(
            in_dim=self.stage3_fused_dim, hidden_dim=hidden_dim, dropout=dropout
        )

        self.stage4_auth_head = AuthHead(
            in_dim=self.stage4_fused_dim, hidden_dim=hidden_dim, dropout=dropout
        )

    # Normalization

    def get_face_input_normalization(self):
        """
        Face branch uses the normalization required by
        the pretrained timm backbone.
        """

        return self.backbone.get_input_normalization()

    def get_context_input_normalization(self):
        """
        Keep the same ImageNet normalization used by E3.

        Both Context 112 and Context 224 use exactly the
        same normalization.

        Resolution is the intended experimental variable,
        not normalization.
        """

        mean = (0.485, 0.456, 0.406)

        std = (0.229, 0.224, 0.225)

        return (mean, std)

    # Helper

    def _global_pool(self, feature_map: torch.Tensor) -> torch.Tensor:
        """
        Convert:

            [B, C, H, W]

        into:

            [B, C]
        """

        feature = self.face_pool(feature_map)

        feature = torch.flatten(feature, start_dim=1)

        return feature

    # Forward

    def forward(
        self, face: torch.Tensor, context_low: torch.Tensor, context_high: torch.Tensor
    ) -> dict[str, torch.Tensor]:

        # Face branch

        stage_features = self.backbone(face)

        stage2_map = stage_features["stage2"]

        stage3_map = stage_features["stage3"]

        stage4_map = stage_features["stage4"]

        # GAP

        f2 = self._global_pool(stage2_map)

        f3 = self._global_pool(stage3_map)

        f4 = self._global_pool(stage4_map)

        # Context branch
        #
        # SAME encoder, shared parameters.

        c_low = self.context_encoder(context_low)

        c_high = self.context_encoder(context_high)

        # Dimension sanity checks

        if f2.shape[1] != self.stage2_dim:
            raise RuntimeError(
                f"Unexpected Stage2 feature dim: {f2.shape[1]} vs {self.stage2_dim}"
            )

        if f3.shape[1] != self.stage3_dim:
            raise RuntimeError(
                f"Unexpected Stage3 feature dim: {f3.shape[1]} vs {self.stage3_dim}"
            )

        if f4.shape[1] != self.stage4_dim:
            raise RuntimeError(
                f"Unexpected Stage4 feature dim: {f4.shape[1]} vs {self.stage4_dim}"
            )

        if c_low.shape[1] != self.context_dim:
            raise RuntimeError(
                f"Unexpected low Context dim: {c_low.shape[1]} vs {self.context_dim}"
            )

        if c_high.shape[1] != self.context_dim:
            raise RuntimeError(
                f"Unexpected high Context dim: {c_high.shape[1]} vs {self.context_dim}"
            )

        # Static direct-concat fusion
        #
        # Experiment B:
        #
        # Stage2 -> c_low  (112)
        # Stage3 -> c_low  (112)
        # Stage4 -> c_high (224)

        stage2_fused = torch.cat([f2, c_low], dim=1)

        stage3_fused = torch.cat([f3, c_low], dim=1)

        stage4_fused = torch.cat([f4, c_high], dim=1)

        # Stage-specific authentication

        stage2_logit = self.stage2_auth_head(stage2_fused)

        stage3_logit = self.stage3_auth_head(stage3_fused)

        stage4_logit = self.stage4_auth_head(stage4_fused)

        stage2_logit = stage2_logit.squeeze(dim=-1)

        stage3_logit = stage3_logit.squeeze(dim=-1)

        stage4_logit = stage4_logit.squeeze(dim=-1)

        # Outputs

        return {
            # Main logits
            "stage2_logit": (stage2_logit),
            "stage3_logit": (stage3_logit),
            "stage4_logit": (stage4_logit),
            # Stage4 is the final prediction before
            # introducing Early Exit.
            "logit": (stage4_logit),
            # Face representations
            "stage2_face_feature": (f2),
            "stage3_face_feature": (f3),
            "stage4_face_feature": (f4),
            # Context representations
            "context_low_feature": (c_low),
            "context_high_feature": (c_high),
            # Fused representations
            "stage2_fused_feature": (stage2_fused),
            "stage3_fused_feature": (stage3_fused),
            "stage4_fused_feature": (stage4_fused),
            # Preserve original feature maps
            "stage_features": (stage_features),
        }
