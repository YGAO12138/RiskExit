from __future__ import annotations

import timm
import torch
from timm.data import resolve_model_data_config
from torch import nn

BACKBONE_REGISTRY = {
    "mobilenetv3_large": "mobilenetv3_large_100",
    "mobilevitv2_075": "mobilevitv2_075.cvnets_in1k",
    "efficientformerv2_s0": "efficientformerv2_s0.snap_dist_in1k",
}


class TimmBackbone(nn.Module):
    """
    统一封装不同的 timm Backbone。

    返回四级特征：
        stage1
        stage2
        stage3
        stage4

    当前 Auth-only 实验只使用 stage4。
    后续 Stage-specific LoRA / Early Exit
    可以直接使用 stage2 / stage3 / stage4。
    """

    def __init__(self, name: str, pretrained: bool = True):
        super().__init__()

        if name not in BACKBONE_REGISTRY:
            raise ValueError(
                f"Unknown backbone: {name}\n"
                f"Available backbones: {list(BACKBONE_REGISTRY.keys())}"
            )

        self.friendly_name = name
        self.timm_name = BACKBONE_REGISTRY[name]

        print(f"\n[Backbone] Creating {self.timm_name}")

        self.model = timm.create_model(
            self.timm_name, pretrained=pretrained, features_only=True
        )

        channels = list(self.model.feature_info.channels())

        print(f"[Backbone] Available feature channels: {channels}")

        if len(channels) < 4:
            raise RuntimeError(
                f"{self.timm_name} returned only {len(channels)} feature levels."
            )

        # 为后续统一成 B1-B4，
        # 当前选最深的四个 hierarchical features
        self.stage_channels = channels[-4:]

        print(f"[Backbone] Selected B1-B4 channels: {self.stage_channels}")

        data_config = resolve_model_data_config(self.model)

        self.data_mean = tuple(data_config["mean"])

        self.data_std = tuple(data_config["std"])

    @property
    def out_channels(self) -> int:
        """
        Stage4 输出通道数。
        """
        return int(self.stage_channels[-1])

    def get_input_normalization(self):
        return self.data_mean, self.data_std

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:

        features = self.model(x)

        if not isinstance(features, (list, tuple)):
            raise RuntimeError("features_only model did not return a feature list.")

        if len(features) < 4:
            raise RuntimeError(f"Expected >= 4 feature maps, but got {len(features)}.")

        features = features[-4:]

        return {
            "stage1": features[0],
            "stage2": features[1],
            "stage3": features[2],
            "stage4": features[3],
        }
