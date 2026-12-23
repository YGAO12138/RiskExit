from __future__ import annotations

from torch import nn


class DepthwiseSeparableBlock(nn.Module):
    """
    Lightweight depthwise-separable convolution block.

    Depthwise 3x3
        ->
    Pointwise 1x1
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class TinyContextEncoder(nn.Module):
    """
    Tiny full-image context encoder.

    Expected input:
        [B, 3, 112, 112]

    Output:
        context vector c_i:
        [B, 128]

    This encoder is deliberately lightweight because its role in
    the final architecture is auxiliary global-context modelling,
    not replacing the main face backbone.
    """

    def __init__(self, context_dim: int = 128):
        super().__init__()

        self.context_dim = int(context_dim)

        # Stem
        #
        # 112 x 112
        #     ->
        # 56 x 56
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )

        # Tiny context stages
        #
        # 56 -> 28 -> 14 -> 7
        self.stage1 = DepthwiseSeparableBlock(in_channels=32, out_channels=48, stride=2)

        self.stage2 = DepthwiseSeparableBlock(in_channels=48, out_channels=80, stride=2)

        self.stage3 = DepthwiseSeparableBlock(
            in_channels=80, out_channels=(self.context_dim), stride=2
        )

        # Global pooling
        self.pool = nn.AdaptiveAvgPool2d(output_size=1)

    @property
    def out_dim(self):
        return self.context_dim

    def forward_features(self, x):
        x = self.stem(x)

        x = self.stage1(x)

        x = self.stage2(x)

        x = self.stage3(x)

        return x

    def forward(self, x):
        feature_map = self.forward_features(x)

        context = self.pool(feature_map).flatten(1)

        return context
