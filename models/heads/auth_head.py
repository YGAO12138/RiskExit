from __future__ import annotations

import torch
from torch import nn


class AuthHead(nn.Module):
    """
    当前最简单的 Live / Spoof 二分类 Head。

    输入：
        Backbone 最深层全局特征 f4

    输出：
        一个 logit

    注意：
        不在这里做 sigmoid。
        训练阶段使用 BCEWithLogitsLoss。
    """

    def __init__(self, in_dim: int, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()

        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        return self.net(x)
