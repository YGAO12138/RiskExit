"""FAS risk network from the experiment appendix, with stage defaults."""

from torch import nn


class AuthRiskGate(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim1: int = 32,
        hidden_dim2: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.network = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim1),
            nn.LayerNorm(hidden_dim1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.LayerNorm(hidden_dim2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim2, 1),
        )

    def forward(self, x):
        if x.ndim != 2:
            raise ValueError(f"Expected [B,D], got {x.shape}")
        if x.shape[1] != self.input_dim:
            raise ValueError(f"Expected D={self.input_dim}, got D={x.shape[1]}")
        return self.network(x).squeeze(-1)
