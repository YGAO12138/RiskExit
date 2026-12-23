"""Compatibility implementation for the attribute-error gate.

The original evaluation scripts specify a 64/32 MLP and apply sigmoid
outside the module. This release uses the same hidden-layer operations as
the FAS risk gate. Historical checkpoint compatibility is unverified.
"""

from models.auth_risk_gate import AuthRiskGate


class FaceRiskGate(AuthRiskGate):
    """Predict a logit for the fraction of incorrect facial attributes.

    Each instance has independent weights. The deployment inputs contain
    154 features at stage 2 and 166 at stage 3.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim1: int = 64,
        hidden_dim2: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(input_dim, hidden_dim1, hidden_dim2, dropout)
