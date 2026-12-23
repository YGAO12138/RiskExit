"""Attribute heads reconstructed from the training and CPU evaluation interfaces.

The per-stage layer order and parameter names follow AttributeHeadCompat in
the CPU benchmark. The trainer consumes the logits. Risk features additionally
use the projected embeddings.
"""

from torch import Tensor, nn


class FaceAttributeHead(nn.Module):
    def __init__(
        self, input_dim: int, projection_dim: int, num_attributes: int, dropout: float
    ):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(projection_dim, num_attributes)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        embedding = self.projection(x)
        return embedding, self.classifier(embedding)


class MultiStageFaceAttributeHeads(nn.Module):
    """Three independent heads on pooled face features, without context."""

    def __init__(
        self,
        stage2_dim: int,
        stage3_dim: int,
        stage4_dim: int,
        num_attributes: int = 40,
        projection_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        for stage, width in enumerate((stage2_dim, stage3_dim, stage4_dim), start=2):
            self.add_module(
                f"stage{stage}_head",
                FaceAttributeHead(width, projection_dim, num_attributes, dropout),
            )

    def forward(
        self,
        stage2_face_feature: Tensor,
        stage3_face_feature: Tensor,
        stage4_face_feature: Tensor,
    ) -> dict[str, Tensor]:
        features = (stage2_face_feature, stage3_face_feature, stage4_face_feature)
        output = {}
        for stage, feature in enumerate(features, start=2):
            head = getattr(self, f"stage{stage}_head")
            embedding, logits = head(feature)
            output[f"stage{stage}_attribute_embedding"] = embedding
            output[f"stage{stage}_attribute_logits"] = logits
        return output
