from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from datasets.celeba_spoof import CelebASpoofDataset


class CelebASpoofMultiScaleContextDataset(CelebASpoofDataset):
    """
    Multi-stage static Context dataset.

    --------------------------------------------------------
    Data flow
    --------------------------------------------------------

    One original RGB image is read from disk exactly once.

        Original RGB
        ├── bbox crop -> Face image
        ├── resize -> Context Low
        └── resize -> Context High

    Default intended configuration:

        Face:
            224 x 224

        Context Low:
            112 x 112

        Context High:
            112 x 112   (Experiment A)

        or:

            224 x 224   (Experiment B)

    Both Context branches use exactly the same normalization.

    --------------------------------------------------------
    Synchronization
    --------------------------------------------------------

    During training, ONE horizontal-flip decision is sampled
    and applied consistently to:

        Face
        Context Low
        Context High

    --------------------------------------------------------
    Label convention
    --------------------------------------------------------

        0 = Live
        1 = Spoof

    --------------------------------------------------------
    Important
    --------------------------------------------------------

    This dataset does NOT:

        - modify the source dataset
        - save transformed images
        - change bbox coordinates
        - use dynamic Context weighting
        - use synthetic degradation

    All image transformations happen in memory.
    """

    def __init__(
        self,
        root: str,
        split: str,
        face_input_size: int,
        context_low_input_size: int,
        context_high_input_size: int,
        face_mean: Sequence[float],
        face_std: Sequence[float],
        context_mean: Sequence[float],
        context_std: Sequence[float],
        train: bool,
        crop_margin: float = 1.2,
        bbox_reference_size: Optional[int] = 224,
        indices: Optional[Sequence[int]] = None,
        bbox_cache_path: Optional[str] = None,
    ):
        # Parent transform is deliberately disabled.
        #
        # We must apply one synchronized transform decision
        # to Face + Context Low + Context High.

        super().__init__(
            root=root,
            split=split,
            transform=None,
            crop_margin=crop_margin,
            bbox_reference_size=bbox_reference_size,
            indices=indices,
            bbox_cache_path=bbox_cache_path,
        )

        self.face_input_size = int(face_input_size)

        self.context_low_input_size = int(context_low_input_size)

        self.context_high_input_size = int(context_high_input_size)

        self.face_mean = tuple(float(x) for x in face_mean)

        self.face_std = tuple(float(x) for x in face_std)

        self.context_mean = tuple(float(x) for x in context_mean)

        self.context_std = tuple(float(x) for x in context_std)

        self.train_mode = bool(train)

        # Validation

        if self.face_input_size <= 0:
            raise ValueError("face_input_size must be positive.")

        if self.context_low_input_size <= 0:
            raise ValueError("context_low_input_size must be positive.")

        if self.context_high_input_size <= 0:
            raise ValueError("context_high_input_size must be positive.")

        for name, values in [
            ("face_mean", self.face_mean),
            ("face_std", self.face_std),
            ("context_mean", self.context_mean),
            ("context_std", self.context_std),
        ]:
            if len(values) != 3:
                raise ValueError(f"{name} must contain 3 values.")

    # Tensor conversion helpers

    def _transform_face(self, face: Image.Image) -> torch.Tensor:

        face = TF.resize(
            face, [self.face_input_size, self.face_input_size], antialias=True
        )

        face = TF.to_tensor(face)

        face = TF.normalize(face, mean=self.face_mean, std=self.face_std)

        return face

    def _transform_context(self, context: Image.Image, input_size: int) -> torch.Tensor:

        context = TF.resize(context, [input_size, input_size], antialias=True)

        context = TF.to_tensor(context)

        context = TF.normalize(context, mean=self.context_mean, std=self.context_std)

        return context

    # Synchronized transform

    def _transform_triplet(self, face: Image.Image, context: Image.Image):
        """
        Apply synchronized geometric augmentation.

        Exactly one flip decision is shared by:

            Face
            Context Low
            Context High

        Context Low / High originate from the same full RGB
        frame.

        If low_size == high_size, the Context image is only
        resized / normalized once and the resulting tensor is
        cloned for the high branch.
        """

        do_flip = False

        if self.train_mode:
            do_flip = bool(torch.rand(1).item() < 0.5)

        if do_flip:
            face = TF.hflip(face)

            context = TF.hflip(context)

        # Face

        face_tensor = self._transform_face(face)

        # Low-resolution Context

        context_low_tensor = self._transform_context(
            context, self.context_low_input_size
        )

        # High-resolution Context
        #
        # Experiment A:
        #     low = 112
        #     high = 112
        #
        # Avoid doing an identical second PIL resize.
        #
        # Experiment B:
        #     low = 112
        #     high = 224
        #
        # Build a genuinely higher-resolution Context tensor.

        if self.context_high_input_size == self.context_low_input_size:
            context_high_tensor = context_low_tensor.clone()

        else:
            context_high_tensor = self._transform_context(
                context, self.context_high_input_size
            )

        return (face_tensor, context_low_tensor, context_high_tensor)

    # Dataset interface

    def __getitem__(self, index: int) -> Dict[str, Any]:

        record = self.records[index]

        # Current subset index -> original annotation index.
        #
        # This is critical because bbox_cache is indexed
        # according to the original 494405-record order.

        original_index = int(self.record_indices[index])

        image_path = self._resolve_image_path(record["path"])

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Read original RGB exactly once.

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        (original_width, original_height) = image.size

        # BBox

        if self.bbox_cache is not None:
            bbox = self.bbox_cache[original_index]

        else:
            bbox = self._get_bbox(record, image_path)

        if bbox is None:
            raise FileNotFoundError(f"No bbox found for image:\n{image_path}")

        bbox_array = np.asarray(bbox, dtype=np.float64)

        if bbox_array.shape[0] < 4 or not np.isfinite(bbox_array[:4]).all():
            raise ValueError(
                f"Invalid/non-finite bbox for original index {original_index}: {bbox}"
            )

        if bbox_array[2] <= 0 or bbox_array[3] <= 0:
            raise ValueError(
                "BBox has non-positive "
                "width/height at original index "
                f"{original_index}: "
                f"{bbox}"
            )

        # Branches
        #
        # Context:
        #     full original RGB image
        #
        # Face:
        #     exact E1/E3 crop implementation

        context = image

        face = self._square_crop(image, bbox)

        # Synchronized transformation

        (face, context_low, context_high) = self._transform_triplet(
            face=face, context=context
        )

        # Output

        return {
            # Network inputs
            "face_image": (face),
            "context_low_image": (context_low),
            "context_high_image": (context_high),
            # Binary FAS label
            "label": torch.tensor(float(record["label"]), dtype=torch.float32),
            # CelebA-Spoof metadata
            "spoof_type": (record["spoof_type"]),
            "illumination": (record["illumination"]),
            "environment": (record["environment"]),
            "subject_id": (record["subject_id"]),
            "path": (record["path"]),
            "original_index": (original_index),
            "original_width": int(original_width),
            "original_height": int(original_height),
        }
