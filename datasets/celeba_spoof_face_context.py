from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from datasets.celeba_spoof import CelebASpoofDataset


class CelebASpoofFaceContextDataset(CelebASpoofDataset):
    """
    E3 Face + Global Context dataset.

    One original RGB image is read from disk exactly once.

    Branches:
        Original RGB
        ├── bbox crop -> Face image
        └── full RGB  -> Context image

    Training augmentation:
        The same horizontal-flip decision is applied to
        BOTH Face and Context branches.

    Face crop behavior is inherited directly from
    CelebASpoofDataset:
        - bbox reference size = 224
        - scale bbox to actual image size
        - side = max(w, h) * crop_margin
        - clip at image boundaries
        - non-square boundary crops are preserved

    Label convention:
        0 = Live
        1 = Spoof
    """

    def __init__(
        self,
        root: str,
        split: str,
        face_input_size: int,
        context_input_size: int,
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
        # Important:
        # parent transform is disabled because E3 must apply
        # synchronized transforms to TWO branches.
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

        self.context_input_size = int(context_input_size)

        self.face_mean = tuple(float(x) for x in face_mean)

        self.face_std = tuple(float(x) for x in face_std)

        self.context_mean = tuple(float(x) for x in context_mean)

        self.context_std = tuple(float(x) for x in context_std)

        self.train_mode = bool(train)

        if self.face_input_size <= 0:
            raise ValueError("face_input_size must be positive.")

        if self.context_input_size <= 0:
            raise ValueError("context_input_size must be positive.")

        for name, values in [
            ("face_mean", self.face_mean),
            ("face_std", self.face_std),
            ("context_mean", self.context_mean),
            ("context_std", self.context_std),
        ]:
            if len(values) != 3:
                raise ValueError(f"{name} must contain 3 values.")

    def _transform_pair(self, face: Image.Image, context: Image.Image):
        """
        Apply synchronized geometric augmentation.

        Marginal Face augmentation remains equivalent to E1:
            RandomHorizontalFlip(p=0.5)

        The only difference is that Context receives exactly
        the same flip decision.
        """

        do_flip = False

        if self.train_mode:
            do_flip = bool(torch.rand(1).item() < 0.5)

        if do_flip:
            face = TF.hflip(face)

            context = TF.hflip(context)

        # Face branch
        # Equivalent to E1:
        # Resize -> ToTensor -> Normalize
        face = TF.resize(
            face, [self.face_input_size, self.face_input_size], antialias=True
        )

        face = TF.to_tensor(face)

        face = TF.normalize(face, mean=self.face_mean, std=self.face_std)

        # Context branch
        # Equivalent normalization definition to E2.
        context = TF.resize(
            context, [self.context_input_size, self.context_input_size], antialias=True
        )

        context = TF.to_tensor(context)

        context = TF.normalize(context, mean=self.context_mean, std=self.context_std)

        return (face, context)

    def __getitem__(self, index: int) -> Dict[str, Any]:

        record = self.records[index]

        original_index = int(self.record_indices[index])

        image_path = self._resolve_image_path(record["path"])

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Read original RGB ONCE.
        with Image.open(image_path) as img:
            image = img.convert("RGB")

        original_width, original_height = image.size

        # Full-image context branch.
        context = image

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
                "BBox has non-positive width/height "
                f"at original index {original_index}: "
                f"{bbox}"
            )

        # Face ROI
        #
        # Exact E1 crop implementation inherited from
        # CelebASpoofDataset.
        face = self._square_crop(image, bbox)

        # Synchronized transform
        face, context = self._transform_pair(face, context)

        return {
            "face_image": face,
            "context_image": context,
            "label": torch.tensor(float(record["label"]), dtype=torch.float32),
            "spoof_type": (record["spoof_type"]),
            "illumination": (record["illumination"]),
            "environment": (record["environment"]),
            "subject_id": (record["subject_id"]),
            "path": (record["path"]),
            "original_index": (original_index),
            "original_width": (int(original_width)),
            "original_height": (int(original_height)),
        }
