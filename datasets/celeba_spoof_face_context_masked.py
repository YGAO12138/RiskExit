from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from datasets.celeba_spoof_face_context import CelebASpoofFaceContextDataset


class CelebASpoofFaceMaskedContextDataset(CelebASpoofFaceContextDataset):
    """
    E5 Face-masked Context diagnostic dataset.

    Face branch:
        normal E1/E3 face crop

    Context branch:
        full RGB image
        -> mask the SAME expanded face ROI used by E1/E3
        -> resize to context resolution

    No retraining is involved.

    The masked area is filled with the context normalization
    mean RGB value, so after normalization it is approximately
    zero rather than becoming an artificial black patch.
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
        super().__init__(
            root=root,
            split=split,
            face_input_size=face_input_size,
            context_input_size=context_input_size,
            face_mean=face_mean,
            face_std=face_std,
            context_mean=context_mean,
            context_std=context_std,
            train=train,
            crop_margin=crop_margin,
            bbox_reference_size=bbox_reference_size,
            indices=indices,
            bbox_cache_path=bbox_cache_path,
        )

        # Convert normalized mean in [0, 1] to RGB pixels.
        self.context_fill_rgb = tuple(
            int(round(float(v) * 255.0)) for v in self.context_mean
        )

    def _get_square_crop_box(
        self, image: Image.Image, bbox: Sequence[float]
    ) -> Tuple[int, int, int, int]:
        """
        Reproduce EXACTLY the crop geometry used by
        CelebASpoofDataset._square_crop(), but return
        coordinates instead of cropping.

        This means E5 masks exactly the spatial ROI that
        the Face branch receives before resize.
        """

        image_width, image_height = image.size

        x, y, w, h = self._scale_bbox(bbox, image_width, image_height)

        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid bbox with non-positive size: {bbox}")

        center_x = x + w / 2.0
        center_y = y + h / 2.0

        side = max(w, h) * self.crop_margin

        x1 = max(0, int(round(center_x - side / 2.0)))

        y1 = max(0, int(round(center_y - side / 2.0)))

        x2 = min(image_width, int(round(center_x + side / 2.0)))

        y2 = min(image_height, int(round(center_y + side / 2.0)))

        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid crop box after clipping: {(x1, y1, x2, y2)}")

        return (x1, y1, x2, y2)

    def __getitem__(self, index: int) -> Dict[str, Any]:

        record = self.records[index]

        original_index = int(self.record_indices[index])

        image_path = self._resolve_image_path(record["path"])

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Read original RGB exactly once.

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        original_width, original_height = image.size

        # BBox

        if self.bbox_cache is not None:
            bbox = self.bbox_cache[original_index]

        else:
            bbox = self._get_bbox(record, image_path)

        if bbox is None:
            raise FileNotFoundError(f"No bbox found for image:\n{image_path}")

        bbox_array = np.asarray(bbox, dtype=np.float64)

        if len(bbox_array) < 4 or not np.isfinite(bbox_array[:4]).all():
            raise ValueError(
                f"Invalid/non-finite bbox at original index {original_index}: {bbox}"
            )

        if bbox_array[2] <= 0 or bbox_array[3] <= 0:
            raise ValueError(
                "BBox has non-positive width/height "
                f"at original index {original_index}: "
                f"{bbox}"
            )

        # Normal Face branch

        face = self._square_crop(image, bbox)

        # E5 Context intervention
        #
        # Mask exactly the expanded Face ROI.

        (x1, y1, x2, y2) = self._get_square_crop_box(image, bbox)

        context = image.copy()

        context.paste(self.context_fill_rgb, (x1, y1, x2, y2))

        # Official Test -> train=False -> no random flip.
        face, context = self._transform_pair(face, context)

        mask_area = (x2 - x1) * (y2 - y1)

        image_area = original_width * original_height

        mask_fraction = float(mask_area) / float(image_area)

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
            "original_width": int(original_width),
            "original_height": int(original_height),
            "mask_x1": int(x1),
            "mask_y1": int(y1),
            "mask_x2": int(x2),
            "mask_y2": int(y2),
            "mask_fraction": (float(mask_fraction)),
        }
