from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
import torch
from PIL import Image

from datasets.celeba_spoof_face_context import CelebASpoofFaceContextDataset


class CelebASpoofShuffledContextDataset(CelebASpoofFaceContextDataset):
    """
    E4 Shuffle-Context dataset.

    Face / label come from sample i.
    Context comes from another sample pi(i).

        Face_i + Context_pi(i)

    Requirements:
        - pi is a permutation
        - pi(i) != i for every sample
        - no training-time augmentation in Official Test

    This changes ONLY the Face/Context correspondence.
    """

    def __init__(self, *args, context_index_map: Sequence[int], **kwargs):
        super().__init__(*args, **kwargs)

        mapping = np.asarray(context_index_map, dtype=np.int64)

        n = len(self)

        if mapping.ndim != 1:
            raise ValueError("context_index_map must be 1-D.")

        if len(mapping) != n:
            raise ValueError(
                f"context_index_map length mismatch: {len(mapping)} vs {n}"
            )

        if np.any(mapping < 0) or np.any(mapping >= n):
            raise ValueError("context_index_map contains out-of-range indices.")

        # E4 uses a true permutation.
        if not np.array_equal(np.sort(mapping), np.arange(n, dtype=np.int64)):
            raise ValueError(
                "context_index_map must be a permutation of all dataset indices."
            )

        fixed_points = np.where(mapping == np.arange(n, dtype=np.int64))[0]

        if len(fixed_points) > 0:
            raise ValueError(
                "E4 shuffle contains self-matches. "
                f"First fixed points: "
                f"{fixed_points[:20].tolist()}"
            )

        self.context_index_map = mapping

    def __getitem__(self, index: int) -> Dict[str, Any]:

        # Target sample:
        # Face + label + metadata

        record = self.records[index]

        original_index = int(self.record_indices[index])

        face_path = self._resolve_image_path(record["path"])

        if not face_path.exists():
            raise FileNotFoundError(f"Face image not found: {face_path}")

        # Shuffled Context source

        context_dataset_index = int(self.context_index_map[index])

        context_record = self.records[context_dataset_index]

        context_original_index = int(self.record_indices[context_dataset_index])

        context_path = self._resolve_image_path(context_record["path"])

        if not context_path.exists():
            raise FileNotFoundError(f"Context image not found: {context_path}")

        # Load Face source image

        with Image.open(face_path) as img:
            face_source = img.convert("RGB")

        # Face bbox

        if self.bbox_cache is not None:
            bbox = self.bbox_cache[original_index]

        else:
            bbox = self._get_bbox(record, face_path)

        if bbox is None:
            raise FileNotFoundError(f"No bbox found for Face image:\n{face_path}")

        bbox_array = np.asarray(bbox, dtype=np.float64)

        if len(bbox_array) < 4 or not np.isfinite(bbox_array[:4]).all():
            raise ValueError(f"Invalid Face bbox at original index {original_index}")

        if bbox_array[2] <= 0 or bbox_array[3] <= 0:
            raise ValueError(
                "Face bbox has non-positive "
                "width/height at "
                f"original index "
                f"{original_index}"
            )

        face = self._square_crop(face_source, bbox)

        # Load WRONG Context source image

        with Image.open(context_path) as img:
            context = img.convert("RGB")

        # train=False during E4 Official Test,
        # therefore no random flip is applied.
        face, context = self._transform_pair(face, context)

        return {
            "face_image": face,
            "context_image": context,
            # Label always belongs to Face i.
            "label": torch.tensor(float(record["label"]), dtype=torch.float32),
            "spoof_type": (record["spoof_type"]),
            "illumination": (record["illumination"]),
            "environment": (record["environment"]),
            "subject_id": (record["subject_id"]),
            "path": (record["path"]),
            "original_index": (original_index),
            # E4-specific metadata
            "context_source_dataset_index": (context_dataset_index),
            "context_source_original_index": (context_original_index),
            "context_source_path": (context_record["path"]),
            "context_source_label": int(context_record["label"]),
            "context_source_subject_id": (context_record["subject_id"]),
        }
