from __future__ import annotations

import json
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from torch.utils.data import Dataset, WeightedRandomSampler


class CelebASpoofDataset(Dataset):
    """
    CelebA-Spoof dataset loader.

    Label convention used by this project:
        0 = Live
        1 = Spoof

    Official CelebA-Spoof label layout:
        labels[0:40] : face attributes
        labels[40]   : spoof type
        labels[41]   : illumination
        labels[42]   : environment
        labels[43]   : live / spoof

    BBox source priority:
        1. Pre-built bbox cache, if provided
        2. BBox embedded in annotation JSON
        3. *_BB.txt sidecar file

    The bbox cache stores:
        [x, y, w, h]

    in the original CelebA-Spoof 224x224 reference coordinates.
    """

    def __init__(
        self,
        root: str,
        split: str,
        transform=None,
        crop_margin: float = 1.2,
        bbox_reference_size: Optional[int] = 224,
        indices: Optional[Sequence[int]] = None,
        bbox_cache_path: Optional[str] = None,
    ):
        super().__init__()

        self.root = Path(root)
        self.split = split.lower()
        self.transform = transform
        self.crop_margin = float(crop_margin)
        self.bbox_reference_size = bbox_reference_size

        if self.split not in {"train", "test"}:
            raise ValueError(f"split must be 'train' or 'test', got: {split}")

        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root does not exist: {self.root}")

        # Load annotation
        self.annotation_path = self._find_annotation_file()

        raw_records = self._load_annotation_file(self.annotation_path)

        all_records = [self._normalize_record(record) for record in raw_records]

        if len(all_records) == 0:
            raise RuntimeError(f"No valid records found in {self.annotation_path}")

        # Number of records in the ORIGINAL annotation.
        #
        # BBox cache always follows this original order.
        self.full_record_count = len(all_records)

        # Optional subset
        #
        # record_indices maps:
        #
        # current dataset index
        #       ↓
        # original annotation index
        #
        # This guarantees bbox-cache alignment even when
        # indices=... is used.
        if indices is None:
            self.record_indices = np.arange(self.full_record_count, dtype=np.int64)

            self.records = all_records

        else:
            self.record_indices = np.asarray(indices, dtype=np.int64)

            if self.record_indices.ndim != 1:
                raise ValueError("indices must be a 1-D sequence.")

            if len(self.record_indices) == 0:
                raise ValueError("indices cannot be empty.")

            if np.any(self.record_indices < 0):
                raise IndexError("indices contain negative values.")

            if np.any(self.record_indices >= self.full_record_count):
                raise IndexError("indices contain values outside the annotation range.")

            self.records = [all_records[int(i)] for i in self.record_indices]

        if len(self.records) == 0:
            raise RuntimeError(f"No valid records found in {self.annotation_path}")

        # Basic metadata
        self.labels = [int(record["label"]) for record in self.records]

        self.subject_ids = [str(record["subject_id"]) for record in self.records]

        # Optional BBox cache
        #
        # Expected:
        #
        # shape = (N, 4)
        # dtype = float32
        #
        # row = [x, y, w, h]
        #
        # N must equal ORIGINAL annotation length.
        self.bbox_cache = None
        self.bbox_cache_path = None

        if bbox_cache_path is not None:
            bbox_cache_path = Path(bbox_cache_path)

            if not bbox_cache_path.exists():
                raise FileNotFoundError(f"BBox cache not found: {bbox_cache_path}")

            bbox_cache = np.load(bbox_cache_path, mmap_mode="r", allow_pickle=False)

            if bbox_cache.ndim != 2:
                raise ValueError(
                    f"BBox cache must be 2-D, got shape: {bbox_cache.shape}"
                )

            if bbox_cache.shape[1] != 4:
                raise ValueError(
                    f"BBox cache must have shape (N, 4), got: {bbox_cache.shape}"
                )

            if bbox_cache.shape[0] != self.full_record_count:
                raise ValueError(
                    "BBox cache length does not "
                    "match original annotation length: "
                    f"{bbox_cache.shape[0]} vs "
                    f"{self.full_record_count}"
                )

            if not np.issubdtype(bbox_cache.dtype, np.number):
                raise TypeError("BBox cache must contain numeric values.")

            self.bbox_cache = bbox_cache
            self.bbox_cache_path = bbox_cache_path

            print("[CelebASpoofDataset] Loaded bbox cache:")

            print(f"  path: {bbox_cache_path}")

            print(f"  shape: {bbox_cache.shape}")

            print(f"  dtype: {bbox_cache.dtype}")

    # Annotation discovery

    def _candidate_annotation_paths(self) -> List[Path]:
        """
        Common CelebA-Spoof annotation locations.
        """

        if self.split == "train":
            names = [
                "metas/intra_test/items_train.json",
                "metas/intra_test/train_label.json",
                "metas/labels/train_label.json",
                "train_label.json",
            ]

        else:
            names = [
                "metas/intra_test/items_test.json",
                "metas/intra_test/test_label.json",
                "metas/labels/test_label.json",
                "test_label.json",
            ]

        return [self.root / name for name in names]

    def _find_annotation_file(self) -> Path:

        candidates = self._candidate_annotation_paths()

        for path in candidates:
            if path.exists():
                return path

        searched = "\n".join(f"  - {path}" for path in candidates)

        raise FileNotFoundError(
            "Could not find a supported "
            f"CelebA-Spoof {self.split} "
            "annotation file.\n"
            f"Searched:\n{searched}\n\n"
            "Run scripts/audit_dataset.py "
            "after extraction and inspect "
            "the real directory structure "
            "before changing the loader."
        )

    # Annotation parser

    @staticmethod
    def _load_annotation_file(path: Path) -> List[Dict[str, Any]]:
        """
        Convert different common JSON layouts
        into a list of records.
        """

        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        # Layout A:
        #
        # [
        #   {
        #       "path": ...,
        #       "bbox": ...,
        #       "labels": ...
        #   },
        #   ...
        # ]
        if isinstance(data, list):
            records = []

            for item in data:
                if not isinstance(item, dict):
                    raise TypeError("List-style annotation contains a non-dict item.")

                records.append(item)

            return records

        if not isinstance(data, dict):
            raise TypeError(f"Unsupported annotation root type: {type(data)}")

        values = list(data.values())

        # Layout B:
        #
        # {
        #   "0": {
        #       "path": ...,
        #       "bbox": ...,
        #       "labels": ...
        #   },
        #   ...
        # }
        if values and all(isinstance(v, dict) for v in values):

            def sort_key(key: str):
                try:
                    return (0, int(key))

                except (TypeError, ValueError):
                    return (1, str(key))

            return [data[key] for key in sorted(data.keys(), key=sort_key)]

        # Layout C:
        #
        # {
        #   "Data/train/...jpg":
        #       [labels...],
        #   ...
        # }
        if values and all(isinstance(v, (list, tuple)) for v in values):
            records = []

            for image_path, labels in data.items():
                records.append({"path": image_path, "labels": labels})

            return records

        raise ValueError(
            "Unsupported JSON annotation "
            "structure. Please inspect "
            "the actual annotation file."
        )

    # Record normalization

    def _normalize_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """
        Convert one annotation record into
        our internal representation.
        """

        image_path = (
            record.get("path")
            or record.get("image_path")
            or record.get("img_path")
            or record.get("image")
        )

        if image_path is None:
            raise KeyError("Annotation record has no image path field.")

        image_path = str(image_path)

        labels = record.get("labels")

        spoof_type = None
        illumination = None
        environment = None

        # Official rich-label layout
        if isinstance(labels, (list, tuple)):
            if len(labels) >= 44:
                spoof_type = int(labels[40])

                illumination = int(labels[41])

                environment = int(labels[42])

                label = int(labels[43])

            elif len(labels) == 1:
                label = int(labels[0])

            else:
                raise ValueError(
                    f"Unexpected labels length {len(labels)} for image: {image_path}"
                )

        # Derived annotation layout
        elif "label" in record:
            label = int(record["label"])

            if "spoof_type" in record:
                spoof_type = int(record["spoof_type"])

            if "illumination" in record:
                illumination = int(record["illumination"])

            if "environment" in record:
                environment = int(record["environment"])

        else:
            raise KeyError(f"No supported label field for image: {image_path}")

        if label not in {0, 1}:
            raise ValueError(
                f"Live/Spoof label must be 0 or 1, got {label} for {image_path}"
            )

        bbox = record.get("bbox")

        subject_id = (
            record.get("subject_id")
            or record.get("subject")
            or self._infer_subject_id(image_path)
        )

        return {
            "path": image_path,
            "label": label,
            "spoof_type": spoof_type,
            "illumination": illumination,
            "environment": environment,
            "bbox": bbox,
            "subject_id": str(subject_id),
        }

    # Subject ID

    @staticmethod
    def _infer_subject_id(image_path: str) -> str:
        """
        Infer subject ID from CelebA-Spoof path.

        Example:
            Data/train/1234/live/xxx.jpg

        subject_id:
            1234
        """

        path = Path(image_path)

        parts = path.parts

        for split_name in ("train", "test"):
            if split_name in parts:
                idx = parts.index(split_name)

                if idx + 1 < len(parts) - 1:
                    return parts[idx + 1]

        # Conservative fallback.
        parent = path.parent.name

        if parent:
            return parent

        return path.stem

    # Image path

    def _resolve_image_path(self, relative_path: str) -> Path:

        path = Path(relative_path)

        if path.is_absolute():
            return path

        return self.root / path

    # BBox loading

    @staticmethod
    def _bbox_sidecar_candidates(image_path: Path) -> List[Path]:
        """
        Common CelebA-Spoof bbox sidecar
        naming conventions.

        image.jpg
        ->
        image_BB.txt
        """

        return [
            image_path.with_name(image_path.stem + "_BB.txt"),
            image_path.with_suffix(".txt"),
        ]

    def _load_bbox_from_sidecar(self, image_path: Path) -> Optional[List[float]]:

        for bbox_path in self._bbox_sidecar_candidates(image_path):
            if not bbox_path.exists():
                continue

            text = bbox_path.read_text(encoding="utf-8").strip()

            if not text:
                continue

            # Handle both spaces and commas.
            text = text.replace(",", " ")

            values = [token for token in text.split() if token]

            if len(values) < 4:
                continue

            try:
                bbox = [float(values[i]) for i in range(4)]

            except ValueError:
                continue

            return bbox

        return None

    def _get_bbox(
        self, record: Dict[str, Any], image_path: Path
    ) -> Optional[List[float]]:
        """
        Original bbox loading logic.

        Used when:
            - bbox cache is disabled
            - bbox cache is being built
        """

        bbox = record.get("bbox")

        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            return [float(bbox[i]) for i in range(4)]

        return self._load_bbox_from_sidecar(image_path)

    # BBox scaling

    def _scale_bbox(
        self, bbox: Sequence[float], image_width: int, image_height: int
    ) -> Tuple[float, float, float, float]:
        """
        bbox format:
            x, y, width, height

        CelebA-Spoof bbox coordinates are
        represented in a 224x224 reference
        coordinate system.
        """

        x, y, w, h = [float(v) for v in bbox[:4]]

        if self.bbox_reference_size is not None:
            reference = float(self.bbox_reference_size)

            scale_x = image_width / reference

            scale_y = image_height / reference

            x *= scale_x
            w *= scale_x

            y *= scale_y
            h *= scale_y

        return (x, y, w, h)

    # Face crop

    def _square_crop(self, image: Image.Image, bbox: Sequence[float]) -> Image.Image:
        """
        Expand bbox using crop_margin.

        NOTE:
        Near image boundaries, clipping may result
        in a slightly non-square crop.

        This behavior is intentionally preserved
        from the validated E0/E1 preprocessing
        pipeline.
        """

        (image_width, image_height) = image.size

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
            raise ValueError(f"Invalid crop after clipping: {(x1, y1, x2, y2)}")

        return image.crop((x1, y1, x2, y2))

    # PyTorch Dataset interface

    def __len__(self) -> int:

        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:

        record = self.records[index]

        image_path = self._resolve_image_path(record["path"])

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Load RGB image
        with Image.open(image_path) as img:
            image = img.convert("RGB")

        # Load bbox
        #
        # Fast path:
        #     bbox cache
        #
        # Slow fallback:
        #     JSON / *_BB.txt
        if self.bbox_cache is not None:
            original_index = int(self.record_indices[index])

            bbox = self.bbox_cache[original_index]

        else:
            bbox = self._get_bbox(record, image_path)

        if bbox is None:
            raise FileNotFoundError(
                "No bbox found for image:\n"
                f"{image_path}\n"
                "Neither bbox cache, "
                "JSON bbox nor *_BB.txt "
                "sidecar was available."
            )

        # Face ROI
        face = self._square_crop(image, bbox)

        # Transform
        if self.transform is not None:
            face = self.transform(face)

        # Output
        return {
            "image": face,
            "label": torch.tensor(float(record["label"]), dtype=torch.float32),
            "spoof_type": (record["spoof_type"]),
            "illumination": (record["illumination"]),
            "environment": (record["environment"]),
            "subject_id": (record["subject_id"]),
            "path": (record["path"]),
        }


# Train / Dev split utility


def make_train_dev_split(
    dataset: CelebASpoofDataset, dev_ratio: float = 0.10, seed: int = 42
) -> Tuple[List[int], List[int]]:
    """
    Split the official training set
    into train / dev.

    Preferred:
        subject-disjoint
        approximately stratified

    Fallback:
        stratified sample-level split

    NOTE:
        The formal E1 training script currently
        implements its own verified subject-disjoint
        split and does not rely on the fallback.
    """

    labels = np.asarray(dataset.labels, dtype=np.int64)

    groups = np.asarray(dataset.subject_ids, dtype=object)

    indices = np.arange(len(dataset))

    unique_groups = np.unique(groups)

    n_splits = max(2, int(round(1.0 / dev_ratio)))

    n_splits = min(n_splits, len(unique_groups))

    if len(unique_groups) >= 2 and n_splits >= 2:
        try:
            splitter = StratifiedGroupKFold(
                n_splits=n_splits, shuffle=True, random_state=seed
            )

            (train_idx, dev_idx) = next(splitter.split(indices, labels, groups))

            return (train_idx.tolist(), dev_idx.tolist())

        except ValueError as exc:
            warnings.warn(
                "Subject-aware split failed. "
                "Falling back to stratified "
                "sample split.\n"
                f"Reason: {exc}",
                RuntimeWarning,
            )

    warnings.warn(
        "Could not establish a reliable "
        "subject-aware split. "
        "Using a stratified sample-level "
        "split. This must NOT be accepted "
        "for formal experiments until "
        "subject IDs have been audited.",
        RuntimeWarning,
    )

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=dev_ratio, random_state=seed
    )

    (train_idx, dev_idx) = next(splitter.split(indices, labels))

    return (train_idx.tolist(), dev_idx.tolist())


# Balanced sampler utility


def build_balanced_sampler(labels: Sequence[int]) -> WeightedRandomSampler:
    """
    Build class-balanced sampler.

    Each class receives approximately
    equal total sampling probability.
    """

    labels = np.asarray(labels, dtype=np.int64)

    counts = Counter(labels.tolist())

    if len(counts) < 2:
        raise ValueError("Balanced sampler requires both Live and Spoof samples.")

    class_weights = {label: (1.0 / count) for (label, count) in counts.items()}

    sample_weights = [class_weights[int(label)] for label in labels]

    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )
