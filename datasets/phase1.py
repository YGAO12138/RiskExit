from __future__ import annotations

import json
import math
import random
import re
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from torch.utils.data import Dataset, WeightedRandomSampler


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class CelebASpoofRecord:
    image_rel: str
    label: int  # 0 = Live, 1 = Spoof
    subject_id: Optional[str] = None
    spoof_type: Optional[str] = None
    illumination: Optional[str] = None
    environment: Optional[str] = None
    bbox: Optional[Tuple[float, float, float, float]] = None
    raw: Optional[Any] = None


def _looks_like_image_path(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    return Path(value).suffix.lower() in IMAGE_SUFFIXES


def _normalise_binary_label(value: Any) -> int:
    """
    Project-wide convention:
      0 = Live / bona fide
      1 = Spoof / attack
    """
    if isinstance(value, bool):
        return int(value)

    if isinstance(value, (int, np.integer)):
        if int(value) in (0, 1):
            return int(value)

    if isinstance(value, float) and value in (0.0, 1.0):
        return int(value)

    if isinstance(value, str):
        token = value.strip().lower()
        live_tokens = {
            "0",
            "live",
            "real",
            "bonafide",
            "bona_fide",
            "bona fide",
            "genuine",
            "negative",
        }
        spoof_tokens = {
            "1",
            "spoof",
            "fake",
            "attack",
            "presentation_attack",
            "presentation attack",
            "positive",
        }
        if token in live_tokens:
            return 0
        if token in spoof_tokens:
            return 1

    raise ValueError(
        f"Cannot map label {value!r} to project convention 0=Live, 1=Spoof. "
        "Audit the annotation format instead of guessing."
    )


def _metadata_to_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _parse_bbox(value: Any) -> Optional[Tuple[float, float, float, float]]:
    if value is None:
        return None

    if isinstance(value, dict):
        lower = {str(k).lower(): v for k, v in value.items()}
        if all(k in lower for k in ("x", "y", "w", "h")):
            return tuple(float(lower[k]) for k in ("x", "y", "w", "h"))
        if all(k in lower for k in ("x1", "y1", "x2", "y2")):
            return tuple(float(lower[k]) for k in ("x1", "y1", "x2", "y2"))

    if isinstance(value, (list, tuple)) and len(value) >= 4:
        return tuple(float(x) for x in value[:4])

    return None


def _infer_subject_id(image_rel: str) -> Optional[str]:
    """
    Conservative subject-id inference.

    We only return an id when the path contains a clearly subject-like numeric
    component. If that cannot be established, return None and let the split
    logic explicitly fall back to stratified random splitting with a warning.
    """
    parts = [p for p in Path(image_rel).parts if p not in (".", "..")]

    # Prefer numeric directory names, which are common in CelebA-Spoof layouts.
    numeric_dirs = [p for p in parts[:-1] if re.fullmatch(r"\d{3,10}", p)]
    if numeric_dirs:
        return numeric_dirs[-1]

    # A filename prefix such as 000123_xxx.jpg can also be a subject id.
    stem = Path(image_rel).stem
    m = re.match(r"^(\d{3,10})[_\-]", stem)
    if m:
        return m.group(1)

    return None


def _extract_from_mapping(
    key: Optional[str], item: Dict[str, Any]
) -> CelebASpoofRecord:
    lower = {str(k).lower(): v for k, v in item.items()}

    image_rel = None
    for name in (
        "path",
        "image_path",
        "img_path",
        "image",
        "img",
        "file",
        "filename",
        "name",
    ):
        if name in lower and _looks_like_image_path(lower[name]):
            image_rel = str(lower[name])
            break

    if image_rel is None and key is not None and _looks_like_image_path(key):
        image_rel = key

    if image_rel is None:
        raise ValueError(f"Could not identify image path in record: {item}")

    label_value = None
    for name in ("label", "target", "class", "is_spoof", "spoof_label"):
        if name in lower:
            label_value = lower[name]
            break

    # Some annotation variants store all attributes in one labels array.
    labels = lower.get("labels")
    if label_value is None and isinstance(labels, (list, tuple)) and len(labels) > 43:
        label_value = labels[43]

    if label_value is None:
        raise ValueError(
            f"No unambiguous Live/Spoof label found for {image_rel}. "
            "Run scripts.audit_dataset after extraction and update the parser "
            "for the actual annotation variant."
        )

    bbox = None
    for name in ("bbox", "box", "face_bbox", "face_box"):
        if name in lower:
            bbox = _parse_bbox(lower[name])
            if bbox is not None:
                break

    subject_id = None
    for name in ("subject_id", "subject", "identity", "person_id", "id"):
        if name in lower and lower[name] is not None:
            subject_id = str(lower[name])
            break
    if subject_id is None:
        subject_id = _infer_subject_id(image_rel)

    spoof_type = lower.get("spoof_type", lower.get("attack_type"))
    illumination = lower.get("illumination", lower.get("light"))
    environment = lower.get("environment", lower.get("scene"))

    if isinstance(labels, (list, tuple)):
        if spoof_type is None and len(labels) > 40:
            spoof_type = labels[40]
        if illumination is None and len(labels) > 41:
            illumination = labels[41]
        if environment is None and len(labels) > 42:
            environment = labels[42]

    return CelebASpoofRecord(
        image_rel=str(image_rel),
        label=_normalise_binary_label(label_value),
        subject_id=subject_id,
        spoof_type=_metadata_to_str(spoof_type),
        illumination=_metadata_to_str(illumination),
        environment=_metadata_to_str(environment),
        bbox=bbox,
        raw=item,
    )


def _extract_from_sequence(
    key: Optional[str], item: Sequence[Any]
) -> CelebASpoofRecord:
    if key is None or not _looks_like_image_path(key):
        raise ValueError(
            "Encountered sequence-style annotation without image-path dictionary key."
        )

    if len(item) <= 43:
        raise ValueError(
            f"Sequence annotation for {key} has length {len(item)}, but the "
            "known CelebA-Spoof layout expects label index 43. "
            "Do not guess; audit this dataset variant."
        )

    return CelebASpoofRecord(
        image_rel=key,
        label=_normalise_binary_label(item[43]),
        subject_id=_infer_subject_id(key),
        spoof_type=_metadata_to_str(item[40]) if len(item) > 40 else None,
        illumination=_metadata_to_str(item[41]) if len(item) > 41 else None,
        environment=_metadata_to_str(item[42]) if len(item) > 42 else None,
        bbox=None,
        raw=list(item),
    )


def _candidate_annotation_paths(root: Path, split: str) -> List[Path]:
    split = split.lower()
    aliases = [split]
    if split == "dev":
        aliases += ["val", "valid", "validation"]

    candidates: List[Path] = []
    for s in aliases:
        candidates.extend(
            [
                root / "metas" / "intra_test" / f"items_{s}.json",
                root / "metas" / f"items_{s}.json",
                root / f"items_{s}.json",
                root / "metas" / f"{s}_label.json",
                root / f"{s}_label.json",
                root / "annotations" / f"{s}.json",
            ]
        )
    return candidates


def discover_annotation_file(root: str | Path, split: str) -> Path:
    root = Path(root).expanduser().resolve()
    for path in _candidate_annotation_paths(root, split):
        if path.is_file():
            return path

    # Small, bounded fallback search for JSONs whose names contain the split.
    matches = []
    split_token = split.lower()
    for path in root.glob("**/*.json"):
        # Avoid traversing huge image trees after enough candidates are found.
        if split_token in path.name.lower():
            matches.append(path)
        if len(matches) >= 20:
            break

    msg = [
        f"Could not find an annotation JSON for split={split!r} under {root}.",
        "Checked common paths:",
    ]
    msg.extend(f"  - {p}" for p in _candidate_annotation_paths(root, split))
    if matches:
        msg.append("JSON files with matching names were found but not auto-selected:")
        msg.extend(f"  - {p}" for p in matches)
    msg.append(
        "Run scripts.audit_dataset after extraction and pass --annotation explicitly "
        "if this release uses a different layout."
    )
    raise FileNotFoundError("\n".join(msg))


def load_celeba_spoof_records(
    root: str | Path, split: str, annotation: Optional[str | Path] = None
) -> Tuple[List[CelebASpoofRecord], Path]:
    root = Path(root).expanduser().resolve()
    annotation_path = (
        Path(annotation).expanduser().resolve()
        if annotation is not None
        else discover_annotation_file(root, split)
    )

    with annotation_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    records: List[CelebASpoofRecord] = []
    errors: List[str] = []

    if isinstance(data, dict):
        iterator = data.items()
        for key, item in iterator:
            try:
                if isinstance(item, dict):
                    rec = _extract_from_mapping(str(key), item)
                elif isinstance(item, (list, tuple)):
                    rec = _extract_from_sequence(str(key), item)
                else:
                    raise ValueError(f"Unsupported record type {type(item).__name__}")
                records.append(rec)
            except Exception as exc:
                if len(errors) < 10:
                    errors.append(f"{key}: {exc}")

    elif isinstance(data, list):
        for i, item in enumerate(data):
            try:
                if not isinstance(item, dict):
                    raise ValueError(
                        "List-style annotation must contain dictionaries with explicit paths."
                    )
                records.append(_extract_from_mapping(None, item))
            except Exception as exc:
                if len(errors) < 10:
                    errors.append(f"index {i}: {exc}")
    else:
        raise ValueError(f"Unsupported top-level JSON type: {type(data).__name__}")

    if not records:
        preview = "\n".join(f"  - {e}" for e in errors)
        raise ValueError(
            f"No usable records parsed from {annotation_path}.\n"
            f"First parser errors:\n{preview}"
        )

    if errors:
        warnings.warn(
            f"Parsed {len(records)} records from {annotation_path}, but some records "
            f"could not be parsed. First errors:\n" + "\n".join(errors),
            RuntimeWarning,
        )

    return records, annotation_path


def _candidate_image_paths(root: Path, image_rel: str) -> List[Path]:
    rel = Path(image_rel)
    if rel.is_absolute():
        return [rel]

    candidates = [
        root / rel,
        root / "CelebA_Spoof" / rel,
        root / "CelebA-Spoof" / rel,
        root / "Data" / rel,
    ]

    # Avoid duplicate paths while preserving order.
    unique = []
    seen = set()
    for p in candidates:
        key = str(p)
        if key not in seen:
            unique.append(p)
            seen.add(key)
    return unique


def resolve_image_path(root: Path, image_rel: str) -> Path:
    candidates = _candidate_image_paths(root, image_rel)
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def _read_sidecar_bbox(image_path: Path) -> Optional[Tuple[float, float, float, float]]:
    candidates = [
        image_path.with_name(image_path.stem + "_BB.txt"),
        image_path.with_suffix(".txt"),
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
            nums = re.findall(r"[-+]?(?:\d*\.\d+|\d+)", text)
            if len(nums) >= 4:
                return tuple(float(x) for x in nums[:4])
        except Exception:
            continue
    return None


def _bbox_to_xyxy(
    bbox: Tuple[float, float, float, float], bbox_format: str
) -> Tuple[float, float, float, float]:
    x1, y1, a, b = bbox
    fmt = bbox_format.lower()
    if fmt == "xywh":
        return x1, y1, x1 + a, y1 + b
    if fmt == "xyxy":
        return x1, y1, a, b
    raise ValueError(f"Unsupported bbox_format={bbox_format!r}; use xywh or xyxy.")


def _scale_bbox_from_reference(
    xyxy: Tuple[float, float, float, float],
    image_w: int,
    image_h: int,
    reference_size: Optional[int],
) -> Tuple[float, float, float, float]:
    if not reference_size:
        return xyxy

    sx = image_w / float(reference_size)
    sy = image_h / float(reference_size)
    x1, y1, x2, y2 = xyxy
    return x1 * sx, y1 * sy, x2 * sx, y2 * sy


def _square_crop_with_margin(
    image: Image.Image, xyxy: Tuple[float, float, float, float], margin: float
) -> Image.Image:
    w, h = image.size
    x1, y1, x2, y2 = xyxy

    x1 = max(0.0, min(float(w), x1))
    y1 = max(0.0, min(float(h), y1))
    x2 = max(0.0, min(float(w), x2))
    y2 = max(0.0, min(float(h), y2))

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid bbox after clipping: {(x1, y1, x2, y2)}")

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    side = max(x2 - x1, y2 - y1) * float(margin)

    left = max(0, int(round(cx - side / 2)))
    top = max(0, int(round(cy - side / 2)))
    right = min(w, int(round(cx + side / 2)))
    bottom = min(h, int(round(cy + side / 2)))

    if right <= left or bottom <= top:
        raise ValueError(
            f"Degenerate crop from bbox={xyxy}, margin={margin}, image_size={(w, h)}"
        )
    return image.crop((left, top, right, bottom))


class CelebASpoofDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        records: Sequence[CelebASpoofRecord],
        transform=None,
        use_bbox: bool = True,
        face_margin: float = 1.20,
        bbox_reference_size: Optional[int] = 224,
        bbox_format: str = "xywh",
        strict_images: bool = True,
    ):
        self.root = Path(root).expanduser().resolve()
        self.records = list(records)
        self.transform = transform
        self.use_bbox = bool(use_bbox)
        self.face_margin = float(face_margin)
        self.bbox_reference_size = bbox_reference_size
        self.bbox_format = bbox_format
        self.strict_images = strict_images
        self._bbox_fallback_warned = False

    def __len__(self) -> int:
        return len(self.records)

    @property
    def labels(self) -> List[int]:
        return [r.label for r in self.records]

    def __getitem__(self, index: int) -> Dict[str, Any]:
        rec = self.records[index]
        image_path = resolve_image_path(self.root, rec.image_rel)

        if not image_path.is_file():
            msg = (
                f"Image file not found for annotation path {rec.image_rel!r}. "
                f"First resolved candidate: {image_path}"
            )
            if self.strict_images:
                raise FileNotFoundError(msg)
            warnings.warn(msg)

        image = Image.open(image_path).convert("RGB")

        bbox_used = None
        if self.use_bbox:
            bbox = rec.bbox
            source = "annotation"
            if bbox is None:
                bbox = _read_sidecar_bbox(image_path)
                source = "sidecar"

            if bbox is not None:
                xyxy = _bbox_to_xyxy(bbox, self.bbox_format)
                if source == "sidecar":
                    xyxy = _scale_bbox_from_reference(
                        xyxy,
                        image_w=image.width,
                        image_h=image.height,
                        reference_size=self.bbox_reference_size,
                    )
                bbox_used = xyxy
                image = _square_crop_with_margin(
                    image, xyxy=xyxy, margin=self.face_margin
                )
            elif not self._bbox_fallback_warned:
                warnings.warn(
                    "No bbox found for at least one image. Falling back to the full image "
                    "for those samples. Before formal E1 training, audit bbox availability "
                    "and confirm the CelebA-Spoof release layout.",
                    RuntimeWarning,
                )
                self._bbox_fallback_warned = True

        if self.transform is not None:
            image = self.transform(image)

        return {
            "face": image,
            "label": torch.tensor(rec.label, dtype=torch.float32),
            "subject_id": rec.subject_id or "",
            "spoof_type": rec.spoof_type or "",
            "illumination": rec.illumination or "",
            "environment": rec.environment or "",
            "path": str(image_path),
            "image_rel": rec.image_rel,
            "bbox": bbox_used if bbox_used is not None else (),
        }


def split_train_dev_indices(
    records: Sequence[CelebASpoofRecord],
    dev_fraction: float,
    seed: int,
    group_aware: bool = True,
) -> Tuple[np.ndarray, np.ndarray, str]:
    labels = np.asarray([r.label for r in records], dtype=np.int64)
    indices = np.arange(len(records))

    if not 0.0 < dev_fraction < 1.0:
        raise ValueError("dev_fraction must be in (0, 1).")

    if group_aware:
        groups = np.asarray(
            [r.subject_id if r.subject_id is not None else "" for r in records],
            dtype=object,
        )
        valid_groups = np.all(groups != "")
        unique_groups = len(set(groups.tolist())) if valid_groups else 0

        if valid_groups and unique_groups >= 4:
            n_splits = max(2, int(round(1.0 / dev_fraction)))
            n_splits = min(n_splits, unique_groups)
            try:
                splitter = StratifiedGroupKFold(
                    n_splits=n_splits, shuffle=True, random_state=seed
                )
                train_idx, dev_idx = next(
                    splitter.split(indices, labels, groups=groups)
                )
                return train_idx, dev_idx, "stratified_group"
            except Exception as exc:
                warnings.warn(
                    f"Group-aware split failed ({exc}). Falling back to "
                    "stratified random split. This fallback must be reported "
                    "and should not be used as final protocol if subject IDs "
                    "can be recovered.",
                    RuntimeWarning,
                )
        else:
            warnings.warn(
                "Subject IDs are unavailable or insufficient for all records. "
                "Falling back to stratified random train/dev split. Audit the "
                "actual path layout before formal experiments to avoid subject leakage.",
                RuntimeWarning,
            )

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=dev_fraction, random_state=seed
    )
    train_idx, dev_idx = next(splitter.split(indices, labels))
    return train_idx, dev_idx, "stratified_random_fallback"


def build_balanced_sampler(labels: Sequence[int]) -> WeightedRandomSampler:
    labels = np.asarray(labels, dtype=np.int64)
    classes, counts = np.unique(labels, return_counts=True)
    if set(classes.tolist()) != {0, 1}:
        raise ValueError(
            f"Balanced sampler expects binary labels {{0,1}}, got {classes.tolist()}"
        )
    inv = {int(c): 1.0 / float(n) for c, n in zip(classes, counts)}
    weights = torch.as_tensor([inv[int(y)] for y in labels], dtype=torch.double)
    return WeightedRandomSampler(
        weights=weights, num_samples=len(weights), replacement=True
    )


def subset_records(
    records: Sequence[CelebASpoofRecord],
    indices: Sequence[int],
    max_samples: Optional[int],
    seed: int,
) -> List[CelebASpoofRecord]:
    selected = [records[int(i)] for i in indices]
    if max_samples is None or max_samples >= len(selected):
        return selected

    rng = random.Random(seed)
    by_class: Dict[int, List[CelebASpoofRecord]] = {0: [], 1: []}
    for rec in selected:
        by_class[rec.label].append(rec)

    # Preserve approximate class balance in debug subsets.
    target0 = max_samples // 2
    target1 = max_samples - target0
    rng.shuffle(by_class[0])
    rng.shuffle(by_class[1])
    out = by_class[0][:target0] + by_class[1][:target1]

    if len(out) < max_samples:
        remaining = [r for r in selected if r not in out]
        rng.shuffle(remaining)
        out += remaining[: max_samples - len(out)]

    rng.shuffle(out)
    return out
