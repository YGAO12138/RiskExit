from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from datasets.celeba_spoof import CelebASpoofDataset


def format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))

    hours = seconds // 3600

    minutes = (seconds % 3600) // 60

    secs = seconds % 60

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    return f"{minutes:02d}:{secs:02d}"


def read_one_bbox(
    dataset: CelebASpoofDataset, index: int
) -> Tuple[int, Optional[np.ndarray], Optional[Dict[str, Any]]]:
    """
    Read and validate one bbox.

    Returns:
        index,
        bbox_values or None,
        invalid_record or None
    """

    record = dataset.records[index]

    image_path = dataset._resolve_image_path(record["path"])

    reason = None
    bbox = None

    # Read bbox
    try:
        bbox = dataset._get_bbox(record, image_path)

    except Exception as exc:
        reason = f"bbox_read_error: {type(exc).__name__}: {exc}"

    # Missing / unparsable
    if reason is None and bbox is None:
        reason = "missing_or_unparsable_bbox"

    # Length
    if reason is None and len(bbox) < 4:
        reason = "bbox_has_fewer_than_4_values"

    # Convert to float32
    bbox_values = None

    if reason is None:
        try:
            bbox_values = np.asarray(bbox[:4], dtype=np.float32)

        except Exception as exc:
            reason = f"bbox_conversion_error: {type(exc).__name__}: {exc}"

    # Shape
    if reason is None and bbox_values.shape != (4,):
        reason = f"bbox_invalid_shape: {bbox_values.shape}"

    # Finite
    if reason is None and not np.isfinite(bbox_values).all():
        reason = "bbox_contains_non_finite_values"

    # Positive width / height
    if reason is None and (bbox_values[2] <= 0 or bbox_values[3] <= 0):
        reason = "bbox_has_non_positive_width_or_height"

    # Valid
    if reason is None:
        return (index, bbox_values, None)

    # Invalid report
    invalid_record = {
        "index": int(index),
        "path": str(record["path"]),
        "label": int(record["label"]),
        "subject_id": str(record["subject_id"]),
        "reason": reason,
    }

    return (index, None, invalid_record)


def build_bbox_cache(
    root: str, split: str, output: Path, workers: int = 8, progress_interval: int = 5000
) -> CelebASpoofDataset:
    """Recovered parallel cache builder, callable from the split preparation CLI."""
    if workers < 1:
        raise ValueError("--workers must be >= 1")

    if progress_interval < 1:
        raise ValueError("--progress-interval must be >= 1")

    output_path = Path(output)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    invalid_path = output_path.parent / (output_path.stem + "_invalid.json")

    print("=" * 70, flush=True)

    print("CelebA-Spoof Parallel BBox Cache Builder", flush=True)

    print("=" * 70, flush=True)

    print(f"Split: {split}", flush=True)

    print(f"Workers: {workers}", flush=True)

    print(f"Progress interval: {progress_interval:,}", flush=True)

    print(f"Output: {output_path}", flush=True)

    print(f"Invalid report: {invalid_path}", flush=True)

    print(flush=True)

    # Load annotation
    #
    # IMPORTANT:
    # No bbox cache is loaded here.
    # We are constructing it from the original data.
    print("[1/3] Loading annotations...", flush=True)

    annotation_start = time.perf_counter()

    dataset = CelebASpoofDataset(
        root=root,
        split=split,
        transform=None,
        crop_margin=1.2,
        bbox_reference_size=224,
        bbox_cache_path=None,
    )

    total = len(dataset.records)

    annotation_elapsed = time.perf_counter() - annotation_start

    print(
        f"Annotations loaded: {total:,} records in {annotation_elapsed:.2f}s",
        flush=True,
    )

    # Allocate cache
    #
    # Invalid entries stay NaN.
    # Index alignment with original annotation is preserved.
    bbox_array = np.full((total, 4), np.nan, dtype=np.float32)

    invalid_records = []

    # Parallel bbox scan
    print(flush=True)

    print("[2/3] Reading bbox files...", flush=True)

    scan_start = time.perf_counter()

    processed = 0

    # We process bounded chunks instead of submitting
    # all ~500k tasks at once.
    #
    # This avoids storing hundreds of thousands of Future
    # objects in memory.
    chunk_size = max(progress_interval, workers * 128)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        chunk_start = 0

        while chunk_start < total:
            chunk_end = min(chunk_start + chunk_size, total)

            indices = range(chunk_start, chunk_end)

            # executor.map preserves input order.
            results = executor.map(lambda idx: read_one_bbox(dataset, idx), indices)

            for index, bbox_values, invalid_record in results:
                if bbox_values is not None:
                    bbox_array[index] = bbox_values

                if invalid_record is not None:
                    invalid_records.append(invalid_record)

                processed += 1

            elapsed = time.perf_counter() - scan_start

            rate = processed / elapsed if elapsed > 0 else 0.0

            remaining = total - processed

            eta = remaining / rate if rate > 0 else 0.0

            percent = 100.0 * processed / total

            print(
                f"Scanned "
                f"{processed:,}/"
                f"{total:,} "
                f"({percent:6.2f}%) "
                f"| {rate:,.1f} bbox/s "
                f"| invalid="
                f"{len(invalid_records):,} "
                f"| elapsed="
                f"{format_seconds(elapsed)} "
                f"| ETA="
                f"{format_seconds(eta)}",
                flush=True,
            )

            chunk_start = chunk_end

    scan_elapsed = time.perf_counter() - scan_start

    # Validation
    print(flush=True)

    print("[3/3] Validating and saving...", flush=True)

    invalid_mask = ~np.isfinite(bbox_array).all(axis=1)

    detected_invalid = int(invalid_mask.sum())

    if detected_invalid != len(invalid_records):
        raise RuntimeError(
            "Invalid-record accounting "
            "mismatch: "
            f"{detected_invalid} vs "
            f"{len(invalid_records)}"
        )

    valid_mask = ~invalid_mask

    if valid_mask.any():
        valid_bbox = bbox_array[valid_mask]

        if not np.isfinite(valid_bbox).all():
            raise RuntimeError("Valid bbox entries contain non-finite values.")

        if np.any(valid_bbox[:, 2:] <= 0):
            raise RuntimeError(
                "Valid bbox entries contain non-positive width / height."
            )

    # Save NPY cache
    np.save(output_path, bbox_array)

    # Sort invalid records by original index
    invalid_records.sort(key=lambda item: item["index"])

    # Save invalid report
    invalid_report = {
        "split": split,
        "total_records": int(total),
        "valid_records": int(total - len(invalid_records)),
        "invalid_records": int(len(invalid_records)),
        "records": (invalid_records),
    }

    with invalid_path.open("w", encoding="utf-8") as f:
        json.dump(invalid_report, f, ensure_ascii=False, indent=2)

    size_mb = output_path.stat().st_size / (1024**2)

    total_elapsed = annotation_elapsed + scan_elapsed

    # Summary
    print(flush=True)

    print("=" * 70, flush=True)

    print("BBox cache build finished.", flush=True)

    print("=" * 70, flush=True)

    print(f"Split: {split}", flush=True)

    print(f"Workers: {workers}", flush=True)

    print(f"Total records: {total:,}", flush=True)

    print(f"Valid bbox: {total - len(invalid_records):,}", flush=True)

    print(f"Invalid bbox: {len(invalid_records):,}", flush=True)

    print(f"Cache shape: {bbox_array.shape}", flush=True)

    print(f"Cache dtype: {bbox_array.dtype}", flush=True)

    print(f"Cache size: {size_mb:.2f} MB", flush=True)

    print(f"BBox scan time: {format_seconds(scan_elapsed)}", flush=True)

    print(f"Approx total time: {format_seconds(total_elapsed)}", flush=True)

    print(f"Cache path: {output_path.resolve()}", flush=True)

    print(f"Invalid report: {invalid_path.resolve()}", flush=True)

    if invalid_records:
        print(flush=True)

        print("Invalid samples:", flush=True)

        for item in invalid_records[:20]:
            print(
                f"  index={item['index']} path={item['path']} reason={item['reason']}",
                flush=True,
            )

        if len(invalid_records) > 20:
            print(f"  ... {len(invalid_records) - 20} more", flush=True)

    print("=" * 70, flush=True)

    return dataset
