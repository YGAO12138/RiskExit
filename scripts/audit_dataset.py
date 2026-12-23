from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from datasets.phase1 import (
    load_celeba_spoof_records,
    resolve_image_path,
    _read_sidecar_bbox,
)


def top_counts(values, n=20):
    counter = collections.Counter(v for v in values if v not in (None, ""))
    return counter.most_common(n)


def audit_split(root: Path, split: str, annotation, sample_size: int, seed: int):
    records, ann_path = load_celeba_spoof_records(
        root=root, split=split, annotation=annotation
    )

    print("\n" + "=" * 80)
    print(f"Split: {split}")
    print(f"Annotation: {ann_path}")
    print(f"Records: {len(records):,}")

    label_counts = collections.Counter(r.label for r in records)
    print(f"Label counts (0=Live, 1=Spoof): {dict(label_counts)}")

    subject_ids = [r.subject_id for r in records if r.subject_id]
    print(f"Records with inferred/explicit subject_id: {len(subject_ids):,}")
    print(f"Unique known subject_id: {len(set(subject_ids)):,}")

    print("Top spoof_type:", top_counts([r.spoof_type for r in records]))
    print("Top illumination:", top_counts([r.illumination for r in records]))
    print("Top environment:", top_counts([r.environment for r in records]))

    rng = random.Random(seed)
    sample = rng.sample(records, min(sample_size, len(records)))

    missing_images = 0
    annotation_bbox = 0
    sidecar_bbox = 0
    bbox_examples = []
    path_examples = []

    for rec in sample:
        path = resolve_image_path(root, rec.image_rel)
        if not path.is_file():
            missing_images += 1
            if len(path_examples) < 10:
                path_examples.append((rec.image_rel, str(path)))
            continue

        if rec.bbox is not None:
            annotation_bbox += 1
            if len(bbox_examples) < 10:
                bbox_examples.append(("annotation", rec.image_rel, rec.bbox))
        else:
            bb = _read_sidecar_bbox(path)
            if bb is not None:
                sidecar_bbox += 1
                if len(bbox_examples) < 10:
                    bbox_examples.append(("sidecar", rec.image_rel, bb))

    print(f"\nRandom file audit: {len(sample)} samples")
    print(f"Missing images: {missing_images}")
    print(f"Annotation bbox available: {annotation_bbox}")
    print(f"Sidecar bbox available: {sidecar_bbox}")

    if path_examples:
        print("\nMissing path examples:")
        for rel, resolved in path_examples:
            print(f"  annotation={rel}")
            print(f"  resolved={resolved}")

    if bbox_examples:
        print("\nBBox examples (DO NOT assume format until visually checked):")
        for source, rel, bbox in bbox_examples:
            print(f"  {source:10s} {bbox}  {rel}")

    return {
        "split": split,
        "annotation": str(ann_path),
        "num_records": len(records),
        "label_counts": {str(k): int(v) for k, v in label_counts.items()},
        "known_subject_records": len(subject_ids),
        "unique_known_subjects": len(set(subject_ids)),
        "sample_size": len(sample),
        "missing_images": missing_images,
        "annotation_bbox": annotation_bbox,
        "sidecar_bbox": sidecar_bbox,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--annotation", default=None)
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    result = audit_split(
        root=root,
        split=args.split,
        annotation=args.annotation,
        sample_size=args.sample_size,
        seed=args.seed,
    )

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nSaved audit summary to: {out}")


if __name__ == "__main__":
    main()
