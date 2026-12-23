from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from datasets.celeba_spoof_face_context_shuffle import CelebASpoofShuffledContextDataset
from engine.evaluator import save_subgroup_metrics
from engine.evaluator_face_context import collect_predictions_face_context
from metrics.fas_metrics import calculate_fas_metrics
from models.auth_face_context import FaceContextAuthModel
from scripts.evaluate_face_context import (
    check_model_parameters_finite,
    validate_test_bbox_cache,
    validate_test_labels,
    validate_test_predictions,
)
from utils.seed import set_seed


# ==========================================================
# Derangement
# ==========================================================


def build_derangement(n: int, seed: int):
    """
    Deterministic random permutation with zero fixed points.

        pi(i) != i

    This preserves the marginal Context distribution while
    destroying the correct sample-level correspondence.
    """

    if n < 2:
        raise ValueError("Derangement requires at least two samples.")

    rng = np.random.default_rng(seed)

    indices = np.arange(n, dtype=np.int64)

    for attempt in range(1, 10001):
        permutation = rng.permutation(n).astype(np.int64)

        if not np.any(permutation == indices):
            return (permutation, attempt)

    raise RuntimeError("Failed to generate a derangement after 10000 attempts.")


# ==========================================================
# Main
# ==========================================================


def main():

    parser = argparse.ArgumentParser(
        description=("E4 Shuffle Context diagnostic using the fixed E3 model.")
    )

    parser.add_argument("--root", type=str, required=True)

    parser.add_argument("--checkpoint", type=str, required=True)

    parser.add_argument("--bbox-cache-path", type=str, required=True)

    parser.add_argument("--output-dir", type=str, required=True)

    parser.add_argument("--batch-size", type=int, default=64)

    parser.add_argument("--num-workers", type=int, default=16)

    parser.add_argument("--prefetch-factor", type=int, default=4)

    parser.add_argument("--shuffle-seed", type=int, default=42)

    parser.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)

    bbox_cache_path = Path(args.bbox_cache_path)

    output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # ======================================================
    # Device
    # ======================================================

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("E4 Shuffle Context Official Test")
    print("=" * 70)

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("Checkpoint:", checkpoint_path)

    print("Shuffle seed:", args.shuffle_seed)

    print("Evaluation precision: FP32")

    print("Retraining: False")

    print("Threshold recalibration: False")

    # ======================================================
    # 1. Load E3 checkpoint
    # ======================================================

    print()
    print("[1/8] Loading fixed E3 checkpoint...")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    if checkpoint.get("experiment") != "E3_face_context_concat":
        raise RuntimeError("E4 requires an E3 direct-concat checkpoint.")

    if checkpoint.get("fusion") != "direct_concat":
        raise RuntimeError("E4 requires direct_concat E3.")

    checkpoint_args = checkpoint.get("args", {})

    epoch = int(checkpoint["epoch"])

    backbone = checkpoint.get(
        "backbone", checkpoint_args.get("backbone", "efficientformerv2_s0")
    )

    face_input_size = int(checkpoint.get("face_input_size", 224))

    context_input_size = int(checkpoint.get("context_input_size", 112))

    context_dim = int(checkpoint.get("context_dim", 128))

    hidden_dim = int(checkpoint.get("hidden_dim", 256))

    dropout = float(checkpoint.get("dropout", 0.2))

    crop_margin = float(checkpoint.get("crop_margin", 1.2))

    dev_threshold = float(checkpoint["dev_threshold"])

    model_seed = int(checkpoint.get("seed", 42))

    print("Checkpoint epoch:", epoch)

    print("Fusion: direct_concat")

    print("Fixed DEV threshold:", f"{dev_threshold:.6f}")

    print("Face input:", face_input_size)

    print("Context input:", context_input_size)

    set_seed(model_seed)

    # ======================================================
    # 2. Model
    # ======================================================

    print()
    print("[2/8] Building E3 model...")

    model = FaceContextAuthModel(
        backbone_name=(backbone),
        pretrained=False,
        context_dim=(context_dim),
        hidden_dim=(hidden_dim),
        dropout=(dropout),
    ).to(device)

    model.load_state_dict(checkpoint["model"], strict=True)

    model.eval()

    check_model_parameters_finite(model)

    face_mean, face_std = model.get_face_input_normalization()

    context_mean, context_std = model.get_context_input_normalization()

    # ======================================================
    # 3. BBox cache
    # ======================================================

    print()
    print("[3/8] Validating Test bbox cache...")

    expected_samples = 67170

    validate_test_bbox_cache(
        bbox_cache_path=(bbox_cache_path), expected_samples=(expected_samples)
    )

    # ======================================================
    # 4. Create shuffle mapping
    # ======================================================

    print()
    print("[4/8] Building deterministic Context derangement...")

    (context_map, attempts) = build_derangement(
        n=expected_samples, seed=args.shuffle_seed
    )

    fixed_points = int(np.sum(context_map == np.arange(expected_samples)))

    print("Derangement attempts:", attempts)

    print("Fixed points:", fixed_points)

    if fixed_points != 0:
        raise RuntimeError("E4 contains fixed points.")

    # ======================================================
    # Dataset
    # ======================================================

    test_dataset = CelebASpoofShuffledContextDataset(
        root=args.root,
        split="test",
        face_input_size=(face_input_size),
        context_input_size=(context_input_size),
        face_mean=face_mean,
        face_std=face_std,
        context_mean=(context_mean),
        context_std=(context_std),
        train=False,
        crop_margin=(crop_margin),
        bbox_reference_size=224,
        bbox_cache_path=str(bbox_cache_path),
        context_index_map=(context_map),
    )

    if len(test_dataset) != expected_samples:
        raise RuntimeError("Unexpected Test dataset size.")

    # ======================================================
    # Save exact shuffle mapping
    # ======================================================

    mapping_rows = []

    same_label_count = 0
    same_subject_count = 0

    for face_index in range(expected_samples):
        context_index = int(context_map[face_index])

        face_record = test_dataset.records[face_index]

        context_record = test_dataset.records[context_index]

        same_label = int(face_record["label"]) == int(context_record["label"])

        same_subject = str(face_record["subject_id"]) == str(
            context_record["subject_id"]
        )

        same_label_count += int(same_label)

        same_subject_count += int(same_subject)

        mapping_rows.append(
            {
                "face_dataset_index": (face_index),
                "face_original_index": int(test_dataset.record_indices[face_index]),
                "face_path": (face_record["path"]),
                "face_label": int(face_record["label"]),
                "face_subject_id": (face_record["subject_id"]),
                "context_dataset_index": (context_index),
                "context_original_index": int(
                    test_dataset.record_indices[context_index]
                ),
                "context_path": (context_record["path"]),
                "context_label": int(context_record["label"]),
                "context_subject_id": (context_record["subject_id"]),
                "same_label": (same_label),
                "same_subject": (same_subject),
            }
        )

    mapping_df = pd.DataFrame(mapping_rows)

    mapping_path = output_dir / "context_shuffle_mapping.csv"

    mapping_df.to_csv(mapping_path, index=False)

    print("Mapping saved:", mapping_path)

    print(
        "Same-label Context pairs:",
        f"{same_label_count}/"
        f"{expected_samples} "
        f"({same_label_count / expected_samples:.4%})",
    )

    print(
        "Same-subject Context pairs:",
        f"{same_subject_count}/"
        f"{expected_samples} "
        f"({same_subject_count / expected_samples:.4%})",
    )

    # ======================================================
    # DataLoader
    # ======================================================

    loader_kwargs = {
        "batch_size": (args.batch_size),
        "shuffle": False,
        "num_workers": (args.num_workers),
        "pin_memory": (device.type == "cuda"),
        "persistent_workers": (args.num_workers > 0),
        "drop_last": False,
    }

    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor

    test_loader = DataLoader(test_dataset, **loader_kwargs)

    print("Test batches:", len(test_loader))

    # ======================================================
    # Dry run
    # ======================================================

    if args.dry_run:
        print()
        print("[DRY RUN] Loading one shuffled E4 batch...")

        batch = next(iter(test_loader))

        face = batch["face_image"].to(device, non_blocking=True)

        context = batch["context_image"].to(device, non_blocking=True)

        print("Face:", tuple(face.shape))

        print("Context:", tuple(context.shape))

        print("Face indices:", batch["original_index"][:5].tolist())

        print(
            "Context source indices:",
            batch["context_source_original_index"][:5].tolist(),
        )

        model.eval()

        with torch.no_grad():
            output = model(face=face, context=context)

        print("Logit:", tuple(output["logit"].shape))

        print("Logit finite:", bool(torch.isfinite(output["logit"]).all()))

        print()
        print("E4 SHUFFLE CONTEXT DRY RUN PASSED")

        return

    # ======================================================
    # 5. E4 FP32 inference
    # ======================================================

    print()
    print("[5/8] Running E4 FP32 inference...")

    predictions = collect_predictions_face_context(
        model=model, dataloader=(test_loader), device=device, amp=False
    )

    if len(predictions) != expected_samples:
        raise RuntimeError("Prediction count mismatch.")

    scores = validate_test_predictions(
        predictions=(predictions), output_dir=(output_dir)
    )

    labels = predictions["label"].to_numpy(dtype=np.int64)

    (num_live, num_spoof) = validate_test_labels(labels)

    # Attach shuffle metadata to predictions.
    if not np.array_equal(
        predictions["original_index"].to_numpy(dtype=np.int64),
        mapping_df["face_original_index"].to_numpy(dtype=np.int64),
    ):
        raise RuntimeError("Prediction/mapping order mismatch.")

    predictions["context_source_original_index"] = mapping_df[
        "context_original_index"
    ].to_numpy()

    predictions["context_source_path"] = mapping_df["context_path"].to_numpy()

    predictions["context_source_label"] = mapping_df["context_label"].to_numpy()

    predictions["context_same_label"] = mapping_df["same_label"].to_numpy()

    predictions["context_same_subject"] = mapping_df["same_subject"].to_numpy()

    # ======================================================
    # 6. Save predictions
    # ======================================================

    print()
    print("[6/8] Saving E4 predictions...")

    predictions_path = output_dir / "test_predictions.csv"

    predictions.to_csv(predictions_path, index=False)

    # ======================================================
    # 7. Metrics
    # ======================================================

    print()
    print("[7/8] Calculating metrics with FIXED E3 DEV threshold...")

    metrics = calculate_fas_metrics(
        labels=labels, scores=scores, threshold=(dev_threshold)
    )

    results = {
        "experiment": ("E4_shuffle_context"),
        "base_model": ("E3_face_context_concat"),
        "retrained": False,
        "fusion": ("direct_concat"),
        "context_correspondence": ("shuffled_derangement"),
        "shuffle_seed": (args.shuffle_seed),
        "derangement_attempts": (attempts),
        "fixed_points": (fixed_points),
        "same_label_context_pairs": (same_label_count),
        "same_label_context_rate": (same_label_count / expected_samples),
        "same_subject_context_pairs": (same_subject_count),
        "same_subject_context_rate": (same_subject_count / expected_samples),
        "dataset": ("CelebA-Spoof Official Test"),
        "num_samples": (expected_samples),
        "num_live": (num_live),
        "num_spoof": (num_spoof),
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch": (epoch),
        "evaluation_precision": ("FP32"),
        "threshold_source": ("E3 DEV checkpoint"),
        "fixed_dev_threshold": (dev_threshold),
        "test_threshold_optimized": (False),
        "metrics": {
            key: (
                float(value)
                if isinstance(value, (int, float, np.integer, np.floating))
                else value
            )
            for key, value in metrics.items()
        },
    }

    metrics_path = output_dir / "test_metrics.json"

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # ======================================================
    # 8. Subgroups
    # ======================================================

    print()
    print("[8/8] Saving subgroup metrics...")

    subgroup_dir = output_dir / "subgroups"

    save_subgroup_metrics(
        predictions=(predictions),
        threshold=(dev_threshold),
        output_dir=str(subgroup_dir),
    )

    # ======================================================
    # Final
    # ======================================================

    print()
    print("=" * 70)
    print("E4 SHUFFLE CONTEXT EVALUATION FINISHED")
    print("=" * 70)

    print("Base checkpoint epoch:", epoch)

    print("Context shuffle seed:", args.shuffle_seed)

    print("Fixed points:", fixed_points)

    print("Fixed DEV threshold:", f"{dev_threshold:.6f}")

    print()

    print("AUC:", f"{metrics['auc']:.6f}")

    print("EER:", f"{metrics['eer']:.6f}")

    print("Accuracy:", f"{metrics['accuracy']:.6f}")

    print("APCER:", f"{metrics['apcer']:.6f}")

    print("BPCER:", f"{metrics['bpcer']:.6f}")

    print("ACER:", f"{metrics['acer']:.6f}")

    print()
    print("Retraining: NO")

    print("Threshold recalibration: NO")

    print("Correct Face/Context matching: DESTROYED")

    print("Mapping:", mapping_path.resolve())

    print("Predictions:", predictions_path.resolve())

    print("Metrics:", metrics_path.resolve())

    print("=" * 70)


if __name__ == "__main__":
    main()
