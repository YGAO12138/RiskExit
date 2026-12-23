from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from torch.utils.data import DataLoader, Subset

from datasets.celeba_spoof_multiscale_context import CelebASpoofMultiScaleContextDataset

from engine.evaluator import save_subgroup_metrics

from engine.evaluator_multistage_context import (
    collect_predictions_multistage_context,
    make_stage_prediction_frame,
)

from engine.trainer_multistage_context import train_one_epoch_multistage_context

from losses.auth_loss import build_auth_loss

from models.auth_multistage_context import MultiStageContextAuthModel

from engine.multistage_protocol import (
    oof_provenance,
    build_balanced_sampler,
    build_warmup_cosine_scheduler,
    check_model_parameters_finite,
    check_train_metrics_finite,
    describe_split,
    find_best_acer_threshold,
    load_invalid_bbox_indices,
    validate_bbox_cache,
    validate_dev_predictions,
)

from utils.plotting import plot_e1_history

from utils.seed import set_seed


# ==========================================================
# Optimizer
# ==========================================================


def build_optimizer(model, lr_backbone: float, lr_head: float, weight_decay: float):
    """
    Multi-stage optimizer.

    Learning-rate policy:

        pretrained Face backbone
            -> lr_backbone

        fresh Context encoder
            -> lr_head

        fresh Stage2/3/4 Auth Heads
            -> lr_head
    """

    head_parameters = (
        list(model.stage2_auth_head.parameters())
        + list(model.stage3_auth_head.parameters())
        + list(model.stage4_auth_head.parameters())
    )

    return torch.optim.AdamW(
        [
            {
                "params": (model.backbone.parameters()),
                "lr": lr_backbone,
                "name": "backbone",
            },
            {
                "params": (model.context_encoder.parameters()),
                "lr": lr_head,
                "name": "context_encoder",
            },
            {"params": head_parameters, "lr": lr_head, "name": "stage_auth_heads"},
        ],
        weight_decay=weight_decay,
    )


# ==========================================================
# OOF split integrity
# ==========================================================


def validate_oof_split(
    *,
    train_indices,
    heldout_indices,
    dev_indices,
    valid_original_train_indices,
    invalid_indices,
    total_records: int,
):
    """
    Validate the fold-specific OOF partition.

    Requirements:
        - temporary Train and held-out are disjoint;
        - their union exactly equals valid original Train;
        - DEV is disjoint from both;
        - invalid bbox samples appear nowhere;
        - all indices lie inside the Official Train annotation.
    """

    arrays = {
        "temporary_train": np.asarray(train_indices, dtype=np.int64),
        "heldout": np.asarray(heldout_indices, dtype=np.int64),
        "dev": np.asarray(dev_indices, dtype=np.int64),
        "valid_original_train": np.asarray(
            valid_original_train_indices, dtype=np.int64
        ),
    }

    for name, values in arrays.items():
        if values.ndim != 1:
            raise RuntimeError(f"{name} indices must be 1-D, got {values.shape}.")

        if len(values) != len(np.unique(values)):
            raise RuntimeError(f"{name} contains duplicate indices.")

        if len(values) > 0:
            if values.min() < 0 or values.max() >= total_records:
                raise RuntimeError(f"{name} contains out-of-range indices.")

    train_indices = arrays["temporary_train"]
    heldout_indices = arrays["heldout"]
    dev_indices = arrays["dev"]
    valid_original_train_indices = arrays["valid_original_train"]

    if np.intersect1d(train_indices, heldout_indices).size != 0:
        raise RuntimeError("Temporary Train and held-out samples overlap.")

    if np.intersect1d(train_indices, dev_indices).size != 0:
        raise RuntimeError("Temporary Train and DEV samples overlap.")

    if np.intersect1d(heldout_indices, dev_indices).size != 0:
        raise RuntimeError("Held-out and DEV samples overlap.")

    train_holdout_union = np.sort(np.concatenate([train_indices, heldout_indices]))

    if not np.array_equal(train_holdout_union, np.sort(valid_original_train_indices)):
        raise RuntimeError(
            "Temporary Train + held-out does not exactly equal valid original Train."
        )

    invalid_indices = np.asarray(invalid_indices, dtype=np.int64)

    for name in ["temporary_train", "heldout", "dev"]:
        if np.intersect1d(arrays[name], invalid_indices).size != 0:
            raise RuntimeError(f"Invalid bbox sample found in {name}.")

    print("[OOF] Sample-level partition integrity verified.")


# ==========================================================
# Extra train-metric validation
# ==========================================================


def validate_multistage_train_metrics(train_metrics, epoch: int):
    """
    Validate every stage-specific training quantity.
    """

    required = [
        "total_loss",
        "stage2_loss",
        "stage3_loss",
        "stage4_loss",
        "stage2_accuracy_at_0.5",
        "stage3_accuracy_at_0.5",
        "stage4_accuracy_at_0.5",
    ]

    for key in required:
        if key not in train_metrics:
            raise KeyError(f"Missing training metric: {key}")

        value = float(train_metrics[key])

        if not np.isfinite(value):
            raise RuntimeError(
                "Non-finite multi-stage "
                f"training metric at epoch "
                f"{epoch}: "
                f"{key}={value}"
            )


# ==========================================================
# DEV evaluation
# ==========================================================


def evaluate_dev_all_stages(
    *, model, dataloader, device, output_dir: Path, epoch: int, threshold_steps: int
):
    """
    ONE FP32 forward through the full Dev set.

    Then evaluate:

        Stage2
        Stage3
        Stage4

    separately.
    """

    combined_predictions = collect_predictions_multistage_context(
        model=model, dataloader=dataloader, device=device, amp=False
    )

    results = {}

    for stage in ["stage2", "stage3", "stage4"]:
        stage_output_dir = output_dir / f"dev_{stage}"

        stage_output_dir.mkdir(parents=True, exist_ok=True)

        stage_predictions = make_stage_prediction_frame(
            predictions=(combined_predictions), stage=stage
        )

        labels = stage_predictions["label"].to_numpy(dtype=np.int64)

        scores = validate_dev_predictions(
            dev_predictions=(stage_predictions),
            output_dir=(stage_output_dir),
            epoch=epoch,
        )

        (threshold, metrics) = find_best_acer_threshold(
            labels=labels, scores=scores, num_steps=(threshold_steps)
        )

        results[stage] = {
            "threshold": float(threshold),
            "metrics": {key: float(value) for (key, value) in metrics.items()},
        }

    return (combined_predictions, results)


# ==========================================================
# Checkpoint
# ==========================================================


def build_checkpoint(
    *,
    epoch,
    model,
    optimizer,
    scheduler,
    scaler,
    args,
    split_path,
    provenance,
    train_metrics=None,
    dev_results=None,
    history=None,
):
    """
    Save enough protocol information to reconstruct the
    experiment exactly.
    """

    checkpoint = {
        "experiment": ("oof_temporary_b"),
        **provenance,
        "architecture": (
            "Stage2=Face+ContextLow, Stage3=Face+ContextLow, Stage4=Face+ContextHigh"
        ),
        "epoch": int(epoch),
        "model": (model.state_dict()),
        "optimizer": (optimizer.state_dict()),
        "scheduler": (scheduler.state_dict()),
        "scaler": (scaler.state_dict()),
        "backbone": (args.backbone),
        "face_input_size": (args.face_input_size),
        "context_low_input_size": (args.context_low_input_size),
        "context_high_input_size": (args.context_high_input_size),
        "context_dim": (args.context_dim),
        "hidden_dim": (args.hidden_dim),
        "dropout": (args.dropout),
        "crop_margin": (args.crop_margin),
        # --------------------------------------------------
        # Multi-stage objective
        # --------------------------------------------------
        "stage2_loss_weight": (args.stage2_loss_weight),
        "stage3_loss_weight": (args.stage3_loss_weight),
        "stage4_loss_weight": (args.stage4_loss_weight),
        "loss_formula": ("w2*BCE(stage2) + w3*BCE(stage3) + w4*BCE(stage4)"),
        "context_encoder_shared": (True),
        "stage2_context": ("low"),
        "stage3_context": ("low"),
        "stage4_context": ("high"),
        "fusion": ("direct_concat"),
        "router": (False),
        "gate": (False),
        "lora": (False),
        "early_exit_enabled": (False),
        "early_exit_heads_present": (True),
        "final_system_output": ("stage4"),
        "checkpoint_selection": (
            "higher Stage4 full-Dev AUC; tie lower Stage4 full-Dev EER"
        ),
        "face_imagenet_pretrained": (not args.no_pretrained),
        "context_fresh_initialization": (True),
        "seed": (args.seed),
        "split_path": str(split_path),
        "args": vars(args),
    }

    if train_metrics is not None:
        checkpoint["train_metrics"] = train_metrics

    if dev_results is not None:
        checkpoint["dev_results"] = dev_results

        checkpoint["dev_threshold"] = float(dev_results["stage4"]["threshold"])

        checkpoint["dev_metrics"] = dev_results["stage4"]["metrics"]

    if history is not None:
        checkpoint["history"] = history

    return checkpoint


# ==========================================================
# Main
# ==========================================================


def main():

    parser = argparse.ArgumentParser(
        description=(
            "OOF temporary-B training with the Final-B recipe. "
            "Uses fold-specific subject-disjoint Train indices, "
            "fixed original valid DEV, original preprocessing, "
            "and Stage2/3/4 Context = 112/112/224."
        )
    )

    # ======================================================
    # Dataset / split
    # ======================================================

    parser.add_argument("--root", type=str, required=True)

    parser.add_argument("--oof-folds-path", type=str, default="outputs/splits/oof.npz")

    parser.add_argument(
        "--fold-id",
        type=int,
        required=True,
        help=(
            "Held-out OOF fold ID. The corresponding "
            "fold{ID}_train_idx / fold{ID}_holdout_idx keys "
            "must exist in --oof-folds-path."
        ),
    )

    parser.add_argument(
        "--bbox-cache-path",
        type=str,
        default=("outputs/bbox_cache/celeba_spoof_train_bbox.npy"),
    )

    parser.add_argument(
        "--invalid-bbox-report",
        type=str,
        default=("outputs/bbox_cache/celeba_spoof_train_bbox_invalid.json"),
    )

    # ======================================================
    # Architecture
    # ======================================================

    parser.add_argument("--backbone", type=str, default=("efficientformerv2_s0"))

    parser.add_argument("--face-input-size", type=int, default=224)

    parser.add_argument("--context-low-input-size", type=int, default=112)

    parser.add_argument("--context-high-input-size", type=int, default=224)

    parser.add_argument("--context-dim", type=int, default=128)

    parser.add_argument("--hidden-dim", type=int, default=256)

    parser.add_argument("--dropout", type=float, default=0.2)

    parser.add_argument("--crop-margin", type=float, default=1.2)

    # ======================================================
    # Multi-stage loss
    #
    # Final-B deep supervision:
    #
    #     L = 0.25 L2 + 0.25 L3 + 0.50 L4
    # ======================================================

    parser.add_argument("--stage2-loss-weight", type=float, default=0.25)

    parser.add_argument("--stage3-loss-weight", type=float, default=0.25)

    parser.add_argument("--stage4-loss-weight", type=float, default=0.50)

    # ======================================================
    # Training
    # ======================================================

    parser.add_argument("--epochs", type=int, default=20)

    parser.add_argument("--warmup-epochs", type=int, default=2)

    parser.add_argument("--batch-size", type=int, default=64)

    parser.add_argument("--num-workers", type=int, default=16)

    parser.add_argument("--prefetch-factor", type=int, default=4)

    parser.add_argument("--lr-backbone", type=float, default=1e-4)

    parser.add_argument("--lr-head", type=float, default=1e-3)

    parser.add_argument("--weight-decay", type=float, default=1e-4)

    parser.add_argument("--grad-clip", type=float, default=5.0)

    parser.add_argument("--threshold-steps", type=int, default=1001)

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--output-dir", type=str, default=None)

    parser.add_argument("--dry-run", action="store_true")

    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Use random initialization instead of downloading ImageNet weights.",
    )
    args = parser.parse_args()

    # ======================================================
    # Argument validation
    # ======================================================

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")

    if args.num_workers < 0:
        raise ValueError("--num-workers must be >= 0")

    if args.prefetch_factor < 1:
        raise ValueError("--prefetch-factor must be >= 1")

    if args.face_input_size < 1:
        raise ValueError("--face-input-size must be >= 1")

    if args.context_low_input_size < 1:
        raise ValueError("--context-low-input-size must be >= 1")

    if args.context_high_input_size < 1:
        raise ValueError("--context-high-input-size must be >= 1")

    if args.context_dim < 1:
        raise ValueError("--context-dim must be >= 1")

    # ------------------------------------------------------
    # Loss weights
    # ------------------------------------------------------

    loss_weights = [
        args.stage2_loss_weight,
        args.stage3_loss_weight,
        args.stage4_loss_weight,
    ]

    if any(weight < 0.0 for weight in loss_weights):
        raise ValueError("Stage loss weights must be non-negative.")

    if abs(sum(loss_weights) - 1.0) > 1e-8:
        raise ValueError("Stage loss weights must sum to 1.0.")

    # ======================================================
    # OOF fold file
    # ======================================================

    split_path = Path(args.oof_folds_path)

    if not split_path.exists():
        raise FileNotFoundError(f"OOF fold file not found:\n{split_path}")

    set_seed(args.seed)

    # ======================================================
    # Device
    # ======================================================

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_amp = device.type == "cuda"

    # ======================================================
    # Output
    # ======================================================

    if args.output_dir is None:
        output_dir = Path(f"outputs/oof_gate_B_seed42/temporary_b/fold{args.fold_id}")
    else:
        output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = output_dir / "checkpoints"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    bbox_cache_path = Path(args.bbox_cache_path)

    invalid_bbox_report = Path(args.invalid_bbox_report)

    with (output_dir / "args.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    # ======================================================
    # Experiment description
    # ======================================================

    print("=" * 76)

    print("OOF TEMPORARY B - FINAL-B RECIPE")

    print("=" * 76)

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("Backbone:", args.backbone)

    print("Face input:", args.face_input_size)

    print("Context Low input:", args.context_low_input_size)

    print("Context High input:", args.context_high_input_size)

    print("Context dim:", args.context_dim)

    print("Stage2 Context: LOW")

    print("Stage3 Context: LOW")

    print("Stage4 Context: HIGH")

    print("Context encoder shared: True")

    print("Fusion: DIRECT CONCAT")

    print("Router: False")

    print("Gate: False")

    print("LoRA: False")

    print("Early Exit active: False")

    print("Stage2/3 Early Exit heads present: True")

    print(
        "Loss weights:",
        (args.stage2_loss_weight, args.stage3_loss_weight, args.stage4_loss_weight),
    )

    print("Train AMP:", use_amp)

    print("DEV AMP:", False)

    print("Seed:", args.seed)

    print("OOF fold:", args.fold_id)

    print("OOF folds path:", split_path)

    # ======================================================
    # Model
    # ======================================================

    model = MultiStageContextAuthModel(
        backbone_name=(args.backbone),
        pretrained=not args.no_pretrained,
        context_dim=(args.context_dim),
        hidden_dim=(args.hidden_dim),
        dropout=(args.dropout),
    ).to(device)

    total_params = sum(parameter.numel() for parameter in model.parameters())

    trainable_params = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )

    print()

    print("Stage channels:", model.backbone.stage_channels)

    print("Stage2 Face dim:", model.stage2_dim)

    print("Stage3 Face dim:", model.stage3_dim)

    print("Stage4 Face dim:", model.stage4_dim)

    print("Stage2 fused dim:", model.stage2_fused_dim)

    print("Stage3 fused dim:", model.stage3_fused_dim)

    print("Stage4 fused dim:", model.stage4_fused_dim)

    print("Total parameters:", f"{total_params:,}")

    print("Trainable parameters:", f"{trainable_params:,}")

    # ======================================================
    # Normalization
    # ======================================================

    (face_mean, face_std) = model.get_face_input_normalization()

    (context_mean, context_std) = model.get_context_input_normalization()

    # ======================================================
    # Datasets
    # ======================================================

    train_dataset_full = CelebASpoofMultiScaleContextDataset(
        root=args.root,
        split="train",
        face_input_size=(args.face_input_size),
        context_low_input_size=(args.context_low_input_size),
        context_high_input_size=(args.context_high_input_size),
        face_mean=(face_mean),
        face_std=(face_std),
        context_mean=(context_mean),
        context_std=(context_std),
        train=True,
        crop_margin=(args.crop_margin),
        bbox_reference_size=224,
        bbox_cache_path=str(bbox_cache_path),
    )

    dev_dataset_full = CelebASpoofMultiScaleContextDataset(
        root=args.root,
        split="train",
        face_input_size=(args.face_input_size),
        context_low_input_size=(args.context_low_input_size),
        context_high_input_size=(args.context_high_input_size),
        face_mean=(face_mean),
        face_std=(face_std),
        context_mean=(context_mean),
        context_std=(context_std),
        train=False,
        crop_margin=(args.crop_margin),
        bbox_reference_size=224,
        bbox_cache_path=str(bbox_cache_path),
    )

    records = train_dataset_full.records

    total_records = len(records)

    print()

    print("Official Train records:", total_records)

    # ======================================================
    # BBox validation
    # ======================================================

    invalid_indices = load_invalid_bbox_indices(
        invalid_report_path=(invalid_bbox_report), total_records=(total_records)
    )

    validate_bbox_cache(
        bbox_cache_path=(bbox_cache_path),
        invalid_indices=(invalid_indices),
        total_records=(total_records),
    )

    print("[BBox] Invalid original indices:", invalid_indices.tolist())

    # ======================================================
    # Load prepared OOF indices
    # ======================================================

    oof = np.load(split_path)

    train_key = f"fold{args.fold_id}_train_idx"

    heldout_key = f"fold{args.fold_id}_holdout_idx"

    required_keys = {
        train_key,
        heldout_key,
        "valid_original_train_idx",
        "valid_original_dev_idx",
    }

    missing_keys = required_keys - set(oof.files)

    if missing_keys:
        raise RuntimeError(f"OOF fold NPZ missing keys: {sorted(missing_keys)}")

    train_indices = np.asarray(oof[train_key], dtype=np.int64)

    heldout_indices = np.asarray(oof[heldout_key], dtype=np.int64)

    valid_original_train_indices = np.asarray(
        oof["valid_original_train_idx"], dtype=np.int64
    )

    dev_indices = np.asarray(oof["valid_original_dev_idx"], dtype=np.int64)

    validate_oof_split(
        train_indices=train_indices,
        heldout_indices=heldout_indices,
        dev_indices=dev_indices,
        valid_original_train_indices=(valid_original_train_indices),
        invalid_indices=invalid_indices,
        total_records=total_records,
    )

    # ======================================================
    # Subject-disjointness
    # ======================================================

    train_subjects = {str(records[int(idx)]["subject_id"]) for idx in train_indices}

    heldout_subjects = {str(records[int(idx)]["subject_id"]) for idx in heldout_indices}

    dev_subjects = {str(records[int(idx)]["subject_id"]) for idx in dev_indices}

    train_holdout_overlap = train_subjects & heldout_subjects

    train_dev_overlap = train_subjects & dev_subjects

    heldout_dev_overlap = heldout_subjects & dev_subjects

    if train_holdout_overlap:
        raise RuntimeError("Subject leakage between temporary Train and held-out fold.")

    if train_dev_overlap:
        raise RuntimeError("Subject leakage between temporary Train and DEV.")

    if heldout_dev_overlap:
        raise RuntimeError("Subject leakage between held-out fold and DEV.")

    print(
        "[OOF] Subject-disjointness verified across temporary Train / held-out / DEV."
    )

    # ======================================================
    # Split summaries
    # ======================================================

    train_summary = describe_split(records, train_indices)

    heldout_summary = describe_split(records, heldout_indices)

    dev_summary = describe_split(records, dev_indices)

    print()

    print("Temporary Train:", train_summary)

    print("Held-out OOF fold:", heldout_summary)

    print("Fixed valid DEV:", dev_summary)

    print("Temporary Train subjects:", len(train_subjects))

    print("Held-out subjects:", len(heldout_subjects))

    print("DEV subjects:", len(dev_subjects))

    provenance = oof_provenance(args.fold_id, train_indices, dev_indices)
    split_summary = {
        **provenance,
        "experiment": "oof_temporary_b",
        "fold_id": int(args.fold_id),
        "oof_folds_path": str(split_path.resolve()),
        "temporary_train": train_summary,
        "heldout": heldout_summary,
        "fixed_dev": dev_summary,
        "temporary_train_subjects": int(len(train_subjects)),
        "heldout_subjects": int(len(heldout_subjects)),
        "dev_subjects": int(len(dev_subjects)),
        "sample_overlap": {"train_heldout": 0, "train_dev": 0, "heldout_dev": 0},
        "subject_overlap": {"train_heldout": 0, "train_dev": 0, "heldout_dev": 0},
        "invalid_bbox_indices": (invalid_indices.tolist()),
        "face_context_sync_flip": True,
        "face_crop_matches_final_b": True,
        "context_encoder_shared": True,
        "context_low_input_size": (args.context_low_input_size),
        "context_high_input_size": (args.context_high_input_size),
        "stage_context_schedule": {"stage2": "low", "stage3": "low", "stage4": "high"},
        "loss_weights": {
            "stage2": args.stage2_loss_weight,
            "stage3": args.stage3_loss_weight,
            "stage4": args.stage4_loss_weight,
        },
        "heldout_used_for_training": False,
        "heldout_used_for_checkpoint_selection": False,
        "checkpoint_selection_set": "fixed_original_valid_dev",
    }

    with (output_dir / "split_summary.json").open("w", encoding="utf-8") as f:
        json.dump(split_summary, f, indent=2, ensure_ascii=False)

    # ======================================================
    # Effective datasets
    # ======================================================

    train_dataset = Subset(train_dataset_full, train_indices.tolist())

    dev_dataset = Subset(dev_dataset_full, dev_indices.tolist())

    # ======================================================
    # Balanced sampler
    # ======================================================

    train_sampler = build_balanced_sampler(
        records=(records), indices=(train_indices), seed=(args.seed)
    )

    # ======================================================
    # DataLoaders
    # ======================================================

    loader_kwargs = {
        "batch_size": (args.batch_size),
        "num_workers": (args.num_workers),
        "pin_memory": (device.type == "cuda"),
        "persistent_workers": (args.num_workers > 0),
        "drop_last": False,
    }

    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor

    train_loader = DataLoader(
        train_dataset, sampler=(train_sampler), shuffle=False, **loader_kwargs
    )

    dev_loader = DataLoader(dev_dataset, shuffle=False, **loader_kwargs)

    print()

    print("Train samples:", len(train_dataset))

    print("Dev samples:", len(dev_dataset))

    print("Held-out samples (NOT used in training/selection):", len(heldout_indices))

    print("Train batches:", len(train_loader))

    print("Dev batches:", len(dev_loader))

    # ======================================================
    # Dry run
    # ======================================================

    if args.dry_run:
        print()

        print("=" * 76)

        print("MULTI-STAGE CONTEXT DRY RUN")

        print("=" * 76)

        batch = next(iter(train_loader))

        face = batch["face_image"].to(device, non_blocking=True)

        context_low = batch["context_low_image"].to(device, non_blocking=True)

        context_high = batch["context_high_image"].to(device, non_blocking=True)

        labels = batch["label"].to(device, non_blocking=True).float().view(-1)

        print("Face shape:", tuple(face.shape))

        print("Context Low shape:", tuple(context_low.shape))

        print("Context High shape:", tuple(context_high.shape))

        print("Label shape:", tuple(labels.shape))

        print("Face finite:", bool(torch.isfinite(face).all()))

        print("Context Low finite:", bool(torch.isfinite(context_low).all()))

        print("Context High finite:", bool(torch.isfinite(context_high).all()))

        model.eval()

        with torch.no_grad():
            output = model(
                face=face, context_low=context_low, context_high=context_high
            )

        keys_to_print = [
            "stage2_face_feature",
            "stage3_face_feature",
            "stage4_face_feature",
            "context_low_feature",
            "context_high_feature",
            "stage2_fused_feature",
            "stage3_fused_feature",
            "stage4_fused_feature",
            "stage2_logit",
            "stage3_logit",
            "stage4_logit",
        ]

        for key in keys_to_print:
            print(f"{key}:", tuple(output[key].shape))

        expected_shapes = {
            "stage2_face_feature": (labels.shape[0], model.stage2_dim),
            "stage3_face_feature": (labels.shape[0], model.stage3_dim),
            "stage4_face_feature": (labels.shape[0], model.stage4_dim),
            "context_low_feature": (labels.shape[0], model.context_dim),
            "context_high_feature": (labels.shape[0], model.context_dim),
            "stage2_fused_feature": (labels.shape[0], model.stage2_fused_dim),
            "stage3_fused_feature": (labels.shape[0], model.stage3_fused_dim),
            "stage4_fused_feature": (labels.shape[0], model.stage4_fused_dim),
            "stage2_logit": (labels.shape[0],),
            "stage3_logit": (labels.shape[0],),
            "stage4_logit": (labels.shape[0],),
        }

        for key, expected in expected_shapes.items():
            actual = tuple(output[key].shape)

            if actual != expected:
                raise RuntimeError(f"{key} shape mismatch: {actual} vs {expected}")

        criterion = build_auth_loss()

        stage2_loss = criterion(output["stage2_logit"], labels)

        stage3_loss = criterion(output["stage3_logit"], labels)

        stage4_loss = criterion(output["stage4_logit"], labels)

        total_loss = (
            args.stage2_loss_weight * stage2_loss
            + args.stage3_loss_weight * stage3_loss
            + args.stage4_loss_weight * stage4_loss
        )

        print()

        print("Stage2 loss:", float(stage2_loss.detach().cpu()))

        print("Stage3 loss:", float(stage3_loss.detach().cpu()))

        print("Stage4 loss:", float(stage4_loss.detach().cpu()))

        print("Total weighted loss:", float(total_loss.detach().cpu()))

        if not torch.isfinite(total_loss):
            raise RuntimeError("Dry-run total loss is non-finite.")

        print()

        print("Context schedule:")

        print(f"  Stage2 <- Context Low  ({args.context_low_input_size})")

        print(f"  Stage3 <- Context Low  ({args.context_low_input_size})")

        print(f"  Stage4 <- Context High ({args.context_high_input_size})")

        print()

        print("MULTI-STAGE CONTEXT DRY RUN PASSED")

        return

    # ======================================================
    # Loss / optimizer / scheduler / scaler
    # ======================================================

    criterion = build_auth_loss()

    optimizer = build_optimizer(
        model=model,
        lr_backbone=(args.lr_backbone),
        lr_head=(args.lr_head),
        weight_decay=(args.weight_decay),
    )

    scheduler = build_warmup_cosine_scheduler(
        optimizer=(optimizer),
        steps_per_epoch=(len(train_loader)),
        epochs=(args.epochs),
        warmup_epochs=(args.warmup_epochs),
    )

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print()

    print("[Optimizer]")

    for index, group in enumerate(optimizer.param_groups):
        print(f"  group {index}: name={group.get('name', 'unknown')} lr={group['lr']}")

    # ======================================================
    # State
    # ======================================================

    history = []

    best_auc = -1.0

    best_eer = float("inf")

    best_epoch = 0

    best_threshold = 0.5

    best_dev_results = None

    # ======================================================
    # Epoch loop + progress bars
    # ======================================================

    epoch_iterator = tqdm(
        range(1, args.epochs + 1),
        total=(args.epochs),
        desc=("Overall training"),
        unit="epoch",
        dynamic_ncols=True,
        leave=True,
        # Important for nohup / redirected logs.
        file=sys.stdout,
        # Explicitly keep tqdm enabled even when stdout
        # is redirected to a logfile.
        disable=False,
        mininterval=0.5,
    )

    for epoch in epoch_iterator:
        lr_backbone_start = optimizer.param_groups[0]["lr"]

        lr_context_start = optimizer.param_groups[1]["lr"]

        lr_head_start = optimizer.param_groups[2]["lr"]

        # ==================================================
        # Train progress
        # ==================================================

        train_progress_loader = tqdm(
            train_loader,
            total=(len(train_loader)),
            desc=(f"Epoch {epoch:02d}/{args.epochs:02d} [TRAIN]"),
            unit="batch",
            dynamic_ncols=True,
            leave=True,
            file=sys.stdout,
            disable=False,
            mininterval=0.5,
        )

        try:
            train_metrics = train_one_epoch_multistage_context(
                model=model,
                dataloader=(train_progress_loader),
                criterion=(criterion),
                optimizer=(optimizer),
                device=(device),
                epoch=(epoch),
                stage2_loss_weight=(args.stage2_loss_weight),
                stage3_loss_weight=(args.stage3_loss_weight),
                stage4_loss_weight=(args.stage4_loss_weight),
                grad_clip=(args.grad_clip),
                amp=(use_amp),
                scaler=(scaler),
                scheduler=(scheduler),
            )

        finally:
            train_progress_loader.close()

        check_train_metrics_finite(train_metrics=(train_metrics), epoch=(epoch))

        validate_multistage_train_metrics(train_metrics=(train_metrics), epoch=(epoch))

        check_model_parameters_finite(model=(model), epoch=(epoch))

        # ==================================================
        # Save completed train epoch before DEV
        # ==================================================

        pre_dev_checkpoint = build_checkpoint(
            epoch=(epoch),
            model=(model),
            optimizer=(optimizer),
            scheduler=(scheduler),
            scaler=(scaler),
            args=(args),
            split_path=(split_path),
            provenance=provenance,
            train_metrics=(train_metrics),
        )

        pre_dev_path = checkpoint_dir / "post_train_pre_dev.pt"

        torch.save(pre_dev_checkpoint, pre_dev_path)

        print()

        print(f"[Checkpoint] Saved completed Epoch {epoch} before DEV:")

        print(pre_dev_path)

        # ==================================================
        # DEV FP32 + progress
        # ==================================================

        print()

        print("[DEV] Starting ONE-PASS FP32 multi-stage evaluation...")

        dev_progress_loader = tqdm(
            dev_loader,
            total=(len(dev_loader)),
            desc=(f"Epoch {epoch:02d}/{args.epochs:02d} [DEV]"),
            unit="batch",
            dynamic_ncols=True,
            leave=True,
            file=sys.stdout,
            disable=False,
            mininterval=0.5,
        )

        try:
            (dev_predictions, dev_results) = evaluate_dev_all_stages(
                model=(model),
                dataloader=(dev_progress_loader),
                device=(device),
                output_dir=(output_dir),
                epoch=(epoch),
                threshold_steps=(args.threshold_steps),
            )

        finally:
            dev_progress_loader.close()

        # ==================================================
        # Stage results
        # ==================================================

        s2 = dev_results["stage2"]

        s3 = dev_results["stage3"]

        s4 = dev_results["stage4"]

        # ==================================================
        # History
        # ==================================================

        row = {
            "epoch": (epoch),
            # ----------------------------------------------
            # Train
            # ----------------------------------------------
            "train_loss": (train_metrics["loss"]),
            "train_total_loss": (train_metrics["total_loss"]),
            "train_stage2_loss": (train_metrics["stage2_loss"]),
            "train_stage3_loss": (train_metrics["stage3_loss"]),
            "train_stage4_loss": (train_metrics["stage4_loss"]),
            "train_accuracy": (train_metrics["stage4_accuracy_at_0.5"]),
            "train_stage2_accuracy": (train_metrics["stage2_accuracy_at_0.5"]),
            "train_stage3_accuracy": (train_metrics["stage3_accuracy_at_0.5"]),
            "train_stage4_accuracy": (train_metrics["stage4_accuracy_at_0.5"]),
            # ----------------------------------------------
            # DEV Stage2
            # ----------------------------------------------
            "dev_stage2_threshold": (s2["threshold"]),
            "dev_stage2_accuracy": (s2["metrics"]["accuracy"]),
            "dev_stage2_auc": (s2["metrics"]["auc"]),
            "dev_stage2_eer": (s2["metrics"]["eer"]),
            "dev_stage2_apcer": (s2["metrics"]["apcer"]),
            "dev_stage2_bpcer": (s2["metrics"]["bpcer"]),
            "dev_stage2_acer": (s2["metrics"]["acer"]),
            # ----------------------------------------------
            # DEV Stage3
            # ----------------------------------------------
            "dev_stage3_threshold": (s3["threshold"]),
            "dev_stage3_accuracy": (s3["metrics"]["accuracy"]),
            "dev_stage3_auc": (s3["metrics"]["auc"]),
            "dev_stage3_eer": (s3["metrics"]["eer"]),
            "dev_stage3_apcer": (s3["metrics"]["apcer"]),
            "dev_stage3_bpcer": (s3["metrics"]["bpcer"]),
            "dev_stage3_acer": (s3["metrics"]["acer"]),
            # ----------------------------------------------
            # DEV Stage4
            # ----------------------------------------------
            "dev_stage4_threshold": (s4["threshold"]),
            "dev_stage4_accuracy": (s4["metrics"]["accuracy"]),
            "dev_stage4_auc": (s4["metrics"]["auc"]),
            "dev_stage4_eer": (s4["metrics"]["eer"]),
            "dev_stage4_apcer": (s4["metrics"]["apcer"]),
            "dev_stage4_bpcer": (s4["metrics"]["bpcer"]),
            "dev_stage4_acer": (s4["metrics"]["acer"]),
            # ----------------------------------------------
            # Compatibility: conventional DEV fields = S4
            # ----------------------------------------------
            "dev_threshold": (s4["threshold"]),
            "dev_accuracy": (s4["metrics"]["accuracy"]),
            "dev_auc": (s4["metrics"]["auc"]),
            "dev_eer": (s4["metrics"]["eer"]),
            "dev_apcer": (s4["metrics"]["apcer"]),
            "dev_bpcer": (s4["metrics"]["bpcer"]),
            "dev_acer": (s4["metrics"]["acer"]),
            # ----------------------------------------------
            # LR
            # ----------------------------------------------
            "lr_backbone": (lr_backbone_start),
            "lr_context": (lr_context_start),
            "lr_head": (lr_head_start),
        }

        history.append(row)

        # ==================================================
        # Save latest history / predictions
        # ==================================================

        pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)

        plot_e1_history(history=(history), output_dir=(output_dir))

        dev_predictions.to_csv(output_dir / "dev_predictions_latest.csv", index=False)

        # ==================================================
        # Epoch summary
        # ==================================================

        print()

        print(
            f"Epoch {epoch:03d} | "
            f"loss={row['train_loss']:.6f} | "
            f"L2={row['train_stage2_loss']:.6f} | "
            f"L3={row['train_stage3_loss']:.6f} | "
            f"L4={row['train_stage4_loss']:.6f}"
        )

        print(
            "  Train Acc | "
            f"S2={row['train_stage2_accuracy']:.4f} | "
            f"S3={row['train_stage3_accuracy']:.4f} | "
            f"S4={row['train_stage4_accuracy']:.4f}"
        )

        print(
            "  DEV S2    | "
            f"AUC={row['dev_stage2_auc']:.9f} | "
            f"EER={row['dev_stage2_eer']:.9f} | "
            f"ACER={row['dev_stage2_acer']:.9f} | "
            f"thr={row['dev_stage2_threshold']:.3f}"
        )

        print(
            "  DEV S3    | "
            f"AUC={row['dev_stage3_auc']:.9f} | "
            f"EER={row['dev_stage3_eer']:.9f} | "
            f"ACER={row['dev_stage3_acer']:.9f} | "
            f"thr={row['dev_stage3_threshold']:.3f}"
        )

        print(
            "  DEV S4    | "
            f"AUC={row['dev_stage4_auc']:.9f} | "
            f"EER={row['dev_stage4_eer']:.9f} | "
            f"ACER={row['dev_stage4_acer']:.9f} | "
            f"thr={row['dev_stage4_threshold']:.3f}"
        )

        # Update the outer epoch progress bar with the
        # most important current metrics.
        epoch_iterator.set_postfix(
            {
                "loss": (f"{row['train_loss']:.4f}"),
                "S2_ACER": (f"{row['dev_stage2_acer']:.4f}"),
                "S3_ACER": (f"{row['dev_stage3_acer']:.4f}"),
                "S4_ACER": (f"{row['dev_stage4_acer']:.4f}"),
            },
            refresh=True,
        )

        # ==================================================
        # Best checkpoint
        #
        # Keep original protocol:
        # ONLY Stage4 controls checkpoint selection.
        # ==================================================

        current_auc = float(row["dev_stage4_auc"])

        current_eer = float(row["dev_stage4_eer"])

        is_better = current_auc > best_auc + 1e-12

        if abs(current_auc - best_auc) <= 1e-12 and current_eer < best_eer:
            is_better = True

        if is_better:
            best_auc = current_auc

            best_eer = current_eer

            best_epoch = epoch

            best_threshold = float(row["dev_stage4_threshold"])

            best_dev_results = dev_results

            best_checkpoint = build_checkpoint(
                epoch=(epoch),
                model=(model),
                optimizer=(optimizer),
                scheduler=(scheduler),
                scaler=(scaler),
                args=(args),
                split_path=(split_path),
                provenance=provenance,
                train_metrics=(train_metrics),
                dev_results=(dev_results),
                history=(history),
            )

            torch.save(best_checkpoint, checkpoint_dir / "best_auc.pt")

            dev_predictions.to_csv(output_dir / "dev_predictions_best.csv", index=False)

            # ----------------------------------------------
            # Save stage-specific best predictions
            # ----------------------------------------------

            for stage in ["stage2", "stage3", "stage4"]:
                stage_predictions = make_stage_prediction_frame(
                    predictions=(dev_predictions), stage=(stage)
                )

                stage_predictions.to_csv(
                    output_dir / (f"dev_{stage}_predictions_best.csv"), index=False
                )

                save_subgroup_metrics(
                    predictions=(stage_predictions),
                    threshold=(dev_results[stage]["threshold"]),
                    output_dir=str(output_dir / (f"dev_subgroups_best_{stage}")),
                )

            print("  -> NEW BEST by Stage4 AUC/EER")

        # ==================================================
        # Last checkpoint
        # ==================================================

        last_checkpoint = build_checkpoint(
            epoch=(epoch),
            model=(model),
            optimizer=(optimizer),
            scheduler=(scheduler),
            scaler=(scaler),
            args=(args),
            split_path=(split_path),
            provenance=provenance,
            train_metrics=(train_metrics),
            dev_results=(dev_results),
            history=(history),
        )

        torch.save(last_checkpoint, checkpoint_dir / "last.pt")

    epoch_iterator.close()

    # ======================================================
    # Final summary
    # ======================================================

    if best_dev_results is None:
        raise RuntimeError("Training finished without a valid best checkpoint.")

    summary = {
        "experiment": ("oof_temporary_b"),
        "fold_id": int(args.fold_id),
        "oof_folds_path": str(split_path.resolve()),
        "temporary_train_samples": int(len(train_indices)),
        "heldout_samples": int(len(heldout_indices)),
        "fixed_dev_samples": int(len(dev_indices)),
        "best_epoch": (best_epoch),
        "best_stage4_auc": (best_auc),
        "best_stage4_eer": (best_eer),
        "best_stage4_threshold": (best_threshold),
        "best_dev_results": (best_dev_results),
        "backbone": (args.backbone),
        "face_input_size": (args.face_input_size),
        "context_low_input_size": (args.context_low_input_size),
        "context_high_input_size": (args.context_high_input_size),
        "context_dim": (args.context_dim),
        "stage_context_schedule": {
            "stage2": (args.context_low_input_size),
            "stage3": (args.context_low_input_size),
            "stage4": (args.context_high_input_size),
        },
        "loss_weights": {
            "stage2": (args.stage2_loss_weight),
            "stage3": (args.stage3_loss_weight),
            "stage4": (args.stage4_loss_weight),
        },
        "checkpoint_selection": (
            "higher Stage4 full-Dev AUC; tie lower Stage4 full-Dev EER"
        ),
        "context_encoder_shared": (True),
        "early_exit_active": (False),
    }

    with (output_dir / "best_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print()

    print("=" * 76)

    print("OOF TEMPORARY B TRAINING FINISHED")

    print("=" * 76)

    print("Best epoch:", best_epoch)

    print("Best Stage4 Dev AUC:", f"{best_auc:.9f}")

    print("Best Stage4 Dev EER:", f"{best_eer:.9f}")

    print("Best Stage4 Dev threshold:", f"{best_threshold:.4f}")

    print("Stage2 best-checkpoint metrics:", best_dev_results["stage2"])

    print("Stage3 best-checkpoint metrics:", best_dev_results["stage3"])

    print("Stage4 best-checkpoint metrics:", best_dev_results["stage4"])

    print("Outputs:", output_dir.resolve())

    print("=" * 76)


if __name__ == "__main__":
    main()
