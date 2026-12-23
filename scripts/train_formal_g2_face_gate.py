from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


# Project root

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.face_risk_gate import FaceRiskGate


# Reproducibility


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# JSON


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# NPY loader


def load_first_existing(directory: Path, names, description: str):
    for name in names:
        path = directory / name
        if path.exists():
            print(f"[Load] {description}: {path}")
            return (np.load(path), path)
    raise FileNotFoundError(
        f"Could not find {description}.\n"
        f"Tried:\n" + "\n".join(str(directory / name) for name in names)
    )


# Spearman compatibility helper


def compute_spearman(target, prediction):
    result = spearmanr(target, prediction)

    # Newer SciPy:
    # SignificanceResult(statistic=..., pvalue=...)
    if hasattr(result, "statistic"):
        rho = result.statistic

    # Older SciPy:
    # (correlation, pvalue)
    else:
        rho = result[0]
    rho = float(rho)
    if not np.isfinite(rho):
        return -1.0
    return rho


# Metrics


def compute_metrics(*, target, prediction, high_risk_cutoff):
    target = np.asarray(target, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)

    # Regression
    absolute_error = np.abs(prediction - target)
    mae = float(absolute_error.mean())
    rmse = float(np.sqrt(np.mean((prediction - target) ** 2)))
    rho = compute_spearman(target, prediction)

    # High-risk classification diagnostic
    #
    # Threshold is determined ONLY using Gate-Train.
    high_target = (target >= high_risk_cutoff).astype(np.uint8)
    positive_count = int(high_target.sum())
    high_positive_rate = float(high_target.mean())
    if positive_count > 0 and positive_count < len(high_target):
        high_ap = float(average_precision_score(high_target, prediction))
        high_auc = float(roc_auc_score(high_target, prediction))
    else:
        high_ap = float("nan")
        high_auc = float("nan")

    # Risk enrichment
    order = np.argsort(-prediction, kind="stable")
    global_mean_risk = float(target.mean())
    top_risk = {}
    for fraction in [0.05, 0.10, 0.20]:
        k = max(1, int(np.ceil(len(target) * fraction)))
        selected = order[:k]
        selected_mean_risk = float(target[selected].mean())
        if global_mean_risk > 0:
            enrichment = float(selected_mean_risk / global_mean_risk)
        else:
            enrichment = float("nan")
        top_risk[f"{fraction:.2f}"] = {
            "samples": int(k),
            "mean_true_face_risk": (selected_mean_risk),
            "risk_enrichment": (enrichment),
        }
    return {
        "mae": mae,
        "rmse": rmse,
        "spearman": rho,
        "high_risk_cutoff": float(high_risk_cutoff),
        "high_risk_positive_rate": (high_positive_rate),
        "high_risk_ap": high_ap,
        "high_risk_auc": high_auc,
        "mean_true_face_risk": float(target.mean()),
        "mean_predicted_face_risk": float(prediction.mean()),
        "top_risk": top_risk,
    }


# Main


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Formal-protocol attribute gate training. "
            "Continuous Live-only face risk regression."
        )
    )
    parser.add_argument("--face-gate-dir", type=str, required=True)
    parser.add_argument("--formal-split-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--hidden-dim1", type=int, default=64)
    parser.add_argument("--hidden-dim2", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--smooth-l1-beta", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--early-stop-patience", type=int, default=10)
    parser.add_argument("--spearman-min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)

    # The Stage 3 companion uses the same regression protocol on 166 features.
    parser.add_argument("--stage", type=int, choices=(2, 3), default=2)
    args = parser.parse_args()
    stage = args.stage
    width = {2: 154, 3: 166}[stage]

    # Setup
    seed_everything(args.seed)
    face_gate_dir = Path(args.face_gate_dir)
    formal_split_path = Path(args.formal_split_path)
    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print()
    print("=" * 110)
    print(f"FORMAL-PROTOCOL G{stage}_FACE TRAINING")
    print("=" * 110)
    print("Device:", device)

    # Load the selected attribute features
    #
    # Feature matrices:
    # [N,154] at S2 and [N,166] at S3
    #
    # Deliberately no mmap.
    feature_path = face_gate_dir / f"x{stage}_face.npy"
    if not feature_path.exists():
        raise FileNotFoundError(f"Missing x{stage}_face.npy:\n{feature_path}")
    print(f"[Load] G{stage} Face features:", feature_path)
    features = np.load(feature_path).astype(np.float32, copy=False)
    if features.ndim != 2:
        raise RuntimeError(f"x{stage}_face must be 2D, got {features.shape}")
    if features.shape[1] != width:
        raise RuntimeError(f"Expected x{stage}_face [N,{width}], got {features.shape}")
    num_samples = int(features.shape[0])

    # Stage-specific continuous Face risk target
    #
    # Per-stage error =
    #   (1/40) sum I[attr_pred != attr_gt]
    (face_target, face_target_path) = load_first_existing(
        face_gate_dir,
        [
            f"stage{stage}_face_risk_target.npy",
            f"stage{stage}_face_error_rate.npy",
            f"stage{stage}_face_risk.npy",
        ],
        f"Stage{stage} continuous Face risk target",
    )
    face_target = np.asarray(face_target, dtype=np.float32).reshape(-1)
    if len(face_target) != num_samples:
        raise RuntimeError(f"Stage{stage} Face target length mismatch.")

    # original_index / label
    original_index_path = face_gate_dir / "original_index.npy"
    label_path = face_gate_dir / "label.npy"
    if not original_index_path.exists():
        raise FileNotFoundError(f"Missing original_index.npy:\n{original_index_path}")
    if not label_path.exists():
        raise FileNotFoundError(f"Missing label.npy:\n{label_path}")
    original_index = np.load(original_index_path).astype(np.int64)
    label = np.load(label_path).astype(np.uint8)
    if len(original_index) != num_samples:
        raise RuntimeError("original_index length mismatch.")
    if len(label) != num_samples:
        raise RuntimeError("label length mismatch.")

    # Face supervision mask
    #
    # label:
    # 0 = Live
    # 1 = Spoof
    #
    # Spoof attributes are placeholders,
    # therefore Face supervision MUST be Live-only.
    explicit_mask = None
    explicit_mask_path = None
    possible_mask_names = [
        "face_risk_mask.npy",
        f"stage{stage}_face_risk_mask.npy",
        "face_attribute_mask.npy",
        "attribute_mask.npy",
    ]
    for mask_name in possible_mask_names:
        candidate_path = face_gate_dir / mask_name
        if candidate_path.exists():
            explicit_mask = np.load(candidate_path).astype(bool).reshape(-1)
            explicit_mask_path = candidate_path
            break
    live_mask = label == 0
    if explicit_mask is not None:
        print("[Load] Explicit Face mask:", explicit_mask_path)
        if len(explicit_mask) != num_samples:
            raise RuntimeError("Explicit Face mask length mismatch.")
        if not np.array_equal(explicit_mask, live_mask):
            mismatch = int(np.sum(explicit_mask != live_mask))
            raise RuntimeError(
                "Explicit Face mask does not match "
                "label == 0 Live convention.\n"
                f"Mismatch rows: {mismatch}"
            )
        face_mask = explicit_mask
    else:
        print("[Mask] No explicit Face mask found.")
        print("[Mask] Using label == 0 as Live-only Face supervision mask.")
        face_mask = live_mask

    # Target sanity
    valid_face_target = face_target[face_mask]
    if not np.isfinite(valid_face_target).all():
        raise RuntimeError("Non-finite Face-risk targets on Live rows.")
    if float(valid_face_target.min()) < 0.0:
        raise RuntimeError("Face-risk target < 0 detected.")
    if float(valid_face_target.max()) > 1.0:
        raise RuntimeError("Face-risk target > 1 detected.")
    print()
    print("=" * 110)
    print("FACE SUPERVISION CHECK")
    print("=" * 110)
    print("All OOF samples:", num_samples)
    print("Live Face-valid samples:", int(face_mask.sum()))
    print("Spoof excluded samples:", int((~face_mask).sum()))
    print(f"Stage{stage} Face target mean:", float(valid_face_target.mean()))
    print(f"Stage{stage} Face target std:", float(valid_face_target.std()))
    print(f"Stage{stage} Face target min:", float(valid_face_target.min()))
    print(f"Stage{stage} Face target max:", float(valid_face_target.max()))

    # Load shared Gate Train / Val / Calib split
    if not formal_split_path.exists():
        raise FileNotFoundError(f"Formal split does not exist:\n{formal_split_path}")
    split = np.load(formal_split_path)
    required_keys = ["gate_train_rows", "gate_val_rows", "gate_calib_rows"]
    for key in required_keys:
        if key not in split.files:
            raise RuntimeError(f"Missing split key: {key}")
    base_train_rows = split["gate_train_rows"].astype(np.int64)
    base_val_rows = split["gate_val_rows"].astype(np.int64)
    base_calib_rows = split["gate_calib_rows"].astype(np.int64)

    # Live intersection
    train_rows = base_train_rows[face_mask[base_train_rows]]
    val_rows = base_val_rows[face_mask[base_val_rows]]
    calib_rows = base_calib_rows[face_mask[base_calib_rows]]
    if len(train_rows) == 0:
        raise RuntimeError("No Live samples in Gate-Train.")
    if len(val_rows) == 0:
        raise RuntimeError("No Live samples in Gate-Val.")
    if len(calib_rows) == 0:
        raise RuntimeError("No Live samples in Gate-Calib.")
    if np.intersect1d(train_rows, val_rows).size > 0:
        raise RuntimeError("Train / Val row overlap.")
    if np.intersect1d(train_rows, calib_rows).size > 0:
        raise RuntimeError("Train / Calib row overlap.")
    if np.intersect1d(val_rows, calib_rows).size > 0:
        raise RuntimeError("Val / Calib row overlap.")

    # All Live samples should belong to exactly one split.
    total_live_in_split = len(train_rows) + len(val_rows) + len(calib_rows)
    if total_live_in_split != int(face_mask.sum()):
        raise RuntimeError(
            "Train + Val + Calib Live rows do not cover all Live samples."
        )
    print()
    print("=" * 110)
    print("SHARED FORMAL SPLIT — LIVE INTERSECTION")
    print("=" * 110)
    print("Gate-Train Live:", len(train_rows))
    print("Gate-Val Live:", len(val_rows))
    print("Gate-Calib Live:", len(calib_rows))
    print("Gate-Calib performance during training: DISABLED")

    # Materialize ONLY Train and Val
    #
    # Gate-Calib is deliberately untouched.
    x_train_np = np.ascontiguousarray(features[train_rows], dtype=np.float32)
    x_val_np = np.ascontiguousarray(features[val_rows], dtype=np.float32)
    y_train_np = np.ascontiguousarray(face_target[train_rows], dtype=np.float32)
    y_val_np = np.ascontiguousarray(face_target[val_rows], dtype=np.float32)

    # High-risk diagnostic cutoff
    #
    # Defined ONLY from Gate-Train q90.
    high_risk_cutoff = float(np.quantile(y_train_np, 0.90))
    val_high_positive_rate = float((y_val_np >= high_risk_cutoff).mean())
    print()
    print("Train q90 Face-risk cutoff:", high_risk_cutoff)
    print("Gate-Val high-risk positive rate:", val_high_positive_rate)

    # Mean baseline
    train_mean_risk = float(y_train_np.mean())
    mean_baseline_prediction = np.full(
        shape=(len(y_val_np),), fill_value=train_mean_risk, dtype=np.float32
    )
    mean_baseline_mae = float(np.mean(np.abs(y_val_np - mean_baseline_prediction)))
    print()
    print("Train mean Face risk:", train_mean_risk)
    print("Gate-Val mean-baseline MAE:", mean_baseline_mae)

    # Move Train / Val to GPU
    print()
    print("[GPU] Moving Gate-Train / Gate-Val Face features to device...")
    x_train = torch.from_numpy(x_train_np).to(device=device, dtype=torch.float32)
    x_val = torch.from_numpy(x_val_np).to(device=device, dtype=torch.float32)
    y_train = torch.from_numpy(y_train_np).to(device=device, dtype=torch.float32)
    print("[GPU] Data moved.")

    # Train-only GPU standardization
    print("[GPU] Computing Train-only feature mean/std...")
    feature_mean = x_train.mean(dim=0)
    feature_std = x_train.std(dim=0, unbiased=False)
    constant_mask = feature_std < 1e-8
    feature_std = torch.where(constant_mask, torch.ones_like(feature_std), feature_std)
    x_train = (x_train - feature_mean) / feature_std
    x_val = (x_val - feature_mean) / feature_std

    # FIX:
    # torch.flatnonzero does not exist in this environment.
    #
    # Use torch.nonzero(...).flatten() instead.
    constant_feature_indices = (
        torch.nonzero(constant_mask, as_tuple=False)
        .flatten()
        .detach()
        .cpu()
        .numpy()
        .tolist()
    )
    print("[GPU] Standardization complete.")
    print("Constant features:", len(constant_feature_indices))

    # Model
    model = FaceRiskGate(
        input_dim=width,
        hidden_dim1=(args.hidden_dim1),
        hidden_dim2=(args.hidden_dim2),
        dropout=(args.dropout),
    ).to(device)
    num_parameters = sum(parameter.numel() for parameter in model.parameters())
    print()
    print("=" * 110)
    print(f"G{stage}_FACE MODEL")
    print("=" * 110)
    print("Architecture:", f"{width} -> {args.hidden_dim1} -> {args.hidden_dim2} -> 1")
    print("Parameters:", num_parameters)
    print("Output semantics:", "sigmoid(logit) = continuous current Face risk score")
    print("Loss:", f"SmoothL1Loss(beta={args.smooth_l1_beta})")

    # Loss / optimizer
    criterion = nn.SmoothL1Loss(beta=(args.smooth_l1_beta))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=(args.lr), weight_decay=(args.weight_decay)
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5
    )

    # Training state
    n_train = int(x_train.shape[0])
    best_spearman = -float("inf")
    best_mae = float("inf")
    best_epoch = -1
    best_metrics = None
    epochs_without_improvement = 0
    history = []

    # Training
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        permutation = torch.randperm(n_train, device=device)
        running_loss = 0.0
        seen_samples = 0

        # Entire data already lives on GPU.
        for start in range(0, n_train, args.batch_size):
            indices = permutation[start : start + args.batch_size]
            xb = x_train[indices]
            yb = y_train[indices]
            optimizer.zero_grad(set_to_none=True)
            raw_logit = model(xb)
            prediction = torch.sigmoid(raw_logit)
            loss = criterion(prediction, yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite G{stage}_face training loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=(args.grad_clip)
            )
            optimizer.step()
            current_batch_size = int(indices.shape[0])
            running_loss += float(loss.item()) * current_batch_size
            seen_samples += current_batch_size
        train_loss = running_loss / seen_samples

        # Gate-Val ONLY
        model.eval()
        with torch.inference_mode():
            val_raw_logit = model(x_val)
            val_prediction = torch.sigmoid(val_raw_logit)
            val_prediction_np = val_prediction.detach().cpu().numpy().astype(np.float32)

        # Metrics
        val_metrics = compute_metrics(
            target=(y_val_np),
            prediction=(val_prediction_np),
            high_risk_cutoff=(high_risk_cutoff),
        )
        val_spearman = float(val_metrics["spearman"])
        val_mae = float(val_metrics["mae"])
        scheduler.step(val_spearman)
        current_lr = float(optimizer.param_groups[0]["lr"])
        top10_true_risk = val_metrics["top_risk"]["0.10"]["mean_true_face_risk"]
        top10_enrichment = val_metrics["top_risk"]["0.10"]["risk_enrichment"]
        history.append(
            {
                "epoch": int(epoch),
                "train_loss": float(train_loss),
                "learning_rate": (current_lr),
                "val_metrics": (val_metrics),
                "seconds": float(time.time() - epoch_start),
            }
        )
        print(
            f"[G{stage}_face] "
            f"Epoch={epoch:02d} "
            f"Loss={train_loss:.6f} "
            f"Val-MAE={val_mae:.6f} "
            f"Val-RMSE={val_metrics['rmse']:.6f} "
            f"Val-Spearman={val_spearman:.6f} "
            f"HighRisk-AP={val_metrics['high_risk_ap']:.6f} "
            f"HighRisk-AUC={val_metrics['high_risk_auc']:.6f} "
            f"Top10%-TrueRisk={top10_true_risk:.6f} "
            f"Top10%-Enrich={top10_enrichment:.3f}x "
            f"LR={current_lr:.2e}"
        )

        # Checkpoint selection
        #
        # Primary:
        #   maximum Gate-Val Spearman
        #
        # Tie:
        #   lower Gate-Val MAE
        improved = False
        if val_spearman > best_spearman + args.spearman_min_delta:
            improved = True
        elif (
            abs(val_spearman - best_spearman) <= args.spearman_min_delta
            and val_mae < best_mae
        ):
            improved = True
        if improved:
            best_spearman = val_spearman
            best_mae = val_mae
            best_epoch = int(epoch)
            best_metrics = val_metrics
            epochs_without_improvement = 0
            checkpoint = {
                "experiment": (f"formal_g{stage}_face_gate"),
                "protocol": ("shared_subject_disjoint_gate_train_val_calib_live_only"),
                "pilot_data": bool("fold0_pilot" in str(face_gate_dir)),
                "epoch": int(epoch),
                "model": (model.state_dict()),
                "architecture": {
                    "input_dim": width,
                    "hidden_dim1": int(args.hidden_dim1),
                    "hidden_dim2": int(args.hidden_dim2),
                    "dropout": float(args.dropout),
                    "num_parameters": int(num_parameters),
                },
                "target_definition": (
                    f"Stage{stage} mean binary error rate "
                    "over 40 facial attributes, "
                    "Live samples only"
                ),
                "target_formula": (
                    f"e{stage}_face = (1/40) * sum_k I[attr_pred_k != attr_gt_k]"
                ),
                "target_range": [0.0, 1.0],
                "output_semantics": (
                    "sigmoid(raw_logit) = continuous current Face risk score"
                ),
                "loss": ("SmoothL1Loss"),
                "smooth_l1_beta": float(args.smooth_l1_beta),
                "feature_mean": (feature_mean.detach().cpu().tolist()),
                "feature_std": (feature_std.detach().cpu().tolist()),
                "constant_feature_indices": (constant_feature_indices),
                "high_risk_definition": (
                    f"true Stage{stage} Face risk >= Gate-Train q90"
                ),
                "high_risk_cutoff_train_q90": float(high_risk_cutoff),
                "checkpoint_selection": (
                    "maximum Gate-Val Spearman; tie-break by lower Gate-Val MAE"
                ),
                "gate_calib_used_for_training": (False),
                "formal_split_path": str(formal_split_path),
                "face_feature_file": str(feature_path),
                "face_target_file": str(face_target_path),
                "val_metrics": (val_metrics),
            }
            torch.save(checkpoint, checkpoint_dir / "best_val_spearman.pt")
            np.savez(
                output_dir / "best_val_predictions.npz",
                rows=(val_rows),
                original_index=(original_index[val_rows]),
                true_face_risk=(y_val_np),
                predicted_face_risk=(val_prediction_np),
            )
            print("  -> NEW BEST VAL CHECKPOINT")
        else:
            epochs_without_improvement += 1

        # Early stopping
        if epochs_without_improvement >= args.early_stop_patience:
            print(f"[G{stage}_face] Early stopping.")
            break

    # Save history
    save_json(output_dir / "history.json", history)

    # Summary
    summary = {
        "experiment": (f"formal_g{stage}_face_gate"),
        "input_dim": width,
        "architecture": (f"{width}->{args.hidden_dim1}->{args.hidden_dim2}->1"),
        "parameters": int(num_parameters),
        "train_live_samples": int(len(train_rows)),
        "val_live_samples": int(len(val_rows)),
        "calib_live_samples": int(len(calib_rows)),
        "best_epoch": int(best_epoch),
        "best_val_spearman": float(best_spearman),
        "best_val_mae": float(best_mae),
        "best_val_metrics": (best_metrics),
        "mean_baseline_val_mae": float(mean_baseline_mae),
        "train_mean_face_risk": float(train_mean_risk),
        "train_q90_face_risk": float(high_risk_cutoff),
        "gate_calib_used_for_training": (False),
        "next_step": (
            "Freeze best_val_spearman.pt, "
            f"then calibrate tau_{stage}_face "
            "on Gate-Calib Live samples only."
        ),
    }
    save_json(output_dir / "training_summary.json", summary)

    # Console summary
    print()
    print("=" * 110)
    print(f"FORMAL-PROTOCOL G{stage}_FACE TRAINING COMPLETE")
    print("=" * 110)
    print("Best epoch:", best_epoch)
    print("Best Gate-Val Spearman:", best_spearman)
    print("Best Gate-Val MAE:", best_mae)
    if best_metrics is not None:
        print("Best Gate-Val RMSE:", best_metrics["rmse"])
        print("Best Gate-Val HighRisk AP:", best_metrics["high_risk_ap"])
        print("Best Gate-Val HighRisk AUC:", best_metrics["high_risk_auc"])
        print(
            "Best Gate-Val Top10% true risk:",
            best_metrics["top_risk"]["0.10"]["mean_true_face_risk"],
        )
        print(
            "Best Gate-Val Top10% enrichment:",
            best_metrics["top_risk"]["0.10"]["risk_enrichment"],
        )
    print("Mean-baseline Val MAE:", mean_baseline_mae)
    print("Gate-Calib evaluated:", False)
    print("Best checkpoint:", checkpoint_dir / "best_val_spearman.pt")
    print()
    print("IMPORTANT:")
    print(f"Do NOT choose tau_{stage}_face here.")
    print("Threshold calibration must use Gate-Calib in a separate script.")


if __name__ == "__main__":
    main()
