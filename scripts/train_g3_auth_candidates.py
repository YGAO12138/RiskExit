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

from sklearn.metrics import average_precision_score, roc_auc_score

from torch.utils.data import DataLoader, TensorDataset

from tqdm.auto import tqdm


# Project

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.auth_risk_gate import AuthRiskGate


# Utils


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def fit_standardizer(x_train):
    x_train = np.asarray(x_train, dtype=np.float32)
    mean = np.mean(x_train, axis=0, dtype=np.float64).astype(np.float32)
    std = np.std(x_train, axis=0, dtype=np.float64).astype(np.float32)
    constant_mask = std < 1e-8
    std[constant_mask] = 1.0
    return mean, std, constant_mask


def standardize(x, mean, std):
    return ((np.asarray(x, dtype=np.float32) - mean[None, :]) / std[None, :]).astype(
        np.float32
    )


# Metrics


def safe_auc(y, score):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def safe_ap(y, score):
    if np.sum(y) == 0:
        return float("nan")
    return float(average_precision_score(y, score))


def risk_capture(*, risk_target, spoof_to_live, live_to_spoof, score):
    fractions = [0.005, 0.010, 0.020, 0.050, 0.100, 0.200]
    risk_target = np.asarray(risk_target, dtype=np.uint8)
    spoof_to_live = np.asarray(spoof_to_live, dtype=np.uint8)
    live_to_spoof = np.asarray(live_to_spoof, dtype=np.uint8)
    score = np.asarray(score, dtype=np.float64)
    order = np.argsort(-score, kind="stable")
    n = len(score)
    total_error = int(risk_target.sum())
    total_s2l = int(spoof_to_live.sum())
    total_l2s = int(live_to_spoof.sum())
    result = {}
    for fraction in fractions:
        k = max(1, int(np.ceil(n * fraction)))
        selected = order[:k]
        err = int(risk_target[selected].sum())
        s2l = int(spoof_to_live[selected].sum())
        l2s = int(live_to_spoof[selected].sum())
        result[f"{fraction:.3f}"] = {
            "continue_fraction": float(fraction),
            "continue_samples": int(k),
            "error_recall": (
                float(err / total_error) if total_error > 0 else float("nan")
            ),
            "spoof_to_live_recall": (
                float(s2l / total_s2l) if total_s2l > 0 else float("nan")
            ),
            "live_to_spoof_recall": (
                float(l2s / total_l2s) if total_l2s > 0 else float("nan")
            ),
            "residual_errors": int(total_error - err),
            "residual_spoof_to_live": int(total_s2l - s2l),
        }
    return result


def evaluate_scores(*, y, spoof_to_live, live_to_spoof, score):
    return {
        "samples": int(len(y)),
        "errors": int(np.sum(y)),
        "error_rate": float(np.mean(y)),
        "roc_auc": safe_auc(y, score),
        "average_precision": safe_ap(y, score),
        "risk_capture": risk_capture(
            risk_target=y,
            spoof_to_live=spoof_to_live,
            live_to_spoof=live_to_spoof,
            score=score,
        ),
    }


# Inference


@torch.inference_mode()
def predict(*, model, loader, device):
    model.eval()
    all_score = []
    all_target = []
    for feature, target in loader:
        feature = feature.to(device, non_blocking=True)
        logits = model(feature)
        score = torch.sigmoid(logits)
        all_score.append(score.cpu().numpy())
        all_target.append(target.numpy())
    return (np.concatenate(all_score), np.concatenate(all_target))


# Train one candidate


def train_candidate(
    *,
    name,
    x_train_raw,
    x_val_raw,
    y_train,
    y_val,
    s2l_val,
    l2s_val,
    feature_names,
    hidden1,
    hidden2,
    dropout,
    output_dir,
    device,
    args,
):
    print()
    print("=" * 110)
    print(f"G3_AUTH CANDIDATE: {name}")
    print("=" * 110)
    print("Input dim:", x_train_raw.shape[1])
    print("Hidden:", hidden1, hidden2)

    # Train-only standardization
    (mean, std, constant_mask) = fit_standardizer(x_train_raw)
    x_train = standardize(x_train_raw, mean, std)
    x_val = standardize(x_val_raw, mean, std)
    train_dataset = TensorDataset(
        torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.float32))
    )
    val_dataset = TensorDataset(
        torch.from_numpy(x_val), torch.from_numpy(y_val.astype(np.float32))
    )
    loader_common = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": (device.type == "cuda"),
        "drop_last": False,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_common)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_common)

    # Model
    model = AuthRiskGate(
        input_dim=x_train.shape[1],
        hidden_dim1=hidden1,
        hidden_dim2=hidden2,
        dropout=dropout,
    ).to(device)
    num_parameters = sum(p.numel() for p in model.parameters())
    positives = int(y_train.sum())
    negatives = int(len(y_train) - positives)
    if positives <= 0:
        raise RuntimeError(f"{name}: zero training positives.")
    pos_weight_value = negatives / positives
    print("Parameters:", num_parameters)
    print("Train positives:", positives)
    print("pos_weight:", pos_weight_value)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5
    )
    candidate_dir = output_dir / name
    checkpoint_dir = candidate_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_ap = -float("inf")
    best_auc = -float("inf")
    best_epoch = -1
    best_metrics = None
    no_improve = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        running_loss = 0.0
        seen = 0
        pbar = tqdm(
            train_loader, desc=(f"{name} Epoch {epoch:02d}"), dynamic_ncols=True
        )
        for feature, target in pbar:
            feature = feature.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logit = model(feature)
            loss = criterion(logit, target)
            if not torch.isfinite(loss):
                raise RuntimeError(f"{name}: non-finite loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            optimizer.step()
            batch = target.shape[0]
            running_loss += float(loss.item()) * batch
            seen += batch
            pbar.set_postfix(loss=f"{loss.item():.5f}")
        train_loss = running_loss / seen
        val_score, val_check = predict(model=model, loader=val_loader, device=device)
        if not np.array_equal(val_check.astype(np.uint8), y_val):
            raise RuntimeError("Val target order mismatch.")
        metrics = evaluate_scores(
            y=y_val, spoof_to_live=s2l_val, live_to_spoof=l2s_val, score=val_score
        )
        ap = float(metrics["average_precision"])
        auc = float(metrics["roc_auc"])
        scheduler.step(ap)
        c005 = metrics["risk_capture"]["0.005"]
        c050 = metrics["risk_capture"]["0.050"]
        print(
            f"[{name}] "
            f"Epoch={epoch:02d} "
            f"Loss={train_loss:.6f} "
            f"Val-AUC={auc:.6f} "
            f"Val-AP={ap:.6f} "
            f"Err@0.5%="
            f"{c005['error_recall']:.4f} "
            f"S2L@0.5%="
            f"{c005['spoof_to_live_recall']:.4f} "
            f"Err@5%="
            f"{c050['error_recall']:.4f} "
            f"S2L@5%="
            f"{c050['spoof_to_live_recall']:.4f}"
        )
        history.append(
            {
                "epoch": int(epoch),
                "train_loss": float(train_loss),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "val_metrics": metrics,
                "seconds": float(time.time() - start),
            }
        )
        improved = False
        if ap > best_ap + args.ap_min_delta:
            improved = True
        elif abs(ap - best_ap) <= args.ap_min_delta and auc > best_auc:
            improved = True
        if improved:
            best_ap = ap
            best_auc = auc
            best_epoch = epoch
            best_metrics = metrics
            no_improve = 0
            torch.save(
                {
                    "experiment": ("g3_auth_candidate"),
                    "candidate_name": (name),
                    "epoch": int(epoch),
                    "model": (model.state_dict()),
                    "architecture": {
                        "input_dim": int(x_train.shape[1]),
                        "hidden_dim1": int(hidden1),
                        "hidden_dim2": int(hidden2),
                        "dropout": float(dropout),
                        "num_parameters": int(num_parameters),
                    },
                    "feature_names": (feature_names),
                    "feature_mean": mean.tolist(),
                    "feature_std": std.tolist(),
                    "constant_feature_indices": (
                        np.flatnonzero(constant_mask).tolist()
                    ),
                    "target_definition": ("1 iff Stage3 Auth prediction is incorrect"),
                    "loss": ("BCEWithLogitsLoss"),
                    "pos_weight": float(pos_weight_value),
                    "score_semantics": ("uncalibrated Stage3 current-risk score"),
                    "checkpoint_selection": ("maximum Gate-Val AP; tie-break ROC-AUC"),
                    "gate_calib_used_for_training": (False),
                    "val_metrics": metrics,
                },
                checkpoint_dir / "best_val_ap.pt",
            )
            np.savez(
                candidate_dir / "best_val_predictions.npz",
                risk_score=(val_score.astype(np.float32)),
                target=y_val,
                spoof_to_live=s2l_val,
                live_to_spoof=l2s_val,
            )
            print("  -> NEW BEST")
        else:
            no_improve += 1
        if no_improve >= args.early_stop_patience:
            print(f"[{name}] Early stopping.")
            break
    save_json(candidate_dir / "history.json", history)
    summary = {
        "candidate": name,
        "input_dim": int(x_train.shape[1]),
        "parameters": int(num_parameters),
        "best_epoch": int(best_epoch),
        "best_val_ap": float(best_ap),
        "best_val_auc": float(best_auc),
        "best_val_metrics": (best_metrics),
        "gate_calib_used": False,
    }
    save_json(candidate_dir / "summary.json", summary)
    return summary


# Main


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auth-gate-dir", required=True)
    parser.add_argument("--formal-split-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--ap-min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-full", action="store_true")
    args = parser.parse_args()
    seed_everything(args.seed)
    auth_dir = Path(args.auth_gate_dir)
    split_path = Path(args.formal_split_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print()
    print("=" * 110)
    print("G3_AUTH CANDIDATE TRAINING")
    print("=" * 110)
    print("Device:", device)

    # Load Auth Gate features
    x3 = np.load(auth_dir / "x3_auth.npy", mmap_mode="r")
    y3 = np.load(auth_dir / "stage3_auth_risk_target.npy").astype(np.uint8)
    s2l3 = np.load(auth_dir / "stage3_spoof_to_live_target.npy").astype(np.uint8)
    l2s3 = np.load(auth_dir / "stage3_live_to_spoof_target.npy").astype(np.uint8)
    original_index = np.load(auth_dir / "original_index.npy").astype(np.int64)
    n = len(original_index)
    if x3.shape != (n, 242):
        raise RuntimeError(f"Expected x3_auth [N,242], got {x3.shape}")

    # Feature schema
    with (auth_dir / "feature_schema.json").open("r", encoding="utf-8") as f:
        schema = json.load(f)
    if int(schema["stage3"]["dimension"]) != 242:
        raise RuntimeError("Unexpected Stage3 schema.")
    names = schema["stage3"]["feature_names"]

    # x3 layout:
    # 0:224   = stage3 fused
    # 224:230 = stage3 current state
    # 230:236 = stage2 previous state
    # 236:242 = transition

    # Load the SAME formal split used by G2
    split = np.load(split_path)
    train_rows = split["gate_train_rows"].astype(np.int64)
    val_rows = split["gate_val_rows"].astype(np.int64)
    calib_rows = split["gate_calib_rows"].astype(np.int64)
    if np.intersect1d(train_rows, val_rows).size:
        raise RuntimeError("Train/Val overlap.")
    if np.intersect1d(train_rows, calib_rows).size:
        raise RuntimeError("Train/Calib overlap.")
    if np.intersect1d(val_rows, calib_rows).size:
        raise RuntimeError("Val/Calib overlap.")
    print()
    print("=" * 110)
    print("SHARED FORMAL SPLIT")
    print("=" * 110)
    for name, rows in [
        ("Gate-Train", train_rows),
        ("Gate-Val", val_rows),
        ("Gate-Calib", calib_rows),
    ]:
        print(
            f"{name}: "
            f"samples={len(rows)}, "
            f"errors={int(y3[rows].sum())}, "
            f"S->L={int(s2l3[rows].sum())}, "
            f"L->S={int(l2s3[rows].sum())}"
        )
    print("Gate-Calib evaluation during candidate selection: DISABLED")

    # Val confidence baseline
    y_val = y3[val_rows]
    s2l_val = s2l3[val_rows]
    l2s_val = l2s3[val_rows]

    # Same confidence baseline as the K=2 validation:
    #
    #     -|p3 - tau3|
    #
    # In Formal K=3, tau3 is fold-specific.
    # x3_auth[:, 228] already stores the corresponding
    # fold-specific absolute distance for every OOF sample.
    confidence_score = -np.asarray(x3[val_rows, 228], dtype=np.float32)
    baseline = evaluate_scores(
        y=y_val, spoof_to_live=s2l_val, live_to_spoof=l2s_val, score=confidence_score
    )
    print()
    print("=" * 110)
    print("GATE-VAL CONFIDENCE BASELINE")
    print("=" * 110)
    print(
        "Stage3 DEV threshold mode:",
        "fold-specific OOF; absolute distance precomputed in x3_auth[:,228]",
    )
    print("Val AUC:", baseline["roc_auc"])
    print("Val AP:", baseline["average_precision"])
    print("S->L @0.5%:", baseline["risk_capture"]["0.005"]["spoof_to_live_recall"])
    print("S->L @5%:", baseline["risk_capture"]["0.050"]["spoof_to_live_recall"])
    save_json(output_dir / "confidence_baseline_val.json", baseline)

    # Candidate definitions
    candidates = [
        {
            "name": ("current_state_6d"),
            "indices": np.arange(224, 230),
            "hidden1": 32,
            "hidden2": 16,
        },
        {
            "name": ("current_transition_12d"),
            "indices": np.concatenate([np.arange(224, 230), np.arange(236, 242)]),
            "hidden1": 32,
            "hidden2": 16,
        },
        {
            "name": ("state_transition_all_18d"),
            "indices": np.arange(224, 242),
            "hidden1": 32,
            "hidden2": 16,
        },
    ]
    if args.include_full:
        candidates.append(
            {
                "name": ("full_242d"),
                "indices": np.arange(0, 242),
                "hidden1": 64,
                "hidden2": 32,
            }
        )

    # Train
    summaries = []
    for candidate in candidates:
        # Reset random state so model comparisons
        # are reproducible.
        seed_everything(args.seed)
        indices = candidate["indices"]
        x_train_raw = np.asarray(x3[train_rows][:, indices], dtype=np.float32)
        x_val_raw = np.asarray(x3[val_rows][:, indices], dtype=np.float32)
        summary = train_candidate(
            name=(candidate["name"]),
            x_train_raw=(x_train_raw),
            x_val_raw=(x_val_raw),
            y_train=(y3[train_rows]),
            y_val=(y_val),
            s2l_val=(s2l_val),
            l2s_val=(l2s_val),
            feature_names=[names[i] for i in indices],
            hidden1=(candidate["hidden1"]),
            hidden2=(candidate["hidden2"]),
            dropout=(args.dropout),
            output_dir=(output_dir),
            device=(device),
            args=(args),
        )
        summaries.append(summary)

    # Comparison
    comparison = []
    comparison.append(
        {
            "candidate": ("confidence_baseline"),
            "input_dim": 1,
            "parameters": 0,
            "best_epoch": None,
            "val_ap": float(baseline["average_precision"]),
            "val_auc": float(baseline["roc_auc"]),
            "error_recall_005": (baseline["risk_capture"]["0.005"]["error_recall"]),
            "s2l_recall_005": (
                baseline["risk_capture"]["0.005"]["spoof_to_live_recall"]
            ),
            "error_recall_050": (baseline["risk_capture"]["0.050"]["error_recall"]),
            "s2l_recall_050": (
                baseline["risk_capture"]["0.050"]["spoof_to_live_recall"]
            ),
        }
    )
    for item in summaries:
        metrics = item["best_val_metrics"]
        comparison.append(
            {
                "candidate": (item["candidate"]),
                "input_dim": (item["input_dim"]),
                "parameters": (item["parameters"]),
                "best_epoch": (item["best_epoch"]),
                "val_ap": (item["best_val_ap"]),
                "val_auc": (item["best_val_auc"]),
                "error_recall_005": (metrics["risk_capture"]["0.005"]["error_recall"]),
                "s2l_recall_005": (
                    metrics["risk_capture"]["0.005"]["spoof_to_live_recall"]
                ),
                "error_recall_050": (metrics["risk_capture"]["0.050"]["error_recall"]),
                "s2l_recall_050": (
                    metrics["risk_capture"]["0.050"]["spoof_to_live_recall"]
                ),
            }
        )
    save_json(output_dir / "candidate_comparison.json", comparison)
    print()
    print("=" * 110)
    print("G3_AUTH CANDIDATE COMPARISON")
    print("=" * 110)
    header = (
        f"{'Candidate':30s}"
        f"{'Dim':>6s}"
        f"{'Params':>10s}"
        f"{'Epoch':>8s}"
        f"{'AP':>12s}"
        f"{'AUC':>12s}"
        f"{'Err@0.5':>12s}"
        f"{'S2L@0.5':>12s}"
        f"{'Err@5':>10s}"
        f"{'S2L@5':>10s}"
    )
    print(header)
    for row in comparison:
        epoch = "-" if row["best_epoch"] is None else str(row["best_epoch"])
        print(
            f"{row['candidate']:30s}"
            f"{row['input_dim']:6d}"
            f"{row['parameters']:10d}"
            f"{epoch:>8s}"
            f"{row['val_ap']:12.6f}"
            f"{row['val_auc']:12.6f}"
            f"{row['error_recall_005']:12.4f}"
            f"{row['s2l_recall_005']:12.4f}"
            f"{row['error_recall_050']:10.4f}"
            f"{row['s2l_recall_050']:10.4f}"
        )
    print()
    print("Gate-Calib has NOT been evaluated.")
    print("Do not calibrate tau_3_auth until the G3_auth structure is locked.")


if __name__ == "__main__":
    main()
