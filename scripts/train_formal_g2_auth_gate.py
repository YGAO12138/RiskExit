from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import average_precision_score, roc_auc_score

from torch.utils.data import DataLoader, TensorDataset

from tqdm.auto import tqdm


# Project root

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.auth_risk_gate import AuthRiskGate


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


# Dataset fingerprints


def hash_int_array(array: np.ndarray) -> str:
    array = np.ascontiguousarray(array, dtype=np.int64)
    return hashlib.sha256(array.tobytes()).hexdigest()


def hash_string_array(array: np.ndarray) -> str:
    text = "\n".join(np.asarray(array, dtype=str).tolist())
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Shared formal subject split


def create_or_load_subject_split(
    *,
    split_path: Path,
    subjects: np.ndarray,
    original_index: np.ndarray,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    calib_ratio: float,
):
    ratio_sum = train_ratio + val_ratio + calib_ratio
    if not np.isclose(ratio_sum, 1.0):
        raise ValueError("train/val/calib ratios must sum to 1.")
    split_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = split_path.with_suffix(".json")
    num_samples = len(subjects)
    index_hash = hash_int_array(original_index)
    subject_hash = hash_string_array(subjects)

    # Load existing formal split
    if split_path.exists():
        print("[Formal Split] Loading existing split:")
        print(split_path)
        split = np.load(split_path)
        train_rows = split["gate_train_rows"].astype(np.int64)
        val_rows = split["gate_val_rows"].astype(np.int64)
        calib_rows = split["gate_calib_rows"].astype(np.int64)
        if not manifest_path.exists():
            raise RuntimeError(
                f"Split exists but split manifest is missing:\n{manifest_path}"
            )
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest["original_index_sha256"] != index_hash:
            raise RuntimeError(
                "Existing split belongs to a different original_index ordering."
            )
        if manifest["subject_sequence_sha256"] != subject_hash:
            raise RuntimeError(
                "Existing split belongs to a different subject ordering."
            )

    # Create new split
    #
    # IMPORTANT:
    # Split depends ONLY on subject_id + random seed.
    # It does not inspect labels/errors.
    else:
        print("[Formal Split] Creating new subject-disjoint split.")
        unique_subjects = np.unique(subjects.astype(str))
        num_subjects = len(unique_subjects)
        rng = np.random.default_rng(seed)
        permutation = rng.permutation(num_subjects)
        shuffled_subjects = unique_subjects[permutation]
        n_train_subjects = int(round(num_subjects * train_ratio))
        n_val_subjects = int(round(num_subjects * val_ratio))
        n_calib_subjects = num_subjects - n_train_subjects - n_val_subjects
        if min(n_train_subjects, n_val_subjects, n_calib_subjects) <= 0:
            raise RuntimeError("Invalid subject split sizes.")
        train_subjects = shuffled_subjects[:n_train_subjects]
        val_start = n_train_subjects
        val_end = n_train_subjects + n_val_subjects
        val_subjects = shuffled_subjects[val_start:val_end]
        calib_subjects = shuffled_subjects[val_end:]
        train_rows = np.flatnonzero(np.isin(subjects, train_subjects)).astype(np.int64)
        val_rows = np.flatnonzero(np.isin(subjects, val_subjects)).astype(np.int64)
        calib_rows = np.flatnonzero(np.isin(subjects, calib_subjects)).astype(np.int64)
        np.savez(
            split_path,
            gate_train_rows=(train_rows),
            gate_val_rows=(val_rows),
            gate_calib_rows=(calib_rows),
            seed=np.asarray([seed], dtype=np.int64),
        )
        manifest = {
            "experiment": ("formal_shared_gate_subject_split"),
            "seed": int(seed),
            "train_ratio_subjects": float(train_ratio),
            "val_ratio_subjects": float(val_ratio),
            "calib_ratio_subjects": float(calib_ratio),
            "num_samples": int(num_samples),
            "num_subjects": int(num_subjects),
            "original_index_sha256": (index_hash),
            "subject_sequence_sha256": (subject_hash),
        }
        save_json(manifest_path, manifest)

    # Integrity checks
    for split_name, rows in [
        ("Train", train_rows),
        ("Val", val_rows),
        ("Calib", calib_rows),
    ]:
        if len(rows) == 0:
            raise RuntimeError(f"{split_name} split is empty.")
        if rows.min() < 0 or rows.max() >= num_samples:
            raise RuntimeError(f"{split_name} row index out of range.")
    if np.intersect1d(train_rows, val_rows).size:
        raise RuntimeError("Train / Val row overlap.")
    if np.intersect1d(train_rows, calib_rows).size:
        raise RuntimeError("Train / Calib row overlap.")
    if np.intersect1d(val_rows, calib_rows).size:
        raise RuntimeError("Val / Calib row overlap.")
    all_rows = np.concatenate([train_rows, val_rows, calib_rows])
    if len(np.unique(all_rows)) != num_samples:
        raise RuntimeError("Formal split does not cover all OOF rows exactly once.")
    train_subject_set = set(subjects[train_rows])
    val_subject_set = set(subjects[val_rows])
    calib_subject_set = set(subjects[calib_rows])
    if train_subject_set & val_subject_set:
        raise RuntimeError("Train / Val subject leakage.")
    if train_subject_set & calib_subject_set:
        raise RuntimeError("Train / Calib subject leakage.")
    if val_subject_set & calib_subject_set:
        raise RuntimeError("Val / Calib subject leakage.")
    return (
        train_rows,
        val_rows,
        calib_rows,
        train_subject_set,
        val_subject_set,
        calib_subject_set,
    )


# Standardization


def fit_standardizer(x_train: np.ndarray):
    x_train = np.asarray(x_train, dtype=np.float32)

    # Avoid unnecessary full float64 copy.
    mean = np.mean(x_train, axis=0, dtype=np.float64).astype(np.float32)
    std = np.std(x_train, axis=0, dtype=np.float64).astype(np.float32)
    constant_mask = std < 1e-8
    std[constant_mask] = 1.0
    return (mean, std, constant_mask)


def standardize(x, mean, std):
    return ((np.asarray(x, dtype=np.float32) - mean[None, :]) / std[None, :]).astype(
        np.float32
    )


# Metrics


def safe_auc(y, score):
    y = np.asarray(y, dtype=np.uint8)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def safe_ap(y, score):
    y = np.asarray(y, dtype=np.uint8)
    if y.sum() <= 0:
        return float("nan")
    return float(average_precision_score(y, score))


def risk_capture(*, risk_target, spoof_to_live, live_to_spoof, score, fractions):
    risk_target = np.asarray(risk_target, dtype=np.uint8)
    spoof_to_live = np.asarray(spoof_to_live, dtype=np.uint8)
    live_to_spoof = np.asarray(live_to_spoof, dtype=np.uint8)
    score = np.asarray(score, dtype=np.float64)
    n = len(risk_target)
    order = np.argsort(-score, kind="stable")
    total_errors = int(risk_target.sum())
    total_s2l = int(spoof_to_live.sum())
    total_l2s = int(live_to_spoof.sum())
    result = {}
    for fraction in fractions:
        k = max(1, int(np.ceil(n * fraction)))
        selected = order[:k]
        selected_mask = np.zeros(n, dtype=bool)
        selected_mask[selected] = True
        exit_mask = ~selected_mask
        captured_errors = int(risk_target[selected].sum())
        captured_s2l = int(spoof_to_live[selected].sum())
        captured_l2s = int(live_to_spoof[selected].sum())
        residual_errors = int(risk_target[exit_mask].sum())
        residual_s2l = int(spoof_to_live[exit_mask].sum())
        key = f"{fraction:.3f}"
        result[key] = {
            "continue_fraction": float(fraction),
            "continue_samples": int(k),
            "exit_fraction": float(exit_mask.mean()),
            "error_recall": float(captured_errors / total_errors)
            if total_errors > 0
            else float("nan"),
            "spoof_to_live_recall": float(captured_s2l / total_s2l)
            if total_s2l > 0
            else float("nan"),
            "live_to_spoof_recall": float(captured_l2s / total_l2s)
            if total_l2s > 0
            else float("nan"),
            "risk_precision_in_continue": float(captured_errors / k),
            "residual_errors_in_exit": int(residual_errors),
            "residual_spoof_to_live_in_exit": int(residual_s2l),
        }
    return result


def evaluate_scores(*, y, spoof_to_live, live_to_spoof, score):
    y = np.asarray(y, dtype=np.uint8)
    score = np.asarray(score, dtype=np.float64)
    positive_rate = float(y.mean())
    ap = safe_ap(y, score)
    result = {
        "samples": int(len(y)),
        "errors": int(y.sum()),
        "positive_rate": (positive_rate),
        "roc_auc": safe_auc(y, score),
        "average_precision": (ap),
        "random_ap_baseline": (positive_rate),
        "ap_lift_over_random": float(ap / positive_rate)
        if positive_rate > 0
        else float("nan"),
    }
    result["risk_capture"] = risk_capture(
        risk_target=(y),
        spoof_to_live=(spoof_to_live),
        live_to_spoof=(live_to_spoof),
        score=(score),
        fractions=[0.005, 0.010, 0.020, 0.050, 0.100, 0.200],
    )
    return result


# Validation inference


@torch.inference_mode()
def predict_scores(*, model, loader, device):
    model.eval()
    scores = []
    targets = []
    for feature, target in loader:
        feature = feature.to(device, non_blocking=True)
        logit = model(feature)
        risk_score = torch.sigmoid(logit)
        scores.append(risk_score.cpu().numpy())
        targets.append(target.numpy())
    return (np.concatenate(scores), np.concatenate(targets))


# Main


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Formal-protocol training for G2_auth. "
            "Gate-Calib is NEVER used for checkpoint selection."
        )
    )
    parser.add_argument("--auth-gate-dir", type=str, required=True)
    parser.add_argument("--attribute-summary", type=str, required=True)
    parser.add_argument("--formal-split-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--calib-ratio", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--hidden-dim1", type=int, default=32)
    parser.add_argument("--hidden-dim2", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--ap-min-delta", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    seed_everything(args.seed)
    auth_dir = Path(args.auth_gate_dir)
    split_path = Path(args.formal_split_path)
    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print()
    print("=" * 110)
    print("FORMAL-PROTOCOL G2_AUTH TRAINING")
    print("=" * 110)
    print("Device:", device)

    # Load OOF Auth Gate data
    x2 = np.load(auth_dir / "x2_auth.npy", mmap_mode="r")
    y2 = np.load(auth_dir / "stage2_auth_risk_target.npy").astype(np.uint8)
    original_index = np.load(auth_dir / "original_index.npy").astype(np.int64)
    label = np.load(auth_dir / "label.npy").astype(np.uint8)

    # Formal K=3 canonical auxiliary Auth targets
    #
    # The K=2 pilot stored these arrays explicitly.
    # In the canonical K=3 dataset they are reconstructed
    # from the SAME locked Stage2 prediction already encoded
    # in x2_auth[:, 181]. This changes only data plumbing,
    # not the target definition or Gate method.
    #
    # label convention:
    #   0 = Live
    #   1 = Spoof
    stage2_predicted_spoof = (np.asarray(x2[:, 181], dtype=np.float32) >= 0.5).astype(
        np.uint8
    )
    spoof_to_live = ((label == 1) & (stage2_predicted_spoof == 0)).astype(np.uint8)
    live_to_spoof = ((label == 0) & (stage2_predicted_spoof == 1)).astype(np.uint8)
    num_samples = len(original_index)
    if x2.shape != (num_samples, 182):
        raise RuntimeError(f"Expected x2_auth [N,182], got {x2.shape}")
    for name, array in {
        "y2": y2,
        "spoof_to_live": spoof_to_live,
        "live_to_spoof": live_to_spoof,
        "label": label,
    }.items():
        if len(array) != num_samples:
            raise RuntimeError(f"{name} length mismatch.")

    # Metadata alignment / subjects
    metadata = pd.read_csv(args.attribute_summary)
    metadata_index = metadata["original_index"].to_numpy(dtype=np.int64)
    metadata_label = metadata["label"].to_numpy(dtype=np.uint8)
    if not np.array_equal(metadata_index, original_index):
        raise RuntimeError("Metadata original_index mismatch.")
    if not np.array_equal(metadata_label, label):
        raise RuntimeError("Metadata label mismatch.")
    subjects = metadata["subject_id"].astype(str).to_numpy()

    # Locked G2_auth feature schema
    #
    # K=2 -> K=3 does NOT change the Gate definition.
    # Formal K=3 simply aggregates OOF samples from three
    # Temporary-B folds. The last six dimensions keep exactly
    # the same semantics as in the validated pilot.
    state_feature_names = [
        "stage2_spoof_probability",
        "stage2_auth_logit",
        "stage2_normalized_binary_entropy",
        "stage2_signed_distance_to_dev_threshold",
        "stage2_absolute_distance_to_dev_threshold",
        "stage2_predicted_spoof",
    ]

    # Exact target-integrity check. The Stage2 Auth risk target
    # must still be 1 iff the locked Stage2 Auth prediction is
    # wrong.
    derived_y2 = (stage2_predicted_spoof != label).astype(np.uint8)
    if not np.array_equal(derived_y2, y2):
        mismatch = np.flatnonzero(derived_y2 != y2)
        raise RuntimeError(
            "Formal K3 Stage2 Auth target mismatch.\n"
            f"First mismatched canonical row: "
            f"{int(mismatch[0])}"
        )

    # In K=3, each OOF fold has its own Temporary-B DEV
    # threshold. The per-sample signed/absolute distance was
    # already computed with that fold-specific threshold during
    # Auth feature construction. Therefore no single scalar
    # stage2_dev_threshold is loaded here.

    # Formal Train / Val / Calib split
    (train_rows, val_rows, calib_rows, train_subjects, val_subjects, calib_subjects) = (
        create_or_load_subject_split(
            split_path=(split_path),
            subjects=(subjects),
            original_index=(original_index),
            seed=(args.seed),
            train_ratio=(args.train_ratio),
            val_ratio=(args.val_ratio),
            calib_ratio=(args.calib_ratio),
        )
    )

    # Split report
    #
    # We report counts only.
    # Calib scores are NOT evaluated.
    print()
    print("=" * 110)
    print("FORMAL SUBJECT SPLIT")
    print("=" * 110)
    for name, rows, subject_set in [
        ("Gate-Train", train_rows, train_subjects),
        ("Gate-Val", val_rows, val_subjects),
        ("Gate-Calib", calib_rows, calib_subjects),
    ]:
        print(
            f"{name}: "
            f"samples={len(rows)}, "
            f"subjects={len(subject_set)}, "
            f"errors={int(y2[rows].sum())}, "
            f"S->L={int(spoof_to_live[rows].sum())}, "
            f"L->S={int(live_to_spoof[rows].sum())}"
        )
    if int(y2[train_rows].sum()) == 0:
        raise RuntimeError("Gate-Train has zero Auth errors.")
    if int(y2[val_rows].sum()) == 0:
        raise RuntimeError("Gate-Val has zero Auth errors.")
    if int(y2[calib_rows].sum()) == 0:
        raise RuntimeError("Gate-Calib has zero Auth errors.")
    print()
    print("Subject overlap: 0")
    print("Gate-Calib evaluation during training: DISABLED")

    # Materialize LOCKED 6D features only
    x_train_raw = np.asarray(x2[train_rows, 176:182], dtype=np.float32)
    x_val_raw = np.asarray(x2[val_rows, 176:182], dtype=np.float32)
    y_train = y2[train_rows]
    y_val = y2[val_rows]
    s2l_val = spoof_to_live[val_rows]
    l2s_val = live_to_spoof[val_rows]

    # NOTE:
    # x_calib is deliberately NOT materialized here.
    # Gate-Calib will be consumed by a separate
    # threshold-calibration script later.

    # Standardize using Gate-Train ONLY
    (feature_mean, feature_std, constant_mask) = fit_standardizer(x_train_raw)
    x_train = standardize(x_train_raw, feature_mean, feature_std)
    x_val = standardize(x_val_raw, feature_mean, feature_std)
    constant_indices = np.flatnonzero(constant_mask).tolist()
    print()
    print("G2_auth input dim:", x_train.shape[1])
    print("Feature names:", state_feature_names)
    print("Constant features:", len(constant_indices))

    # Imbalance
    train_positives = int(y_train.sum())
    train_negatives = int(len(y_train) - train_positives)
    pos_weight_value = train_negatives / train_positives
    print()
    print("Train positives:", train_positives)
    print("Train negatives:", train_negatives)
    print("BCE pos_weight:", pos_weight_value)

    # No-training confidence baseline
    # on Gate-Val ONLY

    # Same no-training confidence baseline as K=2:
    #
    #     risk_conf = -|p2 - tau2|
    #
    # Formal K=3 uses fold-specific tau2. x2_auth[:,180]
    # already stores |p2 - tau2_fold| for each OOF sample.
    # Hence this is mathematically the same baseline, with the
    # correct threshold for every sample.
    val_confidence_risk = -np.asarray(x2[val_rows, 180], dtype=np.float32)
    confidence_val_metrics = evaluate_scores(
        y=(y_val),
        spoof_to_live=(s2l_val),
        live_to_spoof=(l2s_val),
        score=(val_confidence_risk),
    )
    save_json(output_dir / "val_confidence_baseline.json", confidence_val_metrics)
    print()
    print("=" * 110)
    print("GATE-VAL CONFIDENCE BASELINE")
    print("=" * 110)
    print("ROC-AUC:", confidence_val_metrics["roc_auc"])
    print("AP:", confidence_val_metrics["average_precision"])
    print(
        "S->L Recall @0.5%:",
        confidence_val_metrics["risk_capture"]["0.005"]["spoof_to_live_recall"],
    )
    print(
        "S->L Recall @5%:",
        confidence_val_metrics["risk_capture"]["0.050"]["spoof_to_live_recall"],
    )

    # Datasets
    train_dataset = TensorDataset(
        torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.float32))
    )
    val_dataset = TensorDataset(
        torch.from_numpy(x_val), torch.from_numpy(y_val.astype(np.float32))
    )
    loader_common = {
        "batch_size": (args.batch_size),
        "num_workers": (args.num_workers),
        "pin_memory": (device.type == "cuda"),
        "drop_last": False,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_common)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_common)

    # Locked G2_auth architecture
    model = AuthRiskGate(
        input_dim=6,
        hidden_dim1=(args.hidden_dim1),
        hidden_dim2=(args.hidden_dim2),
        dropout=(args.dropout),
    ).to(device)
    num_parameters = sum(parameter.numel() for parameter in model.parameters())
    print()
    print("=" * 110)
    print("LOCKED G2_AUTH MODEL")
    print("=" * 110)
    print("Architecture:", f"6 -> {args.hidden_dim1} -> {args.hidden_dim2} -> 1")
    print("Parameters:", num_parameters)

    # Loss / optimizer
    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=(pos_weight))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=(args.lr), weight_decay=(args.weight_decay)
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5
    )

    # Training
    best_val_ap = -float("inf")
    best_val_auc = -float("inf")
    best_epoch = -1
    best_metrics = None
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        num_train_samples = 0
        progress = tqdm(
            train_loader, desc=(f"G2_auth Epoch {epoch:02d}"), dynamic_ncols=True
        )
        for feature, target in progress:
            feature = feature.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logit = model(feature)
            loss = criterion(logit, target)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite G2_auth loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=(args.grad_clip)
            )
            optimizer.step()
            batch_size = int(target.shape[0])
            running_loss += float(loss.item()) * batch_size
            num_train_samples += batch_size
            progress.set_postfix(loss=(f"{loss.item():.6f}"))
        train_loss = running_loss / num_train_samples

        # Gate-Val ONLY
        (val_score, val_target_check) = predict_scores(
            model=model, loader=val_loader, device=device
        )
        if not np.array_equal(val_target_check.astype(np.uint8), y_val):
            raise RuntimeError("Validation target ordering mismatch.")
        val_metrics = evaluate_scores(
            y=(y_val),
            spoof_to_live=(s2l_val),
            live_to_spoof=(l2s_val),
            score=(val_score),
        )
        val_ap = float(val_metrics["average_precision"])
        val_auc = float(val_metrics["roc_auc"])
        scheduler.step(val_ap)
        capture005 = val_metrics["risk_capture"]["0.005"]
        capture050 = val_metrics["risk_capture"]["0.050"]
        history.append(
            {
                "epoch": int(epoch),
                "train_loss": float(train_loss),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "val_metrics": (val_metrics),
                "seconds": float(time.time() - epoch_start),
            }
        )
        print(
            f"[G2_auth] "
            f"Epoch={epoch:02d} "
            f"Loss={train_loss:.6f} "
            f"Val-AUC={val_auc:.6f} "
            f"Val-AP={val_ap:.6f} "
            f"Err@0.5%="
            f"{capture005['error_recall']:.4f} "
            f"S2L@0.5%="
            f"{capture005['spoof_to_live_recall']:.4f} "
            f"Err@5%="
            f"{capture050['error_recall']:.4f} "
            f"S2L@5%="
            f"{capture050['spoof_to_live_recall']:.4f}"
        )

        # Checkpoint selection:
        #
        # Primary: maximum Gate-Val AP
        # Tie: higher Gate-Val ROC-AUC
        #
        # Gate-Calib is never touched.
        improved = False
        if val_ap > best_val_ap + args.ap_min_delta:
            improved = True
        elif abs(val_ap - best_val_ap) <= args.ap_min_delta and val_auc > best_val_auc:
            improved = True
        if improved:
            best_val_ap = val_ap
            best_val_auc = val_auc
            best_epoch = int(epoch)
            best_metrics = val_metrics
            epochs_without_improvement = 0
            checkpoint = {
                "experiment": ("formal_g2_auth_gate"),
                "protocol": ("subject_disjoint_train_val_calib"),
                "pilot_data": bool("fold0_pilot" in str(auth_dir)),
                "epoch": int(epoch),
                "model": (model.state_dict()),
                "architecture": {
                    "input_dim": 6,
                    "hidden_dim1": int(args.hidden_dim1),
                    "hidden_dim2": int(args.hidden_dim2),
                    "dropout": float(args.dropout),
                    "num_parameters": int(num_parameters),
                },
                "feature_names": (state_feature_names),
                "feature_mean": feature_mean.tolist(),
                "feature_std": feature_std.tolist(),
                "constant_feature_indices": (constant_indices),
                "target_definition": ("1 iff Stage2 Auth prediction is incorrect"),
                "loss": ("BCEWithLogitsLoss"),
                "pos_weight": float(pos_weight_value),
                "score_semantics": ("uncalibrated Stage2 Auth current-risk score"),
                "checkpoint_selection": (
                    "maximum Gate-Val AP; tie-break by Gate-Val ROC-AUC"
                ),
                "gate_calib_used_for_training": False,
                "stage2_dev_threshold_mode": (
                    "fold_specific_oof_precomputed_in_features"
                ),
                "confidence_baseline_definition": (
                    "-x2_auth[:,180] = -|stage2_score - fold_specific_dev_threshold|"
                ),
                "formal_split_path": str(split_path),
                "val_metrics": (val_metrics),
            }
            torch.save(checkpoint, checkpoint_dir / "best_val_ap.pt")

            # Save best validation ranking scores
            # for reproducibility / diagnostics.
            np.savez(
                output_dir / "best_val_predictions.npz",
                rows=(val_rows),
                original_index=(original_index[val_rows]),
                target=(y_val),
                spoof_to_live=(s2l_val),
                live_to_spoof=(l2s_val),
                risk_score=(val_score.astype(np.float32)),
            )
            print("  -> NEW BEST VAL CHECKPOINT")
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= args.early_stop_patience:
            print("[G2_auth] Early stopping.")
            break

    # Save history
    save_json(output_dir / "history.json", history)

    # Final protocol summary
    split_summary = {
        "gate_train": {
            "samples": int(len(train_rows)),
            "subjects": int(len(train_subjects)),
            "errors": int(y2[train_rows].sum()),
            "spoof_to_live": int(spoof_to_live[train_rows].sum()),
            "live_to_spoof": int(live_to_spoof[train_rows].sum()),
        },
        "gate_val": {
            "samples": int(len(val_rows)),
            "subjects": int(len(val_subjects)),
            "errors": int(y2[val_rows].sum()),
            "spoof_to_live": int(spoof_to_live[val_rows].sum()),
            "live_to_spoof": int(live_to_spoof[val_rows].sum()),
        },
        "gate_calib": {
            "samples": int(len(calib_rows)),
            "subjects": int(len(calib_subjects)),
            "errors": int(y2[calib_rows].sum()),
            "spoof_to_live": int(spoof_to_live[calib_rows].sum()),
            "live_to_spoof": int(live_to_spoof[calib_rows].sum()),
            "performance_evaluated_during_training": False,
        },
    }
    summary = {
        "experiment": ("formal_g2_auth_gate"),
        "input_features": (state_feature_names),
        "architecture": (f"6->{args.hidden_dim1}->{args.hidden_dim2}->1"),
        "parameters": int(num_parameters),
        "best_epoch": int(best_epoch),
        "best_val_average_precision": float(best_val_ap),
        "best_val_roc_auc": float(best_val_auc),
        "best_val_metrics": (best_metrics),
        "confidence_baseline_val": (confidence_val_metrics),
        "split_summary": (split_summary),
        "gate_calib_used_for_training": False,
        "stage2_dev_threshold_mode": ("fold_specific_oof_precomputed_in_features"),
        "confidence_baseline_definition": (
            "-x2_auth[:,180] = -|stage2_score - fold_specific_dev_threshold|"
        ),
        "next_step": (
            "Use best_val_ap.pt on Gate-Calib "
            "to calibrate tau_2_auth in a "
            "separate script."
        ),
    }
    save_json(output_dir / "training_summary.json", summary)
    print()
    print("=" * 110)
    print("FORMAL-PROTOCOL G2_AUTH TRAINING COMPLETE")
    print("=" * 110)
    print("Best epoch:", best_epoch)
    print("Best Gate-Val AP:", best_val_ap)
    print("Best Gate-Val AUC:", best_val_auc)
    print(
        "Confidence baseline Gate-Val AP:", confidence_val_metrics["average_precision"]
    )
    print()
    print("Gate-Calib performance evaluated:", False)
    print("Best checkpoint:", checkpoint_dir / "best_val_ap.pt")
    print("Formal split:", split_path)
    print("Summary:", output_dir / "training_summary.json")
    print()
    print("IMPORTANT:")
    print("Do NOT evaluate/tune tau_2_auth here.")
    print("Threshold calibration is the next separate step on Gate-Calib only.")


if __name__ == "__main__":
    main()
