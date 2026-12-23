from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, TensorDataset


# ==========================================================
# Project root
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.auth_risk_gate import AuthRiskGate


# ==========================================================
# IO
# ==========================================================


def save_json(path: Path, obj):

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_checkpoint(path: Path):

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")

    if not isinstance(checkpoint, dict):
        raise RuntimeError("Checkpoint must be a dict.")

    return checkpoint


# ==========================================================
# Standardization
# ==========================================================


def standardize(x, mean, std):

    return (
        (np.asarray(x, dtype=np.float32) - np.asarray(mean, dtype=np.float32)[None, :])
        / np.asarray(std, dtype=np.float32)[None, :]
    ).astype(np.float32)


# ==========================================================
# Inference
# ==========================================================


@torch.inference_mode()
def predict_scores(*, model, x, device, batch_size):

    dataset = TensorDataset(torch.from_numpy(x))

    loader = DataLoader(
        dataset,
        batch_size=(batch_size),
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    scores = []

    model.eval()

    for (feature,) in loader:
        feature = feature.to(device, non_blocking=True)

        logit = model(feature)

        score = torch.sigmoid(logit)

        scores.append(score.cpu().numpy())

    return np.concatenate(scores).astype(np.float32)


# ==========================================================
# Threshold evaluation
# ==========================================================


def evaluate_threshold(
    *, threshold, risk_score, risk_target, spoof_to_live, live_to_spoof, auth_prediction
):
    """
    Deployment semantics:

        risk < threshold  => Exit
        risk >= threshold => Continue
    """

    risk_score = np.asarray(risk_score, dtype=np.float64)

    risk_target = np.asarray(risk_target, dtype=np.uint8)

    spoof_to_live = np.asarray(spoof_to_live, dtype=np.uint8)

    live_to_spoof = np.asarray(live_to_spoof, dtype=np.uint8)

    auth_prediction = np.asarray(auth_prediction, dtype=np.uint8)

    continue_mask = risk_score >= float(threshold)

    exit_mask = ~continue_mask

    total_errors = int(risk_target.sum())

    total_s2l = int(spoof_to_live.sum())

    total_l2s = int(live_to_spoof.sum())

    captured_errors = int(risk_target[continue_mask].sum())

    captured_s2l = int(spoof_to_live[continue_mask].sum())

    captured_l2s = int(live_to_spoof[continue_mask].sum())

    residual_errors = int(risk_target[exit_mask].sum())

    residual_s2l = int(spoof_to_live[exit_mask].sum())

    residual_l2s = int(live_to_spoof[exit_mask].sum())

    predicted_live = auth_prediction == 0

    predicted_spoof = auth_prediction == 1

    pred_live_count = int(predicted_live.sum())

    pred_spoof_count = int(predicted_spoof.sum())

    pred_live_exit = int((predicted_live & exit_mask).sum())

    pred_spoof_exit = int((predicted_spoof & exit_mask).sum())

    continue_count = int(continue_mask.sum())

    exit_count = int(exit_mask.sum())

    return {
        "threshold": float(threshold),
        "samples": int(len(risk_score)),
        "continue_samples": (continue_count),
        "continue_fraction": float(continue_count / len(risk_score)),
        "exit_samples": (exit_count),
        "exit_fraction": float(exit_count / len(risk_score)),
        "captured_errors": (captured_errors),
        "error_recall": float(captured_errors / total_errors)
        if total_errors > 0
        else float("nan"),
        "captured_spoof_to_live": (captured_s2l),
        "spoof_to_live_recall": float(captured_s2l / total_s2l)
        if total_s2l > 0
        else float("nan"),
        "captured_live_to_spoof": (captured_l2s),
        "live_to_spoof_recall": float(captured_l2s / total_l2s)
        if total_l2s > 0
        else float("nan"),
        "risk_precision_in_continue": float(captured_errors / continue_count)
        if continue_count > 0
        else float("nan"),
        "residual_errors_in_exit": (residual_errors),
        "residual_spoof_to_live_in_exit": (residual_s2l),
        "residual_live_to_spoof_in_exit": (residual_l2s),
        "predicted_live_samples": (pred_live_count),
        "predicted_live_exit_fraction": float(pred_live_exit / pred_live_count)
        if pred_live_count > 0
        else float("nan"),
        "predicted_spoof_samples": (pred_spoof_count),
        "predicted_spoof_exit_fraction": float(pred_spoof_exit / pred_spoof_count)
        if pred_spoof_count > 0
        else float("nan"),
    }


# ==========================================================
# Recall-constrained threshold
# ==========================================================


def threshold_for_s2l_recall(*, risk_score, spoof_to_live, target_recall):
    """
    Find the largest threshold that captures at least
    target_recall of S->L samples.

    Since Continue iff score >= threshold, this maximizes
    exits under the S->L recall constraint.
    """

    if not (0.0 < target_recall <= 1.0):
        raise ValueError("target_recall must be in (0,1].")

    positive_scores = np.asarray(risk_score[spoof_to_live == 1], dtype=np.float64)

    num_positive = len(positive_scores)

    if num_positive == 0:
        raise RuntimeError("Gate-Calib contains no Spoof->Live errors.")

    positive_scores = np.sort(positive_scores)[::-1]

    required_capture = int(math.ceil(target_recall * num_positive))

    required_capture = min(max(required_capture, 1), num_positive)

    threshold = float(positive_scores[required_capture - 1])

    return (threshold, required_capture, num_positive)


# ==========================================================
# Continue-budget diagnostics
# ==========================================================


def threshold_for_continue_budget(*, risk_score, continue_fraction):

    if not (0.0 < continue_fraction <= 1.0):
        raise ValueError("continue_fraction must be in (0,1].")

    scores = np.sort(np.asarray(risk_score, dtype=np.float64))[::-1]

    k = max(1, int(math.ceil(len(scores) * continue_fraction)))

    return float(scores[k - 1])


# ==========================================================
# Main
# ==========================================================


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Calibrate tau_2_auth using Gate-Calib only. "
            "The G2_auth checkpoint is frozen."
        )
    )

    parser.add_argument("--auth-gate-dir", type=str, required=True)

    parser.add_argument("--checkpoint", type=str, required=True)

    parser.add_argument("--formal-split-path", type=str, required=True)

    parser.add_argument("--output-dir", type=str, required=True)

    parser.add_argument("--target-s2l-recall", type=float, default=1.0)

    parser.add_argument("--batch-size", type=int, default=4096)

    args = parser.parse_args()

    auth_dir = Path(args.auth_gate_dir)

    checkpoint_path = Path(args.checkpoint)

    split_path = Path(args.formal_split_path)

    output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print()

    print("=" * 110)

    print("G2_AUTH THRESHOLD CALIBRATION")

    print("=" * 110)

    print("Device:", device)

    print("Checkpoint:", checkpoint_path)

    print("Target S->L recall:", args.target_s2l_recall)

    # ======================================================
    # Load frozen checkpoint
    # ======================================================

    checkpoint = load_checkpoint(checkpoint_path)

    if checkpoint.get("experiment") != "formal_g2_auth_gate":
        raise RuntimeError("Expected formal_g2_auth_gate checkpoint.")

    if bool(checkpoint.get("gate_calib_used_for_training", True)):
        raise RuntimeError("Checkpoint indicates Gate-Calib was used during training.")

    architecture = checkpoint["architecture"]

    if int(architecture["input_dim"]) != 6:
        raise RuntimeError("Expected locked G2_auth input_dim=6.")

    # ======================================================
    # Load data
    # ======================================================

    x2 = np.load(auth_dir / "x2_auth.npy", mmap_mode="r")

    risk_target = np.load(auth_dir / "stage2_auth_risk_target.npy").astype(np.uint8)

    label = np.load(auth_dir / "label.npy").astype(np.uint8)

    original_index = np.load(auth_dir / "original_index.npy").astype(np.int64)

    num_samples = len(original_index)

    if x2.shape != (num_samples, 182):
        raise RuntimeError(f"x2_auth shape mismatch: {x2.shape}")

    if len(risk_target) != num_samples:
        raise RuntimeError("stage2_auth_risk_target length mismatch.")

    if len(label) != num_samples:
        raise RuntimeError("label length mismatch.")

    if not np.isin(label, [0, 1]).all():
        raise RuntimeError("label.npy must contain only 0=Live / 1=Spoof.")

    # ======================================================
    # Formal K=3 canonical-data reconstruction
    #
    # x2_auth[:,181] is the frozen OOF Stage2
    # predicted_spoof feature.  In K=3, the three folds use
    # different DEV thresholds, so prediction/error-type
    # auxiliary arrays are reconstructed sample-wise from the
    # already precomputed canonical feature instead of relying
    # on old single-threshold helper files.
    # ======================================================

    auth_prediction = (np.asarray(x2[:, 181], dtype=np.float32) >= 0.5).astype(np.uint8)

    spoof_to_live = ((label == 1) & (auth_prediction == 0)).astype(np.uint8)

    live_to_spoof = ((label == 0) & (auth_prediction == 1)).astype(np.uint8)

    derived_risk_target = (auth_prediction != label).astype(np.uint8)

    if not np.array_equal(derived_risk_target, risk_target):
        mismatch = np.flatnonzero(derived_risk_target != risk_target)

        raise RuntimeError(
            "Formal K3 Stage2 Auth target mismatch.\n"
            f"First mismatched canonical row: {int(mismatch[0])}"
        )

    if not np.array_equal(
        (spoof_to_live + live_to_spoof).astype(np.uint8), risk_target
    ):
        raise RuntimeError("Stage2 Auth error-type reconstruction mismatch.")

    print()

    print("Formal K3 Stage2 prediction/error reconstruction: VERIFIED")

    print("All Stage2 Auth errors:", int(risk_target.sum()))

    print("All Stage2 S->L:", int(spoof_to_live.sum()))

    print("All Stage2 L->S:", int(live_to_spoof.sum()))

    # ======================================================
    # Load FIXED formal split
    # ======================================================

    split = np.load(split_path)

    train_rows = split["gate_train_rows"].astype(np.int64)

    val_rows = split["gate_val_rows"].astype(np.int64)

    calib_rows = split["gate_calib_rows"].astype(np.int64)

    if np.intersect1d(train_rows, calib_rows).size:
        raise RuntimeError("Train / Calib overlap.")

    if np.intersect1d(val_rows, calib_rows).size:
        raise RuntimeError("Val / Calib overlap.")

    print()

    print("Gate-Calib samples:", len(calib_rows))

    print("Gate-Calib errors:", int(risk_target[calib_rows].sum()))

    print("Gate-Calib S->L:", int(spoof_to_live[calib_rows].sum()))

    print("Gate-Calib L->S:", int(live_to_spoof[calib_rows].sum()))

    # ======================================================
    # Materialize only 6 locked features
    # ======================================================

    x_calib_raw = np.asarray(x2[calib_rows, 176:182], dtype=np.float32)

    feature_mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)

    feature_std = np.asarray(checkpoint["feature_std"], dtype=np.float32)

    if feature_mean.shape != (6,):
        raise RuntimeError("Checkpoint feature_mean shape mismatch.")

    if feature_std.shape != (6,):
        raise RuntimeError("Checkpoint feature_std shape mismatch.")

    x_calib = standardize(x_calib_raw, feature_mean, feature_std)

    # ======================================================
    # Frozen G2_auth
    # ======================================================

    model = AuthRiskGate(
        input_dim=6,
        hidden_dim1=int(architecture["hidden_dim1"]),
        hidden_dim2=int(architecture["hidden_dim2"]),
        dropout=float(architecture["dropout"]),
    ).to(device)

    model.load_state_dict(checkpoint["model"], strict=True)

    model.eval()

    # ======================================================
    # Calib inference
    # ======================================================

    calib_score = predict_scores(
        model=model, x=x_calib, device=device, batch_size=(args.batch_size)
    )

    if not np.isfinite(calib_score).all():
        raise RuntimeError("Non-finite Gate-Calib scores.")

    y_calib = risk_target[calib_rows]

    s2l_calib = spoof_to_live[calib_rows]

    l2s_calib = live_to_spoof[calib_rows]

    pred_calib = auth_prediction[calib_rows]

    # ======================================================
    # Save raw calibration scores
    # ======================================================

    np.savez(
        output_dir / "g2_auth_gate_calib_scores.npz",
        rows=(calib_rows),
        original_index=(original_index[calib_rows]),
        risk_score=(calib_score),
        auth_risk_target=(y_calib),
        spoof_to_live=(s2l_calib),
        live_to_spoof=(l2s_calib),
        auth_prediction=(pred_calib),
    )

    # ======================================================
    # Recall-constrained operating points
    # ======================================================

    target_recalls = [0.90, 0.95, 0.98, 1.00]

    if args.target_s2l_recall not in target_recalls:
        target_recalls.append(float(args.target_s2l_recall))

    target_recalls = sorted(set(target_recalls))

    recall_rows = []

    for target_recall in target_recalls:
        (threshold, required_capture, total_s2l) = threshold_for_s2l_recall(
            risk_score=(calib_score),
            spoof_to_live=(s2l_calib),
            target_recall=(target_recall),
        )

        metrics = evaluate_threshold(
            threshold=(threshold),
            risk_score=(calib_score),
            risk_target=(y_calib),
            spoof_to_live=(s2l_calib),
            live_to_spoof=(l2s_calib),
            auth_prediction=(pred_calib),
        )

        metrics["requested_s2l_recall"] = float(target_recall)

        metrics["required_s2l_capture"] = int(required_capture)

        metrics["total_s2l"] = int(total_s2l)

        recall_rows.append(metrics)

    recall_frame = pd.DataFrame(recall_rows)

    recall_frame.to_csv(
        output_dir / "s2l_recall_constrained_operating_points.csv", index=False
    )

    # ======================================================
    # Fixed continue-budget diagnostics
    # ======================================================

    budget_rows = []

    for fraction in [0.005, 0.010, 0.020, 0.050, 0.100, 0.200]:
        threshold = threshold_for_continue_budget(
            risk_score=(calib_score), continue_fraction=(fraction)
        )

        metrics = evaluate_threshold(
            threshold=(threshold),
            risk_score=(calib_score),
            risk_target=(y_calib),
            spoof_to_live=(s2l_calib),
            live_to_spoof=(l2s_calib),
            auth_prediction=(pred_calib),
        )

        metrics["requested_continue_fraction"] = float(fraction)

        budget_rows.append(metrics)

    budget_frame = pd.DataFrame(budget_rows)

    budget_frame.to_csv(
        output_dir / "continue_budget_operating_points.csv", index=False
    )

    # ======================================================
    # Select calibrated threshold
    # ======================================================

    (selected_threshold, selected_required_capture, total_s2l) = (
        threshold_for_s2l_recall(
            risk_score=(calib_score),
            spoof_to_live=(s2l_calib),
            target_recall=(args.target_s2l_recall),
        )
    )

    selected_metrics = evaluate_threshold(
        threshold=(selected_threshold),
        risk_score=(calib_score),
        risk_target=(y_calib),
        spoof_to_live=(s2l_calib),
        live_to_spoof=(l2s_calib),
        auth_prediction=(pred_calib),
    )

    selected = {
        "experiment": ("g2_auth_threshold_calibration"),
        "checkpoint": str(checkpoint_path),
        "formal_split_path": str(split_path),
        "formal_k3_data_interface": (
            "Stage2 prediction reconstructed from "
            "x2_auth[:,181]; S->L/L->S reconstructed from "
            "label.npy; stage2_auth_risk_target verified exactly"
        ),
        "selection_rule": (
            "largest threshold / maximum exit rate "
            "subject to Gate-Calib Spoof->Live "
            "recall constraint"
        ),
        "deployment_rule": (
            "Exit iff r2_auth < tau2_auth; Continue iff r2_auth >= tau2_auth"
        ),
        "target_spoof_to_live_recall": float(args.target_s2l_recall),
        "required_spoof_to_live_capture": int(selected_required_capture),
        "total_calib_spoof_to_live": int(total_s2l),
        "tau2_auth": float(selected_threshold),
        "calib_metrics": (selected_metrics),
        "warning": (
            "This threshold is calibrated on Gate-Calib. "
            "Its safety performance must be evaluated on "
            "unseen evaluation data; calibration recall is "
            "not a generalization guarantee."
        ),
    }

    save_json(output_dir / "selected_tau2_auth.json", selected)

    # ======================================================
    # Console report
    # ======================================================

    print()

    print("=" * 110)

    print("S->L RECALL-CONSTRAINED OPERATING POINTS")

    print("=" * 110)

    columns = [
        "requested_s2l_recall",
        "threshold",
        "continue_fraction",
        "exit_fraction",
        "error_recall",
        "spoof_to_live_recall",
        "live_to_spoof_recall",
        "residual_errors_in_exit",
        "residual_spoof_to_live_in_exit",
        "predicted_live_exit_fraction",
        "predicted_spoof_exit_fraction",
    ]

    print(recall_frame[columns].to_string(index=False))

    print()

    print("=" * 110)

    print("CONTINUE-BUDGET DIAGNOSTICS")

    print("=" * 110)

    columns = [
        "requested_continue_fraction",
        "threshold",
        "continue_fraction",
        "exit_fraction",
        "error_recall",
        "spoof_to_live_recall",
        "residual_errors_in_exit",
        "residual_spoof_to_live_in_exit",
    ]

    print(budget_frame[columns].to_string(index=False))

    print()

    print("=" * 110)

    print("SELECTED G2_AUTH CALIBRATION")

    print("=" * 110)

    print("tau_2_auth:", selected_threshold)

    print("Target S->L recall:", args.target_s2l_recall)

    print("Actual Calib S->L recall:", selected_metrics["spoof_to_live_recall"])

    print("Overall error recall:", selected_metrics["error_recall"])

    print("Continue fraction:", selected_metrics["continue_fraction"])

    print("Exit fraction:", selected_metrics["exit_fraction"])

    print("Residual errors in exit:", selected_metrics["residual_errors_in_exit"])

    print("Residual S->L in exit:", selected_metrics["residual_spoof_to_live_in_exit"])

    print()

    print("Selected threshold saved to:")

    print(output_dir / "selected_tau2_auth.json")


if __name__ == "__main__":
    main()
