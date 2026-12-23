from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
)


# Project

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


try:
    from datasets.celeba_spoof_attributes import FACE_ATTRIBUTE_NAMES
except Exception:
    FACE_ATTRIBUTE_NAMES = tuple(f"attribute_{i}" for i in range(40))


NUM_ATTRIBUTES = 40


# Metrics


def evaluate_attribute_predictions(
    *, gt: np.ndarray, probability: np.ndarray, method_name: str
):
    gt = np.asarray(gt, dtype=np.uint8)
    probability = np.asarray(probability, dtype=np.float64)
    if gt.ndim != 2:
        raise RuntimeError(f"{method_name}: GT must be 2-D, got {gt.shape}")
    if gt.shape[1] != NUM_ATTRIBUTES:
        raise RuntimeError(f"{method_name}: expected 40 GT attributes, got {gt.shape}")
    if probability.shape != gt.shape:
        raise RuntimeError(
            f"{method_name}: probability shape mismatch: "
            f"{probability.shape} vs {gt.shape}"
        )
    if not np.all(np.isin(gt, [0, 1])):
        raise RuntimeError(f"{method_name}: GT is not binary.")
    if not np.isfinite(probability).all():
        raise RuntimeError(f"{method_name}: non-finite probabilities.")
    if probability.min() < 0.0 or probability.max() > 1.0:
        raise RuntimeError(f"{method_name}: probability outside [0,1].")
    prediction = (probability >= 0.5).astype(np.uint8)
    per_attribute = []
    auc_values = []
    ap_values = []
    balanced_acc_values = []
    f1_values = []
    for k in range(NUM_ATTRIBUTES):
        y = gt[:, k]
        p = probability[:, k]
        pred = prediction[:, k]
        positives = int(y.sum())
        negatives = int(len(y) - positives)
        if positives == 0 or negatives == 0:
            auc = np.nan
            ap = np.nan
        else:
            auc = float(roc_auc_score(y, p))
            ap = float(average_precision_score(y, p))
            auc_values.append(auc)
            ap_values.append(ap)
        balanced_acc = float(balanced_accuracy_score(y, pred))
        f1 = float(f1_score(y, pred, zero_division=0))
        bit_acc = float(np.mean(pred == y))
        error_rate = float(np.mean(pred != y))
        balanced_acc_values.append(balanced_acc)
        f1_values.append(f1)
        attribute_name = (
            FACE_ATTRIBUTE_NAMES[k]
            if k < len(FACE_ATTRIBUTE_NAMES)
            else f"attribute_{k}"
        )
        per_attribute.append(
            {
                "method": (method_name),
                "index": k,
                "attribute": (attribute_name),
                "num_samples": int(len(y)),
                "positive_count": (positives),
                "negative_count": (negatives),
                "positive_rate": float(positives / len(y)),
                "auc": auc,
                "average_precision": (ap),
                "balanced_accuracy_at_0.5": (balanced_acc),
                "f1_at_0.5": (f1),
                "bit_accuracy_at_0.5": (bit_acc),
                "attribute_error_rate_at_0.5": (error_rate),
            }
        )
    bit_accuracy = float(np.mean(prediction == gt))
    mean_attribute_error = float(np.mean(prediction != gt))

    # Per-sample mean of the 40 binary errors.
    per_sample_attribute_error = np.mean(prediction != gt, axis=1)
    summary = {
        "method": method_name,
        "num_samples": int(gt.shape[0]),
        "num_attributes": int(gt.shape[1]),
        "valid_auc_attributes": int(len(auc_values)),
        "valid_ap_attributes": int(len(ap_values)),
        "macro_auc": float(np.mean(auc_values)),
        "macro_average_precision": float(np.mean(ap_values)),
        "mean_balanced_accuracy_at_0.5": float(np.mean(balanced_acc_values)),
        "macro_f1_at_0.5": float(np.mean(f1_values)),
        "bit_accuracy_at_0.5": (bit_accuracy),
        "mean_attribute_error_at_0.5": (mean_attribute_error),
        "mean_per_sample_attribute_error": float(per_sample_attribute_error.mean()),
    }
    return (summary, pd.DataFrame(per_attribute))


# Main


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(input_path, allow_pickle=False)
    required = {
        "attribute_gt",
        "exit_stage",
        "final_fas_prediction",
        "stage2_attribute_probability",
        "stage3_attribute_probability",
        "stage4_attribute_probability",
        "dynamic_attribute_probability",
    }
    missing = required - set(data.files)
    if missing:
        raise RuntimeError(f"Missing keys: {sorted(missing)}")
    gt = data["attribute_gt"].astype(np.uint8)
    exit_stage = data["exit_stage"].astype(np.uint8)
    final_fas_prediction = data["final_fas_prediction"].astype(np.uint8)
    if gt.shape != (19923, 40):
        raise RuntimeError(f"Unexpected GT shape: {gt.shape}")
    if exit_stage.shape != (19923,):
        raise RuntimeError("exit_stage shape mismatch.")
    if final_fas_prediction.shape != (19923,):
        raise RuntimeError("final_fas_prediction shape mismatch.")

    # Main GT-Live evaluation

    # Attribute output policies
    stage2_probability = data["stage2_attribute_probability"]
    stage3_probability = data["stage3_attribute_probability"]
    stage4_probability = data["stage4_attribute_probability"]
    dynamic_probability = data["dynamic_attribute_probability"]

    # Exploratory S3-Hold policy
    #
    # FAS routing remains completely unchanged:
    #
    #   exit S2 -> Attribute S2
    #   exit S3 -> Attribute S3
    #   exit S4 -> Attribute S3
    #
    # Samples reaching S4 have already passed Stage3, so
    # keeping the Stage3 Attribute output requires no extra
    # backbone depth.
    #
    # IMPORTANT:
    # This policy was proposed after observing Official-Test
    # attribute behavior. Treat it as post-hoc exploratory,
    # not as a replacement for the frozen formal result.
    dynamic_s3hold_probability = np.empty_like(stage3_probability)
    s2_mask = exit_stage == 2
    later_mask = exit_stage != 2
    dynamic_s3hold_probability[s2_mask] = stage2_probability[s2_mask]
    dynamic_s3hold_probability[later_mask] = stage3_probability[later_mask]
    if not np.isfinite(dynamic_s3hold_probability).all():
        raise RuntimeError("Non-finite Dynamic-S3Hold probabilities.")
    methods = {
        "Always-S2": (stage2_probability),
        "Always-S3": (stage3_probability),
        "Always-S4": (stage4_probability),
        "Dynamic": (dynamic_probability),
        "Dynamic-S3Hold": (dynamic_s3hold_probability),
    }
    summaries = []
    per_attribute_tables = []
    print("=" * 125)
    print("OFFICIAL TEST FACE ATTRIBUTE METRICS")
    print("Protocol: GT Live only, N=19923, threshold=0.5")
    print("=" * 125)
    for name, probability in methods.items():
        summary, per_attr = evaluate_attribute_predictions(
            gt=gt, probability=probability, method_name=name
        )
        summaries.append(summary)
        per_attribute_tables.append(per_attr)
    summary_df = pd.DataFrame(summaries)

    # Delta vs Always-S4
    s4 = summary_df[summary_df["method"] == "Always-S4"].iloc[0]
    for metric in [
        "macro_auc",
        "macro_average_precision",
        "mean_balanced_accuracy_at_0.5",
        "macro_f1_at_0.5",
        "bit_accuracy_at_0.5",
        "mean_attribute_error_at_0.5",
    ]:
        summary_df[f"delta_{metric}_vs_S4"] = summary_df[metric] - float(s4[metric])

    # Operational subset
    #
    # GT Live AND final FAS predicted Live
    operational_mask = final_fas_prediction == 0
    n_operational = int(operational_mask.sum())
    n_rejected = int((~operational_mask).sum())

    # Accepted counts depend on the checkpoint and the frozen thresholds.
    operational_summaries = []
    for name, probability in methods.items():
        if not n_operational:
            break
        summary, _ = evaluate_attribute_predictions(
            gt=(gt[operational_mask]),
            probability=(probability[operational_mask]),
            method_name=name,
        )
        operational_summaries.append(summary)
    operational_df = pd.DataFrame(operational_summaries, columns=summaries[0].keys())

    # Route-specific Dynamic metrics
    route_summaries = []
    dynamic_probability = data["dynamic_attribute_probability"]
    for stage in [2, 3, 4]:
        mask = exit_stage == stage
        if not np.any(mask):
            continue
        summary, _ = evaluate_attribute_predictions(
            gt=gt[mask],
            probability=(dynamic_probability[mask]),
            method_name=(f"Dynamic-Exit-S{stage}"),
        )
        summary["exit_stage"] = stage
        summary["exit_fraction_of_gt_live"] = float(mask.mean())
        route_summaries.append(summary)
    route_df = pd.DataFrame(route_summaries)

    # Save
    summary_path = output_dir / "official_test_attribute_metrics.csv"
    operational_path = output_dir / "official_test_attribute_metrics_operational.csv"
    per_attribute_path = (
        output_dir / "official_test_attribute_metrics_per_attribute.csv"
    )
    route_path = output_dir / "official_test_attribute_metrics_by_exit_stage.csv"
    json_path = output_dir / "official_test_attribute_metrics_summary.json"
    summary_df.to_csv(summary_path, index=False)
    operational_df.to_csv(operational_path, index=False)
    pd.concat(per_attribute_tables, ignore_index=True).to_csv(
        per_attribute_path, index=False
    )
    route_df.to_csv(route_path, index=False)
    result_json = {
        "protocol": {
            "main_evaluation": ("All GT Live samples"),
            "num_gt_live": int(len(gt)),
            "num_operational_gt_live": (n_operational),
            "num_gt_live_rejected_by_fas": (n_rejected),
            "num_attributes": 40,
            "attribute_threshold": 0.5,
            "spoof_attribute_gt_used": False,
        },
        "main_gt_live": (summary_df.to_dict(orient="records")),
        "operational_gt_live_accepted": (operational_df.to_dict(orient="records")),
        "dynamic_by_exit_stage": (route_df.to_dict(orient="records")),
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(result_json, f, indent=2, ensure_ascii=False)

    # Print main table
    display_columns = [
        "method",
        "num_samples",
        "macro_auc",
        "macro_average_precision",
        "mean_balanced_accuracy_at_0.5",
        "macro_f1_at_0.5",
        "bit_accuracy_at_0.5",
        "mean_attribute_error_at_0.5",
    ]
    print()
    print(
        summary_df[display_columns].to_string(
            index=False, float_format=(lambda x: f"{x:.9f}")
        )
    )
    print()
    print("=" * 125)
    print("DYNAMIC DELTA VS ALWAYS-S4")
    print("=" * 125)
    dynamic_row = summary_df[summary_df["method"] == "Dynamic"].iloc[0]
    for metric in [
        "macro_auc",
        "macro_average_precision",
        "mean_balanced_accuracy_at_0.5",
        "macro_f1_at_0.5",
        "bit_accuracy_at_0.5",
        "mean_attribute_error_at_0.5",
    ]:
        delta = float(dynamic_row[f"delta_{metric}_vs_S4"])
        print(f"{metric:40s} {delta:+.9f}")
    print()
    print("=" * 125)
    print("OPERATIONAL ATTRIBUTE QUALITY")
    print(f"GT Live accepted as Live: {n_operational}/19923")
    print("=" * 125)
    print(
        operational_df[display_columns].to_string(
            index=False, float_format=(lambda x: f"{x:.9f}")
        )
    )
    print()
    print("=" * 125)
    print("DYNAMIC QUALITY BY EXIT STAGE")
    print("=" * 125)
    route_display = [
        "method",
        "num_samples",
        "exit_fraction_of_gt_live",
        "macro_auc",
        "macro_average_precision",
        "macro_f1_at_0.5",
        "bit_accuracy_at_0.5",
        "mean_attribute_error_at_0.5",
    ]
    print(
        route_df[route_display].to_string(
            index=False, float_format=(lambda x: f"{x:.9f}")
        )
    )
    print()
    print("Saved:")
    print(summary_path)
    print(operational_path)
    print(per_attribute_path)
    print(route_path)
    print(json_path)


if __name__ == "__main__":
    main()
