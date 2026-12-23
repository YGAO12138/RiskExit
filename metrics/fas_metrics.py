from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def compute_eer(labels, scores) -> float:
    """
    labels: 0=Live, 1=Spoof
    scores: P(Spoof)
    """
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)

    if len(np.unique(y)) < 2:
        return float("nan")

    fpr, tpr, _ = roc_curve(y, s, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def compute_fas_metrics(labels, scores, threshold: float) -> Dict[str, float]:
    """
    Project convention:
      label 0 = Live / bona fide
      label 1 = Spoof / attack
      score   = P(Spoof)

    APCER = fraction of spoof samples classified as Live.
    BPCER = fraction of Live samples classified as Spoof.
    ACER  = (APCER + BPCER) / 2.
    """
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)

    if len(y) == 0:
        raise ValueError("Cannot compute metrics on an empty set.")
    if y.shape != s.shape:
        raise ValueError(f"labels shape {y.shape} != scores shape {s.shape}")

    pred = (s >= float(threshold)).astype(np.int64)

    live_mask = y == 0
    spoof_mask = y == 1

    n_live = int(live_mask.sum())
    n_spoof = int(spoof_mask.sum())

    bpcer = float(np.mean(pred[live_mask] == 1)) if n_live > 0 else float("nan")
    apcer = float(np.mean(pred[spoof_mask] == 0)) if n_spoof > 0 else float("nan")

    if np.isnan(apcer) or np.isnan(bpcer):
        acer = float("nan")
    else:
        acer = 0.5 * (apcer + bpcer)

    accuracy = float(np.mean(pred == y))

    auc = float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")

    eer = compute_eer(y, s)

    return {
        "threshold": float(threshold),
        "auc": auc,
        "apcer": apcer,
        "bpcer": bpcer,
        "acer": acer,
        "eer": eer,
        "accuracy": accuracy,
        "n": int(len(y)),
        "n_live": n_live,
        "n_spoof": n_spoof,
    }


# Multi-stage metrics retain the original num_samples, num_live and num_spoof keys.
def calculate_eer(labels: np.ndarray, scores: np.ndarray) -> float:
    """
    Calculate Equal Error Rate (EER).

    Label convention:
        0 = Live
        1 = Spoof
        score = P(Spoof)
    """
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores).astype(np.float64)

    if len(np.unique(labels)) < 2:
        return float("nan")

    fpr, tpr, _ = roc_curve(labels, scores)

    # False negative rate for spoof samples.
    fnr = 1.0 - tpr

    idx = np.argmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2.0

    return float(eer)


def calculate_fas_metrics(
    labels: np.ndarray, scores: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    """
    Calculate standard face anti-spoofing metrics.

    Label convention:
        0 = Live
        1 = Spoof

    Prediction:
        score >= threshold -> Spoof
        score < threshold  -> Live
    """
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores).astype(np.float64)

    if labels.shape[0] != scores.shape[0]:
        raise ValueError("labels and scores must have the same length.")

    predictions = (scores >= threshold).astype(np.int64)

    live_mask = labels == 0
    spoof_mask = labels == 1

    num_live = int(live_mask.sum())
    num_spoof = int(spoof_mask.sum())

    if num_live > 0:
        bpcer = float(np.mean(predictions[live_mask] == 1))
    else:
        bpcer = float("nan")

    if num_spoof > 0:
        apcer = float(np.mean(predictions[spoof_mask] == 0))
    else:
        apcer = float("nan")

    if np.isnan(apcer) or np.isnan(bpcer):
        acer = float("nan")
    else:
        acer = (apcer + bpcer) / 2.0

    accuracy = float(np.mean(predictions == labels))

    if len(np.unique(labels)) >= 2:
        auc = float(roc_auc_score(labels, scores))
        eer = calculate_eer(labels, scores)
    else:
        auc = float("nan")
        eer = float("nan")

    return {
        "threshold": float(threshold),
        "accuracy": accuracy,
        "auc": auc,
        "apcer": apcer,
        "bpcer": bpcer,
        "acer": acer,
        "eer": eer,
        "num_samples": int(len(labels)),
        "num_live": num_live,
        "num_spoof": num_spoof,
    }
