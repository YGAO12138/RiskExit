from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd
import torch
from tqdm import tqdm

from metrics.fas_metrics import compute_fas_metrics, calculate_fas_metrics


def _extract_logits(output):
    if torch.is_tensor(output):
        return output
    if isinstance(output, dict) and "logit" in output:
        return output["logit"]
    if isinstance(output, (tuple, list)) and len(output) > 0:
        return output[0]
    raise TypeError(
        "Model output must be a Tensor, a dict containing 'logit', "
        "or a tuple/list whose first element is logits."
    )


@torch.no_grad()
def collect_predictions(model, loader, device: torch.device) -> pd.DataFrame:
    model.eval()
    rows: List[Dict] = []

    pbar = tqdm(loader, desc="eval", leave=False)
    for batch in pbar:
        face = batch["face"].to(device, non_blocking=True)
        output = model(face)
        logit = _extract_logits(output)
        score = torch.sigmoid(logit).detach().cpu().numpy()

        labels = batch["label"].detach().cpu().numpy().astype(int)

        bs = len(labels)
        for i in range(bs):
            rows.append(
                {
                    "label": int(labels[i]),
                    "score_spoof": float(score[i]),
                    "subject_id": str(batch["subject_id"][i]),
                    "spoof_type": str(batch["spoof_type"][i]),
                    "illumination": str(batch["illumination"][i]),
                    "environment": str(batch["environment"][i]),
                    "path": str(batch["path"][i]),
                    "image_rel": str(batch["image_rel"][i]),
                }
            )

    return pd.DataFrame(rows)


def evaluate_predictions(df: pd.DataFrame, threshold: float) -> Dict[str, float]:
    return compute_fas_metrics(
        labels=df["label"].to_numpy(),
        scores=df["score_spoof"].to_numpy(),
        threshold=threshold,
    )


def subgroup_metrics(
    df: pd.DataFrame, threshold: float, columns: Sequence[str], min_samples: int = 20
) -> Dict[str, Dict[str, Dict[str, float]]]:
    result: Dict[str, Dict[str, Dict[str, float]]] = {}

    for column in columns:
        if column not in df.columns:
            continue

        column_result = {}
        values = df[column].fillna("").astype(str)

        for value, group in df.assign(_group=values).groupby("_group", dropna=False):
            if value == "" or len(group) < min_samples:
                continue

            metrics = evaluate_predictions(group, threshold)
            column_result[str(value)] = metrics

        result[column] = column_result

    return result


def evaluate_subgroups(
    predictions: pd.DataFrame, threshold: float, column: str, min_samples: int = 1
) -> pd.DataFrame:
    """
    Calculate metrics for subgroups such as:

        spoof_type
        illumination
        environment

    Note:
        A subgroup containing only Live or only Spoof samples may have
        undefined AUC / APCER / BPCER values. These will appear as NaN.
    """

    if column not in predictions.columns:
        raise KeyError(f"Column not found: {column}")

    rows = []

    grouped = predictions.groupby(column, dropna=False)

    for value, group in grouped:
        if len(group) < min_samples:
            continue

        metrics = calculate_fas_metrics(
            labels=group["label"].to_numpy(),
            scores=group["score"].to_numpy(),
            threshold=threshold,
        )

        row = {column: value, **metrics}

        rows.append(row)

    return pd.DataFrame(rows)


def save_predictions(predictions: pd.DataFrame, path: str) -> None:
    """
    Save per-sample predictions to CSV.
    """

    output_path = Path(path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(output_path, index=False)


def save_subgroup_metrics(
    predictions: pd.DataFrame, threshold: float, output_dir: str
) -> None:
    """
    Save subgroup metrics for CelebA-Spoof metadata.
    """

    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    for column in ["spoof_type", "illumination", "environment"]:
        table = evaluate_subgroups(
            predictions=predictions, threshold=threshold, column=column
        )

        table.to_csv(output_dir / f"metrics_by_{column}.csv", index=False)
