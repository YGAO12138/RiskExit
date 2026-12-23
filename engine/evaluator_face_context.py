from __future__ import annotations

from typing import Any, List

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


def _extract_logits(model_output):
    if torch.is_tensor(model_output):
        return model_output

    if isinstance(model_output, dict):
        if "logit" in model_output:
            return model_output["logit"]

        if "logits" in model_output:
            return model_output["logits"]

        raise KeyError("Model output dict contains neither 'logit' nor 'logits'.")

    if isinstance(model_output, (tuple, list)):
        if len(model_output) > 0 and torch.is_tensor(model_output[0]):
            return model_output[0]

    raise TypeError(f"Unsupported model output type: {type(model_output)}")


def _to_python_list(value: Any, batch_size: int) -> List[Any]:

    if torch.is_tensor(value):
        return value.detach().cpu().tolist()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, (list, tuple)):
        return list(value)

    return [value] * batch_size


@torch.no_grad()
def collect_predictions_face_context(
    model: torch.nn.Module, dataloader, device: torch.device, amp: bool = True
) -> pd.DataFrame:
    """
    E3 inference.

    score = sigmoid(logit) = P(Spoof)
    """

    model.eval()

    use_amp = amp and device.type == "cuda"

    rows = []

    progress_bar = tqdm(dataloader, desc="Evaluate", leave=False)

    for batch in progress_bar:
        face = batch["face_image"].to(device, non_blocking=True)

        context = batch["context_image"].to(device, non_blocking=True)

        labels = batch["label"]

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            output = model(face=face, context=context)

            logits = _extract_logits(output).view(-1)

        scores = torch.sigmoid(logits).detach().cpu().numpy()

        if torch.is_tensor(labels):
            labels_np = labels.detach().cpu().numpy().astype(np.int64).reshape(-1)

        else:
            labels_np = np.asarray(labels, dtype=np.int64).reshape(-1)

        batch_size = len(labels_np)

        paths = _to_python_list(batch.get("path", ""), batch_size)

        subject_ids = _to_python_list(batch.get("subject_id", ""), batch_size)

        spoof_types = _to_python_list(batch.get("spoof_type", None), batch_size)

        illuminations = _to_python_list(batch.get("illumination", None), batch_size)

        environments = _to_python_list(batch.get("environment", None), batch_size)

        original_indices = _to_python_list(batch.get("original_index", -1), batch_size)

        for i in range(batch_size):
            rows.append(
                {
                    "path": (paths[i]),
                    "subject_id": (subject_ids[i]),
                    "label": int(labels_np[i]),
                    "score": float(scores[i]),
                    "spoof_type": (spoof_types[i]),
                    "illumination": (illuminations[i]),
                    "environment": (environments[i]),
                    "original_index": (original_indices[i]),
                }
            )
    return pd.DataFrame(rows)
