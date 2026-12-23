"""Compatibility evaluator for the recovered three-stage DEV protocol."""

from __future__ import annotations

import pandas as pd
import torch

from engine.trainer_multistage_context import STAGES, stage_logits


@torch.no_grad()
def collect_predictions_multistage_context(model, dataloader, device, amp=False):
    """Collect metadata, logits and P(spoof) for all heads in one pass."""
    model.eval()
    frames = []
    for batch in dataloader:
        with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
            logits = stage_logits(model, batch, device)
        fields = {
            key: value.detach().cpu().reshape(-1).tolist()
            if torch.is_tensor(value)
            else value
            for key, value in batch.items()
            if key
            in (
                "path",
                "subject_id",
                "spoof_type",
                "illumination",
                "environment",
                "original_index",
                "original_width",
                "original_height",
                "label",
            )
        }
        for stage in STAGES:
            logit = logits[stage].float()
            if not torch.isfinite(logit).all():
                raise FloatingPointError(f"Non-finite DEV logits at {stage}")
            fields[f"{stage}_logit"] = logit.cpu().numpy()
            fields[f"{stage}_score"] = logit.sigmoid().cpu().numpy()
        frames.append(pd.DataFrame(fields))
    if not frames:
        raise RuntimeError("Evaluation dataloader produced zero samples.")
    return pd.concat(frames, ignore_index=True)


def make_stage_prediction_frame(predictions, stage):
    if stage not in STAGES:
        raise ValueError(f"Unknown stage: {stage}")
    metadata = [name for name in predictions if not name.startswith(STAGES)]
    return predictions[metadata + [f"{stage}_logit", f"{stage}_score"]].rename(
        columns={f"{stage}_logit": "logit", f"{stage}_score": "score"}
    )
