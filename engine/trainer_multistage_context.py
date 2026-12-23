"""Compatibility implementation for the recovered multi-stage training scripts.

Extends the single-head face/context training loop to three weighted BCE losses.
"""

from __future__ import annotations

import torch

STAGES = ("stage2", "stage3", "stage4")


def stage_logits(model, batch, device):
    """Run one shared forward pass, preserving a batch dimension for singletons."""
    output = model(
        face=batch["face_image"].to(device, non_blocking=True),
        context_low=batch["context_low_image"].to(device, non_blocking=True),
        context_high=batch["context_high_image"].to(device, non_blocking=True),
    )
    return {stage: output[f"{stage}_logit"].reshape(-1) for stage in STAGES}


def train_one_epoch_multistage_context(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
    epoch,
    stage2_loss_weight=0.25,
    stage3_loss_weight=0.25,
    stage4_loss_weight=0.50,
    grad_clip=5.0,
    amp=True,
    scaler=None,
    scheduler=None,
):
    model.train()
    use_amp = amp and device.type == "cuda"
    if scaler is None:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    weights = (stage2_loss_weight, stage3_loss_weight, stage4_loss_weight)
    totals = {stage: 0.0 for stage in STAGES}
    correct = {stage: 0 for stage in STAGES}
    total_loss = 0.0
    count = 0
    for batch in dataloader:
        labels = batch["label"].to(device, non_blocking=True).float().reshape(-1)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = stage_logits(model, batch, device)
            losses = {stage: criterion(logits[stage], labels) for stage in STAGES}
            loss = sum(w * losses[s] for w, s in zip(weights, STAGES))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite multi-stage loss at epoch {epoch}")
        scaler.scale(loss).backward()
        if grad_clip is not None and grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        # CUDA AMP can skip an update when gradients overflow.
        if scheduler is not None and scaler.get_scale() >= scale:
            scheduler.step()

        size = labels.numel()
        total_loss += loss.item() * size
        count += size
        for stage in STAGES:
            totals[stage] += losses[stage].item() * size
            correct[stage] += ((logits[stage].detach() >= 0) == labels).sum().item()

    if count == 0:
        raise RuntimeError("Training dataloader produced zero samples.")
    return {
        "loss": total_loss / count,
        "total_loss": total_loss / count,
        "accuracy_at_0.5": correct["stage4"] / count,
        **{f"{stage}_loss": totals[stage] / count for stage in STAGES},
        **{f"{stage}_accuracy_at_0.5": correct[stage] / count for stage in STAGES},
    }
