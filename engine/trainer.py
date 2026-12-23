from __future__ import annotations

from typing import Dict, Optional

import torch
from tqdm import tqdm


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


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device: torch.device,
    scaler,
    scheduler=None,
    grad_clip: Optional[float] = None,
    amp: bool = True,
) -> Dict[str, float]:
    model.train()

    use_amp = bool(amp and device.type == "cuda")
    running_loss = 0.0
    n_samples = 0

    pbar = tqdm(loader, desc="train", leave=False)
    for batch in pbar:
        face = batch["face"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True).float()

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=use_amp
        ):
            output = model(face)
            logit = _extract_logits(output)
            loss = criterion(logit, label)

        scaler.scale(loss).backward()

        if grad_clip is not None and grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        scaler.step(optimizer)
        scaler.update()

        if scheduler is not None:
            scheduler.step()

        bs = int(label.shape[0])
        running_loss += float(loss.detach().item()) * bs
        n_samples += bs

        current_lr = optimizer.param_groups[0]["lr"]
        pbar.set_postfix(
            loss=f"{running_loss / max(1, n_samples):.4f}", lr=f"{current_lr:.2e}"
        )

    return {
        "loss": running_loss / max(1, n_samples),
        "lr_backbone": float(optimizer.param_groups[0]["lr"]),
        "lr_head": float(
            optimizer.param_groups[1]["lr"]
            if len(optimizer.param_groups) > 1
            else optimizer.param_groups[0]["lr"]
        ),
    }
