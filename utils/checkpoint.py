from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch


def save_checkpoint(
    path: str | Path,
    model,
    optimizer=None,
    scheduler=None,
    epoch: Optional[int] = None,
    best_acer: Optional[float] = None,
    threshold: Optional[float] = None,
    config: Optional[Dict[str, Any]] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model": model.state_dict(),
        "epoch": epoch,
        "best_acer": best_acer,
        "threshold": threshold,
        "config": config,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()

    torch.save(payload, path)


def load_checkpoint(path: str | Path, model, map_location="cpu", strict: bool = True):
    checkpoint = torch.load(Path(path), map_location=map_location, weights_only=True)
    state = checkpoint.get("model", checkpoint)

    # Gracefully handle DataParallel checkpoints.
    if state and all(str(k).startswith("module.") for k in state.keys()):
        state = {str(k)[7:]: v for k, v in state.items()}

    model.load_state_dict(state, strict=strict)
    return checkpoint
