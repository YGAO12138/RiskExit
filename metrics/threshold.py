from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .fas_metrics import compute_fas_metrics


def find_best_acer_threshold(
    labels, scores, grid_size: int = 1001
) -> Tuple[float, Dict[str, float]]:
    """
    Select threshold on DEV only.

    Ties are resolved by choosing the threshold closest to 0.5, then the
    smaller threshold. TEST must reuse the stored DEV threshold unchanged.
    """
    if grid_size < 2:
        raise ValueError("grid_size must be >= 2.")

    thresholds = np.linspace(0.0, 1.0, int(grid_size))
    best = None

    for t in thresholds:
        metrics = compute_fas_metrics(labels, scores, float(t))
        acer = metrics["acer"]
        if np.isnan(acer):
            continue

        key = (float(acer), abs(float(t) - 0.5), float(t))
        if best is None or key < best[0]:
            best = (key, float(t), metrics)

    if best is None:
        raise ValueError(
            "Could not calibrate threshold. DEV set must contain both Live and Spoof."
        )

    return best[1], best[2]
