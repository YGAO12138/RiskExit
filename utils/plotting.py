"""Curves shared by face-only and multi-stage training."""

from __future__ import annotations
from pathlib import Path
from typing import List, Dict

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def plot_e1_history(history: List[Dict], output_dir: str | Path) -> None:
    """
    Plot E1 Face-only baseline training curves.

    Updated after every epoch.
    """

    if not history:
        return

    output_dir = Path(output_dir) / "curves"

    output_dir.mkdir(parents=True, exist_ok=True)

    epochs = [row["epoch"] for row in history]

    # 1. Training loss
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs, [row["train_loss"] for row in history], marker="o", label="Train Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("E1 Face-only - Training Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(output_dir / "loss.png", dpi=150)

    plt.close()

    # 2. Accuracy
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        [row["train_accuracy"] for row in history],
        marker="o",
        label="Train Accuracy @ 0.5",
    )

    plt.plot(
        epochs,
        [row["dev_accuracy"] for row in history],
        marker="o",
        label="Dev Accuracy @ calibrated threshold",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim(0.0, 1.05)
    plt.title("E1 Face-only - Accuracy")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(output_dir / "accuracy.png", dpi=150)

    plt.close()

    # 3. Dev AUC / EER
    plt.figure(figsize=(8, 5))

    plt.plot(epochs, [row["dev_auc"] for row in history], marker="o", label="Dev AUC")

    plt.plot(epochs, [row["dev_eer"] for row in history], marker="o", label="Dev EER")

    plt.xlabel("Epoch")
    plt.ylabel("Metric")
    plt.ylim(0.0, 1.05)
    plt.title("E1 Face-only - Dev AUC / EER")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(output_dir / "auc_eer.png", dpi=150)

    plt.close()

    # 4. FAS error rates
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs, [row["dev_apcer"] for row in history], marker="o", label="Dev APCER"
    )

    plt.plot(
        epochs, [row["dev_bpcer"] for row in history], marker="o", label="Dev BPCER"
    )

    plt.plot(epochs, [row["dev_acer"] for row in history], marker="o", label="Dev ACER")

    plt.xlabel("Epoch")
    plt.ylabel("Error Rate")
    plt.ylim(0.0, 1.05)
    plt.title("E1 Face-only - Dev FAS Error Rates")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(output_dir / "fas_error_rates.png", dpi=150)

    plt.close()

    # 5. Learning rate
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs, [row["lr_backbone"] for row in history], marker="o", label="Backbone LR"
    )

    plt.plot(
        epochs, [row["lr_head"] for row in history], marker="o", label="Auth Head LR"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("E1 Face-only - Learning Rate")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(output_dir / "learning_rate.png", dpi=150)

    plt.close()

    # 6. Calibrated threshold
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        [row["dev_threshold"] for row in history],
        marker="o",
        label="Dev Threshold",
    )

    plt.xlabel("Epoch")
    plt.ylabel("P(Spoof) Threshold")
    plt.ylim(0.0, 1.0)
    plt.title("E1 Face-only - Dev Threshold")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(output_dir / "threshold.png", dpi=150)

    plt.close()
