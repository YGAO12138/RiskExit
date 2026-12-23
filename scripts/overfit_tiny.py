from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from datasets.phase1 import CelebASpoofDataset, load_celeba_spoof_records
from datasets.transforms import build_face_transforms
from losses.auth_loss import build_auth_loss
from models.auth_face_only import AuthFaceOnly
from utils.config import load_config
from utils.device import get_device
from utils.seed import set_seed


def balanced_tiny(records, per_class: int):
    out = []
    for label in (0, 1):
        chosen = [r for r in records if r.label == label][:per_class]
        if len(chosen) < per_class:
            raise ValueError(
                f"Need {per_class} samples of class {label}, found {len(chosen)}."
            )
        out.extend(chosen)
    return out


def extract_logits(output):
    return output["logit"] if isinstance(output, dict) else output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/face_only.yaml")
    parser.add_argument("--per-class", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["experiment"]["seed"])
    set_seed(seed)
    device = get_device()

    model_cfg = cfg["model"]
    model = AuthFaceOnly(
        backbone=model_cfg["backbone"],
        pretrained=bool(model_cfg.get("pretrained", True)),
        hidden_dim=int(model_cfg.get("hidden_dim", 256)),
        dropout=0.0,  # deterministic tiny-set sanity check
    ).to(device)

    data_cfg = cfg["data"]
    _, eval_tf = build_face_transforms(
        input_size=int(data_cfg["input_size"]),
        mean=model.input_mean,
        std=model.input_std,
    )

    records, ann = load_celeba_spoof_records(
        data_cfg["root"], split=data_cfg.get("train_split", "train")
    )
    tiny = balanced_tiny(records, per_class=args.per_class)
    print(f"Using {len(tiny)} samples from {ann}")

    ds = CelebASpoofDataset(
        root=data_cfg["root"],
        records=tiny,
        transform=eval_tf,  # no random augmentation for E0
        use_bbox=bool(data_cfg.get("use_bbox", True)),
        face_margin=float(data_cfg.get("face_margin", 1.20)),
        bbox_reference_size=data_cfg.get("bbox_reference_size", 224),
        bbox_format=data_cfg.get("bbox_format", "xywh"),
        strict_images=True,
    )

    loader = DataLoader(ds, batch_size=min(len(ds), 32), shuffle=True, num_workers=0)

    criterion = build_auth_loss()
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        n = 0

        for batch in loader:
            x = batch["face"].to(device)
            y = batch["label"].to(device).float()

            optimizer.zero_grad(set_to_none=True)
            logits = extract_logits(model(x))
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            pred = (torch.sigmoid(logits) >= 0.5).long()
            total_loss += float(loss.item()) * len(y)
            correct += int((pred == y.long()).sum().item())
            n += len(y)

        print(
            f"epoch={epoch:02d} loss={total_loss / n:.6f} train_acc={correct / n:.4f}"
        )

    print(
        "\nE0 interpretation: this tiny-set check should be able to approach "
        "very high training accuracy. Failure usually indicates a label, crop, "
        "data-loading or optimization bug; it is not a benchmark result."
    )


if __name__ == "__main__":
    main()
