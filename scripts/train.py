from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from datasets.phase1 import (
    CelebASpoofDataset,
    build_balanced_sampler,
    load_celeba_spoof_records,
    split_train_dev_indices,
    subset_records,
)
from datasets.transforms import build_face_transforms
from engine.evaluator import collect_predictions, subgroup_metrics
from engine.trainer import train_one_epoch
from engine.multistage_protocol import validate_bbox_cache as validate_bbox_cache
from losses.auth_loss import build_auth_loss
from metrics.threshold import find_best_acer_threshold
from models.auth_face_only import AuthFaceOnly
from utils.checkpoint import save_checkpoint
from utils.config import load_config
from utils.device import get_device
from utils.seed import set_seed


def make_warmup_cosine_scheduler(
    optimizer, total_steps: int, warmup_steps: int, min_lr_ratio: float
):
    warmup_steps = max(0, int(warmup_steps))
    total_steps = max(1, int(total_steps))
    min_lr_ratio = float(min_lr_ratio)

    def lr_lambda(step: int):
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-6, float(step + 1) / float(warmup_steps))

        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / denom))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def build_optimizer(model, cfg):
    backbone_params = []
    head_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("backbone."):
            backbone_params.append(param)
        else:
            head_params.append(param)

    optimizer = AdamW(
        [
            {"params": backbone_params, "lr": float(cfg["train"]["lr_backbone"])},
            {"params": head_params, "lr": float(cfg["train"]["lr_head"])},
        ],
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    return optimizer


def make_loader(
    dataset, batch_size, num_workers, pin_memory, shuffle=False, sampler=None
):
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle and sampler is None),
        sampler=sampler,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        persistent_workers=bool(int(num_workers) > 0),
        drop_last=False,
    )


def json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/face_only.yaml")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Small CPU/GPU pipeline smoke test. Does not replace E0 overfit.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["experiment"]["seed"])
    set_seed(seed)

    device = get_device()
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    model_cfg = cfg["model"]
    model = AuthFaceOnly(
        backbone=model_cfg["backbone"],
        pretrained=bool(model_cfg.get("pretrained", True)),
        hidden_dim=int(model_cfg.get("hidden_dim", 256)),
        dropout=float(model_cfg.get("dropout", 0.2)),
    ).to(device)

    data_cfg = cfg["data"]
    train_tf, eval_tf = build_face_transforms(
        input_size=int(data_cfg["input_size"]),
        mean=model.input_mean,
        std=model.input_std,
    )

    all_records, ann_path = load_celeba_spoof_records(
        root=data_cfg["root"], split=data_cfg.get("train_split", "train")
    )
    print(f"Loaded {len(all_records):,} train-source records from {ann_path}")

    train_idx, dev_idx, split_method = split_train_dev_indices(
        all_records,
        dev_fraction=float(data_cfg["dev_fraction"]),
        seed=seed,
        group_aware=bool(data_cfg.get("group_aware_split", True)),
    )
    print(f"Train/dev split method: {split_method}")

    max_train = data_cfg.get("max_train_samples")
    max_dev = data_cfg.get("max_dev_samples")

    if args.smoke:
        max_train = min(int(max_train or 128), 128)
        max_dev = min(int(max_dev or 64), 64)

    train_records = subset_records(all_records, train_idx, max_train, seed=seed)
    dev_records = subset_records(all_records, dev_idx, max_dev, seed=seed + 1)

    print(f"Train records: {len(train_records):,}")
    print(f"Dev records:   {len(dev_records):,}")

    ds_kwargs = dict(
        root=data_cfg["root"],
        use_bbox=bool(data_cfg.get("use_bbox", True)),
        face_margin=float(data_cfg.get("face_margin", 1.20)),
        bbox_reference_size=data_cfg.get("bbox_reference_size", 224),
        bbox_format=data_cfg.get("bbox_format", "xywh"),
        strict_images=True,
    )

    train_ds = CelebASpoofDataset(
        records=train_records, transform=train_tf, **ds_kwargs
    )
    dev_ds = CelebASpoofDataset(records=dev_records, transform=eval_tf, **ds_kwargs)

    sampler = None
    if bool(data_cfg.get("balanced_sampling", True)):
        sampler = build_balanced_sampler(train_ds.labels)

    batch_size = int(data_cfg["batch_size"])
    num_workers = int(data_cfg.get("num_workers", 4))
    pin_memory = bool(data_cfg.get("pin_memory", True) and device.type == "cuda")

    if args.smoke:
        batch_size = min(batch_size, 16)
        num_workers = 0

    train_loader = make_loader(
        train_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        sampler=sampler,
    )
    dev_loader = make_loader(
        dev_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
    )

    criterion = build_auth_loss()
    optimizer = build_optimizer(model, cfg)

    epochs = int(cfg["train"]["epochs"])
    if args.smoke:
        epochs = min(epochs, 1)

    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = int(cfg["train"].get("warmup_epochs", 0) * len(train_loader))
    if args.smoke:
        warmup_steps = min(warmup_steps, max(1, len(train_loader) // 4))

    scheduler = make_warmup_cosine_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=float(cfg["train"].get("min_lr_ratio", 0.05)),
    )

    use_amp = bool(cfg["train"].get("amp", True) and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    run_dir = Path(cfg["experiment"]["output_dir"]) / cfg["experiment"]["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run directory: {run_dir}")

    best_acer = float("inf")
    history = []

    for epoch in range(1, epochs + 1):
        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler,
            scheduler=scheduler,
            grad_clip=float(cfg["train"].get("grad_clip", 0.0)),
            amp=bool(cfg["train"].get("amp", True)),
        )

        dev_df = collect_predictions(model, dev_loader, device)
        threshold, dev_metrics = find_best_acer_threshold(
            dev_df["label"].to_numpy(),
            dev_df["score_spoof"].to_numpy(),
            grid_size=int(cfg["eval"].get("threshold_grid_size", 1001)),
        )

        record = {"epoch": epoch, "train": train_stats, "dev": dev_metrics}
        history.append(record)

        print(
            f"[Epoch {epoch:02d}/{epochs:02d}] "
            f"loss={train_stats['loss']:.4f} "
            f"AUC={dev_metrics['auc']:.4f} "
            f"ACER={dev_metrics['acer']:.4f} "
            f"EER={dev_metrics['eer']:.4f} "
            f"thr={threshold:.3f}"
        )

        if dev_metrics["acer"] < best_acer:
            best_acer = float(dev_metrics["acer"])
            save_checkpoint(
                run_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_acer=best_acer,
                threshold=threshold,
                config=cfg,
            )
            dev_df.assign(
                prediction=(dev_df["score_spoof"] >= threshold).astype(int)
            ).to_csv(run_dir / "dev_predictions_best.csv", index=False)

            subgroups = subgroup_metrics(
                dev_df,
                threshold=threshold,
                columns=cfg["eval"].get(
                    "subgroup_columns", ["spoof_type", "illumination", "environment"]
                ),
                min_samples=int(cfg["eval"].get("subgroup_min_samples", 20)),
            )
            (run_dir / "dev_subgroups_best.json").write_text(
                json.dumps(json_safe(subgroups), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    (run_dir / "history.json").write_text(
        json.dumps(json_safe(history), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Training complete. Best DEV ACER: {best_acer:.6f}")
    print(f"Best checkpoint: {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
