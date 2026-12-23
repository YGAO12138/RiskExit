from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from datasets.phase1 import CelebASpoofDataset, load_celeba_spoof_records
from datasets.transforms import build_face_transforms
from engine.evaluator import collect_predictions, evaluate_predictions, subgroup_metrics
from models.auth_face_only import AuthFaceOnly
from utils.checkpoint import load_checkpoint
from utils.config import load_config
from utils.device import get_device
from utils.seed import set_seed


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
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["experiment"]["seed"]))

    device = get_device()
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    model_cfg = cfg["model"]
    model = AuthFaceOnly(
        backbone=model_cfg["backbone"],
        pretrained=False,
        hidden_dim=int(model_cfg.get("hidden_dim", 256)),
        dropout=float(model_cfg.get("dropout", 0.2)),
    ).to(device)

    checkpoint = load_checkpoint(
        args.checkpoint, model=model, map_location=device, strict=True
    )

    threshold = checkpoint.get("threshold")
    if threshold is None:
        raise ValueError(
            "Checkpoint has no DEV-calibrated threshold. Do not tune threshold on TEST."
        )
    threshold = float(threshold)
    print(f"Using fixed DEV threshold: {threshold:.6f}")

    data_cfg = cfg["data"]
    split = args.split or data_cfg.get("test_split", "test")

    records, ann_path = load_celeba_spoof_records(root=data_cfg["root"], split=split)
    max_test = data_cfg.get("max_test_samples")
    if max_test is not None:
        records = records[: int(max_test)]

    print(f"Loaded {len(records):,} {split} records from {ann_path}")

    _, eval_tf = build_face_transforms(
        input_size=int(data_cfg["input_size"]),
        mean=model.input_mean,
        std=model.input_std,
    )

    dataset = CelebASpoofDataset(
        root=data_cfg["root"],
        records=records,
        transform=eval_tf,
        use_bbox=bool(data_cfg.get("use_bbox", True)),
        face_margin=float(data_cfg.get("face_margin", 1.20)),
        bbox_reference_size=data_cfg.get("bbox_reference_size", 224),
        bbox_format=data_cfg.get("bbox_format", "xywh"),
        strict_images=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=int(data_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(data_cfg.get("num_workers", 4)),
        pin_memory=bool(data_cfg.get("pin_memory", True) and device.type == "cuda"),
        persistent_workers=bool(int(data_cfg.get("num_workers", 4)) > 0),
    )

    df = collect_predictions(model, loader, device)
    metrics = evaluate_predictions(df, threshold)

    print(json.dumps(json_safe(metrics), ensure_ascii=False, indent=2))

    run_dir = Path(args.checkpoint).expanduser().resolve().parent
    pred_path = run_dir / f"{split}_predictions.csv"
    metric_path = run_dir / f"{split}_metrics.json"
    subgroup_path = run_dir / f"{split}_subgroups.json"

    df.assign(prediction=(df["score_spoof"] >= threshold).astype(int)).to_csv(
        pred_path, index=False
    )

    metric_path.write_text(
        json.dumps(json_safe(metrics), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    subgroups = subgroup_metrics(
        df,
        threshold=threshold,
        columns=cfg["eval"].get(
            "subgroup_columns", ["spoof_type", "illumination", "environment"]
        ),
        min_samples=int(cfg["eval"].get("subgroup_min_samples", 20)),
    )
    subgroup_path.write_text(
        json.dumps(json_safe(subgroups), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Saved predictions: {pred_path}")
    print(f"Saved metrics:     {metric_path}")
    print(f"Saved subgroups:   {subgroup_path}")


if __name__ == "__main__":
    main()
