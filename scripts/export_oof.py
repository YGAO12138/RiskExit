"""Export one held-out fold for the two OOF feature builders.

New release utility. Run after fitting both temporary models on the same
fold. Only inference on its held-out subjects is permitted. Use trusted
local training checkpoints, which include optimizer and protocol metadata.
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from datasets.celeba_spoof_attributes import (
    FACE_ATTRIBUTE_NAMES,
    CelebASpoofMultiScaleContextAttributeDataset,
)
from engine.multistage_protocol import oof_provenance
from models.face_attribute_heads import MultiStageFaceAttributeHeads
from scripts.train_face_attribute_heads import (
    build_frozen_baseline,
    validate_baseline_b_checkpoint,
)
from scripts.train_oof_temporary_b import validate_oof_split


def index_digest(indices):
    return hashlib.sha256(
        np.asarray(np.sort(indices), dtype="<i8").tobytes()
    ).hexdigest()


def check_fold(folds, fold, subjects, checkpoints, invalid=()):
    train = folds[f"fold{fold}_train_idx"]
    held = folds[f"fold{fold}_holdout_idx"]
    dev = folds["valid_original_dev_idx"]
    original = folds["valid_original_train_idx"]
    for values in (train, held, dev, original):
        if not values.size or values.dtype.kind not in "iu":
            raise ValueError("Expected nonempty integer arrays in fold NPZ.")
    validate_oof_split(
        train_indices=train,
        heldout_indices=held,
        dev_indices=dev,
        valid_original_train_indices=original,
        invalid_indices=invalid,
        total_records=len(subjects),
    )
    fit_ids, held_ids, dev_ids = (
        {str(subjects[i]) for i in part} for part in (train, held, dev)
    )
    if fit_ids & held_ids or fit_ids & dev_ids or held_ids & dev_ids:
        raise ValueError(
            "Subject leakage across training, held-out or development rows."
        )
    expected = oof_provenance(fold, train, dev)
    for ckpt in checkpoints:
        if any(ckpt.get(key) != value for key, value in expected.items()):
            raise ValueError(
                "Checkpoint fold or training/DEV indices do not match. Use temporary fold models."
            )
    return held


def create_arrays(directory, n):
    arrays = {}

    def field(stream, name, dtype, *shape):
        arrays[stream, name] = np.lib.format.open_memmap(
            directory / stream / f"{name}.npy",
            mode="w+",
            dtype=dtype,
            shape=(n, *shape),
        )

    for stream in ("auth", "attributes"):
        (directory / stream).mkdir()
        field(stream, "original_index", np.int64)
        field(stream, "label", np.uint8)
    field("attributes", "face_attribute_mask", np.uint8)
    for stage, width in ((2, 176), (3, 224)):
        field("auth", f"stage{stage}_logit", np.float32)
        field("auth", f"stage{stage}_fused_feature", np.float32, width)
        field("attributes", f"stage{stage}_attribute_embedding", np.float32, 128)
        field("attributes", f"stage{stage}_attribute_logits", np.float32, 40)
        field("attributes", f"stage{stage}_attribute_error", np.int8, 40)
    return arrays


@torch.inference_mode()
def write_rows(directory, loader, held, model, heads, device):
    arrays = create_arrays(directory, len(held))
    start = 0
    for batch in loader:
        index = batch["original_index"].numpy()
        rows = slice(start, start + len(index))
        if not np.array_equal(held[rows], index):
            raise ValueError("Loader changed held-out annotation order.")
        label = batch["label"].numpy()
        mask = batch["face_attribute_mask"].numpy()
        if not np.array_equal(mask, label == 0):
            raise ValueError("Attribute supervision must be genuine-only.")
        result = model(
            batch["face_image"].to(device),
            batch["context_low_image"].to(device),
            batch["context_high_image"].to(device),
        )
        attributes = heads(*(result[f"stage{s}_face_feature"] for s in (2, 3, 4)))
        for stream in ("auth", "attributes"):
            arrays[stream, "original_index"][rows] = index
            arrays[stream, "label"][rows] = label
        arrays["attributes", "face_attribute_mask"][rows] = mask
        for stage in (2, 3):
            prefix = f"stage{stage}_attribute_"
            prediction = attributes[prefix + "logits"].cpu() >= 0
            errors = (prediction != batch["face_attributes"]).numpy().astype(np.int8)
            errors[mask == 0] = -1
            arrays["attributes", prefix + "error"][rows] = errors
            for stream, outputs, names in (
                ("auth", result, ("logit", "fused_feature")),
                ("attributes", attributes, ("attribute_embedding", "attribute_logits")),
            ):
                for suffix in names:
                    field = f"stage{stage}_{suffix}"
                    values = outputs[field].cpu().numpy()
                    target = arrays[stream, field][rows]
                    if target.shape != values.shape or not np.isfinite(values).all():
                        raise ValueError(f"Invalid {field} batch at offset {start}.")
                    target[:] = values
        start = rows.stop
    if start != len(held):
        raise ValueError("Incomplete fold inference.")
    for array in arrays.values():
        array.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--fold-id", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument(
        "--oof-folds-path", type=Path, default=Path("outputs/splits/oof.npz")
    )
    parser.add_argument(
        "--bbox-cache-path",
        type=Path,
        default=Path("outputs/bbox_cache/celeba_spoof_train_bbox.npy"),
    )
    parser.add_argument("--base-checkpoint", type=Path)
    parser.add_argument("--attribute-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args(argv)
    fold = args.fold_id
    project = Path("outputs/oof_gate_B_seed42")
    temporary = project / "temporary_b" / f"fold{fold}"
    destination = args.output_dir or project / "exports" / f"fold{fold}"
    if destination.exists():
        raise FileExistsError(
            f"{destination} already exists. Choose a new output directory."
        )
    fas = torch.load(
        args.base_checkpoint or temporary / "checkpoints/best_auc.pt",
        map_location="cpu",
        weights_only=True,
    )
    attr = torch.load(
        args.attribute_checkpoint
        or temporary / "attributes/checkpoints/best_mean_macro_auc.pt",
        map_location="cpu",
        weights_only=True,
    )
    validate_baseline_b_checkpoint(fas)
    if (
        tuple(attr["attribute_names"]) != FACE_ATTRIBUTE_NAMES
        or attr["projection_dim"] != 128
    ):
        raise ValueError("Incompatible attribute schema or embedding width.")
    device = torch.device(args.device)
    model = build_frozen_baseline(fas, device)
    heads = MultiStageFaceAttributeHeads(
        model.stage2_dim, model.stage3_dim, model.stage4_dim
    )
    heads.load_state_dict(attr["attribute_heads"], strict=True)
    heads.to(device).eval()
    face_mean, face_std = model.get_face_input_normalization()
    context_mean, context_std = model.get_context_input_normalization()
    data = CelebASpoofMultiScaleContextAttributeDataset(
        root=args.root,
        split="train",
        train=False,
        bbox_cache_path=args.bbox_cache_path,
        face_input_size=fas["face_input_size"],
        context_low_input_size=fas["context_low_input_size"],
        context_high_input_size=fas["context_high_input_size"],
        crop_margin=fas["crop_margin"],
        face_mean=face_mean,
        face_std=face_std,
        context_mean=context_mean,
        context_std=context_std,
    )
    boxes = data.bbox_cache
    invalid = np.flatnonzero(
        ~np.isfinite(boxes).all(axis=1) | (boxes[:, 2:] <= 0).any(axis=1)
    )
    with np.load(args.oof_folds_path, allow_pickle=False) as folds:
        held = check_fold(folds, fold, data.subject_ids, (fas, attr), invalid)
    loader = DataLoader(
        Subset(data, held.tolist()),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        write_rows(bundle, loader, held, model, heads, device)
        manifest = {
            "fold_id": fold,
            "rows": len(held),
            "heldout_indices_sha256": index_digest(held),
        }
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        bundle.rename(destination)
    print(f"Exported {len(held)} held-out rows to {destination}")


if __name__ == "__main__":
    main()
