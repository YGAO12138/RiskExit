from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


# Project root

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.face_risk_gate import FaceRiskGate


# G2_auth compatibility model
#
# Locked pilot architecture:
#
#   6 -> 32 -> 16 -> 1
#
# Parameter count:
#   865


class AuthRiskGateCompat(nn.Module):
    def __init__(
        self,
        input_dim: int = 6,
        hidden_dim1: int = 32,
        hidden_dim2: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1),
            nn.LayerNorm(hidden_dim1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.LayerNorm(hidden_dim2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# JSON helper


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# Checkpoint helpers


def get_state_dict(checkpoint):
    for key in ["model", "model_state_dict", "state_dict"]:
        if key in checkpoint:
            state_dict = checkpoint[key]
            break
    else:
        if all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
            state_dict = checkpoint
        else:
            raise RuntimeError("Could not locate model state_dict inside checkpoint.")
    clean_state_dict = {}
    for key, value in state_dict.items():
        new_key = key
        for prefix in ["module.", "model."]:
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
        clean_state_dict[new_key] = value
    return clean_state_dict


def load_state_dict_flexible(model, checkpoint, model_name: str):
    state_dict = get_state_dict(checkpoint)

    # First try exact key matching.
    try:
        model.load_state_dict(state_dict, strict=True)
        print(f"[Checkpoint] {model_name}: state_dict loaded directly.")
        return
    except RuntimeError as exc:
        direct_error = exc
        print(f"[Checkpoint] {model_name}: direct key matching failed.")
        print("[Checkpoint] Trying order/shape-compatible remapping...")

    # Fallback:
    # same architecture, different key names.
    #
    # Only accept when parameter order AND shapes match.
    source_items = list(state_dict.items())
    target_state = model.state_dict()
    target_items = list(target_state.items())
    if len(source_items) != len(target_items):
        raise RuntimeError(
            f"{model_name}: checkpoint has "
            f"{len(source_items)} tensors, model expects "
            f"{len(target_items)} tensors."
        ) from direct_error
    remapped = {}
    for (source_name, source_tensor), (target_name, target_tensor) in zip(
        source_items, target_items
    ):
        if tuple(source_tensor.shape) != tuple(target_tensor.shape):
            raise RuntimeError(
                f"{model_name}: incompatible checkpoint.\n"
                f"Source: {source_name} "
                f"{tuple(source_tensor.shape)}\n"
                f"Target: {target_name} "
                f"{tuple(target_tensor.shape)}"
            ) from direct_error
        remapped[target_name] = source_tensor
    model.load_state_dict(remapped, strict=True)
    print(f"[Checkpoint] {model_name}: loaded by verified order/shape remapping.")


def checkpoint_array(checkpoint, key: str, expected_dim: int, description: str):
    if key not in checkpoint:
        raise RuntimeError(f"{description}: missing checkpoint key '{key}'.")
    value = checkpoint[key]
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    value = np.asarray(value, dtype=np.float32).reshape(-1)
    if value.shape != (expected_dim,):
        raise RuntimeError(
            f"{description}: expected shape ({expected_dim},), got {value.shape}"
        )
    return value


# tau2_auth JSON


def load_selected_tau2_auth(path: Path):
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)

    # Preferred exact top-level keys.
    for key in ["selected_tau2_auth", "tau2_auth", "selected_tau"]:
        if key in obj:
            value = obj[key]
            if isinstance(value, (int, float)):
                return float(value)

    # Common nested selected operating point.
    selected_op = obj.get("selected_operating_point")
    if isinstance(selected_op, dict):
        for key in ["tau2_auth", "tau", "threshold"]:
            if key in selected_op:
                value = selected_op[key]
                if isinstance(value, (int, float)):
                    return float(value)
    raise RuntimeError(
        "Could not find selected tau2_auth in:\n"
        f"{path}\n"
        "Expected one of: selected_tau2_auth, "
        "tau2_auth, selected_tau, or "
        "selected_operating_point."
    )


# Efficient row extraction
#
# IMPORTANT:
#
# - mmap only for sequential reading.
# - NO mmap + arbitrary fancy indexing.
# - scan contiguous chunks.
# - only keep selected rows.
#
# Numerically identical to selecting those same rows
# from the complete array.


def gather_rows_sequential(
    path: Path,
    rows: np.ndarray,
    *,
    expected_cols: int,
    chunk_rows: int = 8192,
    output_dtype=np.float32,
    description: str,
):
    start_time = time.time()
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    if len(rows) == 0:
        raise RuntimeError(f"{description}: requested row set is empty.")
    if len(np.unique(rows)) != len(rows):
        raise RuntimeError(f"{description}: duplicate requested rows.")
    print()
    print(f"[I/O] Opening {description} using sequential mmap:")
    print(f"      {path}")
    array = np.load(path, mmap_mode="r")
    if array.ndim != 2:
        raise RuntimeError(f"{description}: expected 2D array, got shape {array.shape}")
    n_rows = int(array.shape[0])
    n_cols = int(array.shape[1])
    if n_cols != expected_cols:
        raise RuntimeError(
            f"{description}: expected {expected_cols} columns, got {n_cols}"
        )
    if rows.min() < 0 or rows.max() >= n_rows:
        raise RuntimeError(f"{description}: requested row out of range.")

    # Sort requested rows for sequential extraction.
    sort_order = np.argsort(rows, kind="stable")
    sorted_rows = rows[sort_order]

    # This boolean mask is tiny:
    # 222,939 elements ~= 0.22 MB.
    requested_mask = np.zeros(n_rows, dtype=bool)
    requested_mask[sorted_rows] = True
    collected_blocks = []
    collected_rows = []
    total_chunks = (n_rows + chunk_rows - 1) // chunk_rows
    last_report = -1
    for chunk_index, start in enumerate(range(0, n_rows, chunk_rows)):
        end = min(start + chunk_rows, n_rows)
        local_requested = requested_mask[start:end]
        if np.any(local_requested):
            # IMPORTANT:
            # materialize ONE CONTIGUOUS row block.
            #
            # This avoids arbitrary memmap fancy indexing.
            contiguous_block = np.array(array[start:end], copy=True)
            selected_block = contiguous_block[local_requested]
            selected_block = np.asarray(selected_block, dtype=output_dtype)
            selected_rows = np.flatnonzero(local_requested) + start
            collected_blocks.append(selected_block)
            collected_rows.append(selected_rows)

        # Progress at ~25%, 50%, 75%, 100%.
        percent = int(100 * (chunk_index + 1) / total_chunks)
        report_bucket = percent // 25
        if report_bucket > last_report and percent >= 25:
            last_report = report_bucket
            print(f"[I/O] {description}: {min(percent, 100)}%")
    if len(collected_blocks) == 0:
        raise RuntimeError(f"{description}: no requested rows extracted.")
    gathered_sorted = np.concatenate(collected_blocks, axis=0)
    gathered_row_ids = np.concatenate(collected_rows, axis=0)

    # Strict verification of extracted row identity.
    if not np.array_equal(gathered_row_ids, sorted_rows):
        raise RuntimeError(f"{description}: extracted row identity mismatch.")

    # Restore ORIGINAL requested-row ordering.
    inverse_sort = np.empty_like(sort_order)
    inverse_sort[sort_order] = np.arange(len(sort_order))
    gathered = gathered_sorted[inverse_sort]
    if gathered.shape != (len(rows), expected_cols):
        raise RuntimeError(f"{description}: output shape mismatch: {gathered.shape}")
    elapsed = time.time() - start_time
    print(f"[I/O] {description}: extracted {len(rows)} rows in {elapsed:.2f}s.")

    # Release memmap
    del array
    return np.ascontiguousarray(gathered, dtype=output_dtype)


# Threshold selection
#
# Runtime rule:
#
#   face_score < tau  -> EXIT
#   face_score >= tau -> CONTINUE
#
# Find highest tau satisfying target high-risk recall.
# This maximizes exit fraction under that recall constraint.


def select_operating_point(
    *, face_score, true_face_risk, high_risk_mask, target_recall
):
    face_score = np.asarray(face_score, dtype=np.float64)
    true_face_risk = np.asarray(true_face_risk, dtype=np.float64)
    high_risk_mask = np.asarray(high_risk_mask, dtype=bool)
    n = len(face_score)
    if not (len(true_face_risk) == len(high_risk_mask) == n):
        raise RuntimeError("Operating-point input length mismatch.")
    high_count = int(high_risk_mask.sum())
    if high_count == 0:
        raise RuntimeError("No high-risk Face samples in eligible set.")

    # Highest predicted risk first.
    order = np.argsort(-face_score, kind="stable")
    sorted_score = face_score[order]
    sorted_high = high_risk_mask[order].astype(np.int64)
    cumulative_high = np.cumsum(sorted_high)

    # Evaluate thresholds only after complete equal-score
    # groups so threshold semantics remain exact.
    group_end_mask = np.ones(n, dtype=bool)
    if n > 1:
        group_end_mask[:-1] = sorted_score[:-1] != sorted_score[1:]
    group_end_indices = np.flatnonzero(group_end_mask)
    selected_tau = None
    for end_index in group_end_indices:
        caught = int(cumulative_high[end_index])
        recall = caught / high_count
        if recall + 1e-12 >= target_recall:
            selected_tau = float(sorted_score[end_index])
            break
    if selected_tau is None:
        selected_tau = float(np.min(face_score))

    # Exact runtime decision.
    continue_mask = face_score >= selected_tau
    exit_mask = face_score < selected_tau
    continue_count = int(continue_mask.sum())
    exit_count = int(exit_mask.sum())
    caught_high = int(np.logical_and(high_risk_mask, continue_mask).sum())
    missed_high = int(np.logical_and(high_risk_mask, exit_mask).sum())
    achieved_recall = caught_high / high_count

    # EXIT diagnostics
    if exit_count > 0:
        exit_true_risk = true_face_risk[exit_mask]
        exit_high = high_risk_mask[exit_mask]
        exit_mean_true_risk = float(exit_true_risk.mean())
        exit_median_true_risk = float(np.median(exit_true_risk))
        exit_max_true_risk = float(exit_true_risk.max())
        exit_high_risk_rate = float(exit_high.mean())
    else:
        exit_mean_true_risk = None
        exit_median_true_risk = None
        exit_max_true_risk = None
        exit_high_risk_rate = None

    # CONTINUE diagnostics
    if continue_count > 0:
        continue_true_risk = true_face_risk[continue_mask]
        continue_high = high_risk_mask[continue_mask]
        continue_mean_true_risk = float(continue_true_risk.mean())
        continue_median_true_risk = float(np.median(continue_true_risk))
        continue_high_risk_rate = float(continue_high.mean())
    else:
        continue_mean_true_risk = None
        continue_median_true_risk = None
        continue_high_risk_rate = None
    return {
        "target_high_risk_recall": float(target_recall),
        "tau2_face": float(selected_tau),
        "eligible_samples": int(n),
        "high_risk_samples": int(high_count),
        "high_risk_base_rate": float(high_count / n),
        "continue_samples": int(continue_count),
        "continue_fraction": float(continue_count / n),
        "exit_samples": int(exit_count),
        "exit_fraction": float(exit_count / n),
        "high_risk_caught": int(caught_high),
        "high_risk_missed": int(missed_high),
        "high_risk_recall": float(achieved_recall),
        "exit_mean_true_face_risk": (exit_mean_true_risk),
        "exit_median_true_face_risk": (exit_median_true_risk),
        "exit_max_true_face_risk": (exit_max_true_risk),
        "exit_high_risk_rate": (exit_high_risk_rate),
        "continue_mean_true_face_risk": (continue_mean_true_risk),
        "continue_median_true_face_risk": (continue_median_true_risk),
        "continue_high_risk_rate": (continue_high_risk_rate),
    }


# Main


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Optimized G2_face calibration. "
            "Protocol identical to previous version; "
            "only I/O path is optimized."
        )
    )
    parser.add_argument("--face-gate-dir", required=True)
    parser.add_argument("--face-checkpoint", required=True)
    parser.add_argument("--auth-feature-dir", required=True)
    parser.add_argument("--auth-checkpoint", required=True)
    parser.add_argument("--auth-calibration-json", required=True)
    parser.add_argument("--formal-split-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--selected-target", type=float, default=0.95)
    parser.add_argument("--chunk-rows", type=int, default=8192)
    args = parser.parse_args()

    # Paths
    face_gate_dir = Path(args.face_gate_dir)
    auth_feature_dir = Path(args.auth_feature_dir)
    face_checkpoint_path = Path(args.face_checkpoint)
    auth_checkpoint_path = Path(args.auth_checkpoint)
    auth_calibration_json_path = Path(args.auth_calibration_json)
    formal_split_path = Path(args.formal_split_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print()
    print("=" * 110)
    print("G2_FACE GATE CALIBRATION — OPTIMIZED I/O")
    print("=" * 110)
    print("Device:", device)
    print("Protocol changed:", False)
    print("Only I/O implementation changed:", True)

    # Load SMALL arrays first
    #
    # These are only a few MB.
    face_label_path = face_gate_dir / "label.npy"
    face_index_path = face_gate_dir / "original_index.npy"
    face_target_path = face_gate_dir / "stage2_face_risk_target.npy"
    auth_label_path = auth_feature_dir / "label.npy"
    auth_index_path = auth_feature_dir / "original_index.npy"
    print()
    print("[Load] Small metadata arrays...")
    face_label = np.load(face_label_path).astype(np.uint8, copy=False)
    face_original_index = np.load(face_index_path).astype(np.int64, copy=False)
    face_target = np.load(face_target_path).astype(np.float32, copy=False).reshape(-1)
    auth_label = np.load(auth_label_path).astype(np.uint8, copy=False)
    auth_original_index = np.load(auth_index_path).astype(np.int64, copy=False)
    n = len(face_label)
    if not (
        len(face_original_index)
        == len(face_target)
        == len(auth_label)
        == len(auth_original_index)
        == n
    ):
        raise RuntimeError("Metadata array length mismatch.")

    # Strict Face/Auth alignment
    if not np.array_equal(face_original_index, auth_original_index):
        raise RuntimeError("Face/Auth original_index mismatch.")
    if not np.array_equal(face_label, auth_label):
        raise RuntimeError("Face/Auth label mismatch.")
    print("Face/Auth alignment: OK")
    print("Total OOF samples:", n)

    # Shared Gate-Calib split
    split = np.load(formal_split_path)
    if "gate_calib_rows" not in split.files:
        raise RuntimeError("formal split missing gate_calib_rows.")
    calib_rows = split["gate_calib_rows"].astype(np.int64)
    print("Gate-Calib rows:", len(calib_rows))

    # Known Fold0 pilot should be 32295.
    if "fold0_pilot" in str(formal_split_path) and len(calib_rows) != 32295:
        raise RuntimeError("Fold0 pilot Gate-Calib should contain 32295 rows.")

    # Face supervision is TRUE LIVE only
    calib_live_rows = calib_rows[face_label[calib_rows] == 0]
    print("Gate-Calib true Live:", len(calib_live_rows))

    # From previous training result:
    # Gate-Calib Live = 10843
    if "fold0_pilot" in str(formal_split_path) and len(calib_live_rows) != 10843:
        raise RuntimeError("Fold0 pilot Gate-Calib Live should contain 10843 samples.")

    # Efficiently extract ONLY these 10843 rows
    #
    # NO full-array np.load(...).astype(...)
    # NO arbitrary mmap fancy indexing
    face_x_path = face_gate_dir / "x2_face.npy"
    auth_x_path = auth_feature_dir / "x2_auth.npy"
    x2_face_calib_live = gather_rows_sequential(
        face_x_path,
        calib_live_rows,
        expected_cols=154,
        chunk_rows=(args.chunk_rows),
        output_dtype=np.float32,
        description="x2_face",
    )
    x2_auth_calib_live = gather_rows_sequential(
        auth_x_path,
        calib_live_rows,
        expected_cols=182,
        chunk_rows=(args.chunk_rows),
        output_dtype=np.float32,
        description="x2_auth",
    )
    print()
    print("[I/O] Required Gate-Calib Live features loaded.")
    print("x2_face_calib_live:", x2_face_calib_live.shape)
    print("x2_auth_calib_live:", x2_auth_calib_live.shape)

    # Load frozen G2_face
    print()
    print("[Model] Loading frozen G2_face checkpoint...")
    face_checkpoint = torch.load(
        face_checkpoint_path, map_location="cpu", weights_only=True
    )
    face_arch = face_checkpoint.get("architecture", {})
    face_model = FaceRiskGate(
        input_dim=int(face_arch.get("input_dim", 154)),
        hidden_dim1=int(face_arch.get("hidden_dim1", 64)),
        hidden_dim2=int(face_arch.get("hidden_dim2", 32)),
        dropout=float(face_arch.get("dropout", 0.1)),
    )
    load_state_dict_flexible(face_model, face_checkpoint, "G2_face")
    face_model = face_model.to(device)
    face_model.eval()
    face_mean = checkpoint_array(
        face_checkpoint, "feature_mean", 154, "G2_face feature mean"
    )
    face_std = checkpoint_array(
        face_checkpoint, "feature_std", 154, "G2_face feature std"
    )
    if "high_risk_cutoff_train_q90" not in face_checkpoint:
        raise RuntimeError("G2_face checkpoint missing high_risk_cutoff_train_q90.")
    high_risk_cutoff = float(face_checkpoint["high_risk_cutoff_train_q90"])
    print("Frozen Face high-risk cutoff:", high_risk_cutoff)

    # Face scores
    normalized_face = (x2_face_calib_live - face_mean) / face_std
    face_tensor = torch.from_numpy(
        np.ascontiguousarray(normalized_face, dtype=np.float32)
    ).to(device)
    with torch.inference_mode():
        face_score = torch.sigmoid(face_model(face_tensor)).detach().cpu().numpy()
    face_score = np.asarray(face_score, dtype=np.float32)
    true_face_risk = face_target[calib_live_rows].astype(np.float32, copy=False)

    # Load frozen G2_auth
    print()
    print("[Model] Loading frozen G2_auth checkpoint...")
    auth_checkpoint = torch.load(
        auth_checkpoint_path, map_location="cpu", weights_only=True
    )
    auth_arch = auth_checkpoint.get("architecture", {})
    auth_model = AuthRiskGateCompat(
        input_dim=int(auth_arch.get("input_dim", 6)),
        hidden_dim1=int(auth_arch.get("hidden_dim1", 32)),
        hidden_dim2=int(auth_arch.get("hidden_dim2", 16)),
        dropout=float(auth_arch.get("dropout", 0.1)),
    )
    load_state_dict_flexible(auth_model, auth_checkpoint, "G2_auth")
    auth_model = auth_model.to(device)
    auth_model.eval()
    auth_mean = checkpoint_array(
        auth_checkpoint, "feature_mean", 6, "G2_auth feature mean"
    )
    auth_std = checkpoint_array(
        auth_checkpoint, "feature_std", 6, "G2_auth feature std"
    )

    # x2_auth layout:
    #
    # 0:176   stage2_fused
    # 176:182 phi2
    #
    # phi2:
    #
    # [ p2,
    #   z2,
    #   H2,
    #   p2-theta2,
    #   |p2-theta2|,
    #   yhat2 ]
    phi2 = x2_auth_calib_live[:, 176:182]
    if phi2.shape != (len(calib_live_rows), 6):
        raise RuntimeError(f"phi2 shape mismatch: {phi2.shape}")

    # Last column is predicted class:
    # 0 Live, 1 Spoof.
    stage2_pred_raw = phi2[:, 5]
    stage2_pred = np.rint(stage2_pred_raw).astype(np.uint8)
    if not np.all(np.isin(stage2_pred, [0, 1])):
        raise RuntimeError("Unexpected Stage2 prediction values.")
    normalized_auth = (phi2 - auth_mean) / auth_std
    auth_tensor = torch.from_numpy(
        np.ascontiguousarray(normalized_auth, dtype=np.float32)
    ).to(device)
    with torch.inference_mode():
        auth_score = torch.sigmoid(auth_model(auth_tensor)).detach().cpu().numpy()
    auth_score = np.asarray(auth_score, dtype=np.float32)

    # Frozen tau2_auth
    tau2_auth = load_selected_tau2_auth(auth_calibration_json_path)
    print()
    print("Frozen tau2_auth:", tau2_auth)

    # Actual Face-Gate eligibility
    #
    # calib_live_rows already means GT Live.
    #
    # additionally require:
    #
    #   Stage2 predicted Live
    #
    # AND
    #
    #   r2_auth < tau2_auth
    #
    predicted_live_mask = stage2_pred == 0
    auth_eligible_mask = auth_score < tau2_auth
    face_eligible_mask = predicted_live_mask & auth_eligible_mask
    eligible_rows = calib_live_rows[face_eligible_mask]
    eligible_original_index = face_original_index[eligible_rows]
    eligible_face_score = face_score[face_eligible_mask]
    eligible_true_face_risk = true_face_risk[face_eligible_mask]
    eligible_auth_score = auth_score[face_eligible_mask]
    high_risk_mask = eligible_true_face_risk >= high_risk_cutoff

    # Diagnostics
    print()
    print("=" * 110)
    print("FACE-GATE ELIGIBILITY ON GATE-CALIB")
    print("=" * 110)
    print("Gate-Calib total:", len(calib_rows))
    print("Gate-Calib true Live:", len(calib_live_rows))
    print("True Live predicted Live:", int(predicted_live_mask.sum()))
    print("True Live Auth-eligible:", int(auth_eligible_mask.sum()))
    print(
        "Face-Gate eligible (GT Live + Pred Live + Auth eligible):", len(eligible_rows)
    )
    print(
        "Face-Gate eligible fraction of Gate-Calib true Live:",
        float(len(eligible_rows) / len(calib_live_rows)),
    )
    print()
    print("Eligible mean true Face risk:", float(eligible_true_face_risk.mean()))
    print("Eligible median true Face risk:", float(np.median(eligible_true_face_risk)))
    print("Eligible high-risk samples:", int(high_risk_mask.sum()))
    print("Eligible high-risk base rate:", float(high_risk_mask.mean()))
    if int(high_risk_mask.sum()) == 0:
        raise RuntimeError("No high-risk Face samples in eligible set.")

    # Operating points
    recall_targets = [0.90, 0.95, 0.98, 1.00]
    operating_points = {}
    print()
    print("=" * 110)
    print("TAU2_FACE OPERATING POINTS")
    print("=" * 110)
    for target_recall in recall_targets:
        result = select_operating_point(
            face_score=(eligible_face_score),
            true_face_risk=(eligible_true_face_risk),
            high_risk_mask=(high_risk_mask),
            target_recall=(target_recall),
        )
        key = f"{target_recall:.2f}"
        operating_points[key] = result
        print()
        print(f"[Target High-Risk Recall = {target_recall:.0%}]")
        print("tau2_face:", result["tau2_face"])
        print("Achieved high-risk recall:", result["high_risk_recall"])
        print(
            "High-risk caught / total:",
            f"{result['high_risk_caught']}/{result['high_risk_samples']}",
        )
        print("High-risk missed:", result["high_risk_missed"])
        print(
            "Face-eligible EXIT:",
            result["exit_samples"],
            f"({result['exit_fraction']:.6f})",
        )
        print(
            "Face-eligible CONTINUE:",
            result["continue_samples"],
            f"({result['continue_fraction']:.6f})",
        )
        print("Exit mean true Face risk:", result["exit_mean_true_face_risk"])
        print("Continue mean true Face risk:", result["continue_mean_true_face_risk"])
        print("Exit high-risk rate:", result["exit_high_risk_rate"])
        print("Continue high-risk rate:", result["continue_high_risk_rate"])

    # Selected pilot operating point
    #
    # Current protocol:
    # 95% high-risk recall
    selected_key = f"{args.selected_target:.2f}"
    if selected_key not in operating_points:
        raise RuntimeError(
            f"Selected target "
            f"{args.selected_target} "
            f"is not among evaluated operating points."
        )
    selected = operating_points[selected_key]
    tau2_face = float(selected["tau2_face"])

    # Save detailed Gate-Calib scores
    #
    # These allow exact future reproducibility / comparison.
    np.savez(
        output_dir / "g2_face_gate_calib_scores.npz",
        # All Gate-Calib true Live
        calib_live_rows=(calib_live_rows.astype(np.int64)),
        original_index=(face_original_index[calib_live_rows].astype(np.int64)),
        true_face_risk=(true_face_risk.astype(np.float32)),
        face_risk_score=(face_score.astype(np.float32)),
        auth_risk_score=(auth_score.astype(np.float32)),
        stage2_pred=(stage2_pred.astype(np.uint8)),
        predicted_live_mask=(predicted_live_mask.astype(np.uint8)),
        auth_eligible_mask=(auth_eligible_mask.astype(np.uint8)),
        face_eligible_mask=(face_eligible_mask.astype(np.uint8)),
        # Face eligible subset
        eligible_rows=(eligible_rows.astype(np.int64)),
        eligible_original_index=(eligible_original_index.astype(np.int64)),
        eligible_face_score=(eligible_face_score.astype(np.float32)),
        eligible_auth_score=(eligible_auth_score.astype(np.float32)),
        eligible_true_face_risk=(eligible_true_face_risk.astype(np.float32)),
        eligible_high_risk_mask=(high_risk_mask.astype(np.uint8)),
        # Frozen thresholds
        high_risk_cutoff=np.asarray(high_risk_cutoff, dtype=np.float32),
        tau2_auth=np.asarray(tau2_auth, dtype=np.float32),
        tau2_face=np.asarray(tau2_face, dtype=np.float32),
    )

    # Save summary JSON
    summary = {
        "experiment": ("g2_face_gate_calibration"),
        "implementation": ("optimized_sequential_mmap_chunk_reader"),
        "protocol_changed": (False),
        "protocol": (
            "Gate-Calib only; GT Live + Stage2 predicted Live + G2_auth eligible"
        ),
        "runtime_controller_rule": (
            "if Auth predicts Spoof and auth risk is low, "
            "Face Gate is bypassed; "
            "Face Gate only controls Auth-predicted-Live "
            "quality exits"
        ),
        "face_checkpoint": str(face_checkpoint_path),
        "auth_checkpoint": str(auth_checkpoint_path),
        "auth_calibration_json": str(auth_calibration_json_path),
        "formal_split_path": str(formal_split_path),
        "tau2_auth": float(tau2_auth),
        "high_risk_definition": ("e2_face >= Gate-Train q90"),
        "high_risk_cutoff": float(high_risk_cutoff),
        "gate_calib_total": int(len(calib_rows)),
        "gate_calib_true_live": int(len(calib_live_rows)),
        "gate_calib_true_live_predicted_live": int(predicted_live_mask.sum()),
        "gate_calib_true_live_auth_eligible": int(auth_eligible_mask.sum()),
        "gate_calib_face_eligible": int(len(eligible_rows)),
        "eligible_high_risk_samples": int(high_risk_mask.sum()),
        "eligible_high_risk_base_rate": float(high_risk_mask.mean()),
        "operating_points": (operating_points),
        "selected_target_high_risk_recall": float(args.selected_target),
        "selected_tau2_face": float(tau2_face),
        "selected_operating_point": (selected),
        "important_note": (
            "Face-eligible Exit/Continue fractions are "
            "conditional on GT Live + Predicted Live + "
            "G2_auth eligible. They are NOT the overall "
            "Stage2 cascade exit fractions."
        ),
        "next_step": (
            "Freeze tau2_face if the calibration trade-off "
            "is acceptable, then train G3_face on the same "
            "shared Gate-Train/Val split."
        ),
    }
    save_json(output_dir / "selected_tau2_face.json", summary)

    # Final summary
    print()
    print("=" * 110)
    print("G2_FACE CALIBRATION COMPLETE")
    print("=" * 110)
    print("Frozen tau2_auth:", tau2_auth)
    print("Frozen Face high-risk cutoff:", high_risk_cutoff)
    print("Selected target high-risk recall:", args.selected_target)
    print("SELECTED tau2_face:", tau2_face)
    print("Achieved high-risk recall:", selected["high_risk_recall"])
    print("High-risk missed:", selected["high_risk_missed"])
    print("Face-eligible exit fraction:", selected["exit_fraction"])
    print("Face-eligible continue fraction:", selected["continue_fraction"])
    print("Exit mean true Face risk:", selected["exit_mean_true_face_risk"])
    print("Continue mean true Face risk:", selected["continue_mean_true_face_risk"])
    print()
    print("Saved:")
    print(output_dir / "selected_tau2_face.json")
    print(output_dir / "g2_face_gate_calib_scores.npz")


if __name__ == "__main__":
    main()
