from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# Project

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from models.auth_multistage_context import MultiStageContextAuthModel

from models.auth_risk_gate import AuthRiskGate

from models.face_risk_gate import FaceRiskGate

from datasets.celeba_spoof_attributes import FACE_ATTRIBUTE_NAMES


# Reuse already verified CPU-Core execution helpers.
try:
    from scripts.benchmark_true_dynamic_latency_cpu import (
        backbone_to_stage2,
        stage2_to_stage3,
        stage3_to_stage4,
        optimized_always_s4,
        true_dynamic_core_forward,
        validate_staged_forward,
        summarize_times,
        benchmark_method,
    )
except ImportError:
    from benchmark_true_dynamic_latency_cpu import (
        backbone_to_stage2,
        stage2_to_stage3,
        stage3_to_stage4,
        optimized_always_s4,
        true_dynamic_core_forward,
        validate_staged_forward,
        summarize_times,
        benchmark_method,
    )


GROUP_ORDER = ["S2-ready", "S3-mature", "S4-benefit", "Persistently-hard"]


# Attribute Head
#
# Checkpoint learnable schema:
#
# projection.0 = Linear
# projection.1 = LayerNorm
# classifier   = Linear
#
# Projection output is the 128-D embedding used by Face Gate.


class AttributeHeadCompat(nn.Module):
    def __init__(
        self, input_dim: int, projection_dim: int, num_attributes: int, dropout: float
    ):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(projection_dim, num_attributes)

    def forward(self, x: torch.Tensor):
        embedding = self.projection(x)
        logits = self.classifier(embedding)
        return (embedding, logits)


# Checkpoint helpers


def extract_state_dict(checkpoint):
    for key in ["model", "model_state_dict", "state_dict"]:
        if isinstance(checkpoint, dict) and key in checkpoint:
            return checkpoint[key]
    if isinstance(checkpoint, dict) and all(
        isinstance(value, torch.Tensor) for value in checkpoint.values()
    ):
        return checkpoint
    raise RuntimeError("Could not locate state_dict.")


def clean_state_dict(state_dict):
    clean = {}
    for key, value in state_dict.items():
        new_key = key
        for prefix in ["module.", "model."]:
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
        clean[new_key] = value
    return clean


def load_gate_state(model, checkpoint, name):
    state = clean_state_dict(extract_state_dict(checkpoint))
    result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"{name}: strict checkpoint load failed.")
    print(f"[Checkpoint] {name}: strict load OK.")


def checkpoint_tensor(checkpoint, key, expected_dim, device):
    if key not in checkpoint:
        raise RuntimeError(f"Checkpoint missing {key}")
    value = checkpoint[key]
    if isinstance(value, torch.Tensor):
        tensor = value.detach().to(device=device, dtype=torch.float32).reshape(-1)
    else:
        tensor = torch.as_tensor(
            np.asarray(value, dtype=np.float32), device=device, dtype=torch.float32
        ).reshape(-1)
    if tuple(tensor.shape) != (expected_dim,):
        raise RuntimeError(f"{key}: expected {expected_dim}, got {tuple(tensor.shape)}")

    # Safety only. Normally training checkpoint already
    # stores non-zero standardized std.
    tensor = tensor.contiguous()
    return tensor


# Attribute Head loading


def load_attribute_head(
    *, checkpoint, stage, input_dim, projection_dim, num_attributes, dropout, device
):
    head = AttributeHeadCompat(
        input_dim=input_dim,
        projection_dim=projection_dim,
        num_attributes=num_attributes,
        dropout=dropout,
    )
    all_state = checkpoint["attribute_heads"]
    prefix = f"{stage}_head."
    stage_state = {
        key[len(prefix) :]: value
        for key, value in all_state.items()
        if key.startswith(prefix)
    }
    if not stage_state:
        raise RuntimeError(f"No Attribute Head state found for {stage}.")
    result = head.load_state_dict(stage_state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"{stage} Attribute Head strict loading failed.")
    head = head.to(device)
    head.eval()
    print(f"[Attribute] {stage}: loaded.")
    return head


# Binary statistics — Torch runtime version


def binary_entropy(probability: torch.Tensor):
    p = torch.clamp(probability, min=1e-6, max=1.0 - 1e-6)
    return -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p)) / np.log(2.0)


def margin_from_half(probability: torch.Tensor):
    return torch.abs(probability - 0.5)


# Auth features


def build_auth_state(*, logit, threshold):
    probability = torch.sigmoid(logit)
    entropy = binary_entropy(probability)
    signed_distance = probability - threshold
    absolute_distance = torch.abs(signed_distance)
    predicted_spoof = (probability >= threshold).to(dtype=torch.float32)
    state = torch.stack(
        [
            probability,
            logit,
            entropy,
            signed_distance,
            absolute_distance,
            predicted_spoof,
        ],
        dim=1,
    )
    return state


def build_auth_transition(*, state2, state3):
    p2 = state2[:, 0]
    p3 = state3[:, 0]
    logit2 = state2[:, 1]
    logit3 = state3[:, 1]
    entropy2 = state2[:, 2]
    entropy3 = state3[:, 2]
    pred2 = state2[:, 5]
    pred3 = state3[:, 5]
    delta_p = p3 - p2
    delta_logit = logit3 - logit2
    transition = torch.stack(
        [
            delta_p,
            torch.abs(delta_p),
            delta_logit,
            torch.abs(delta_logit),
            entropy3 - entropy2,
            (pred3 != pred2).to(dtype=torch.float32),
        ],
        dim=1,
    )
    return transition


# Face feature statistics


def current_attribute_stats(*, probability, entropy, margin, mask):
    p = probability[:, mask]
    h = entropy[:, mask]
    m = margin[:, mask]
    return torch.stack(
        [p.mean(dim=1), h.mean(dim=1), h.max(dim=1).values, m.mean(dim=1)], dim=1
    )


def transition_stats(*, probability2, probability3, mask):
    p2 = probability2[:, mask]
    p3 = probability3[:, mask]
    absolute_delta = torch.abs(p3 - p2)
    prediction2 = p2 >= 0.5
    prediction3 = p3 >= 0.5
    flip = (prediction2 != prediction3).to(dtype=torch.float32)
    return torch.stack([absolute_delta.mean(dim=1), flip.mean(dim=1)], dim=1)


def weighted_mean(*, values, weights):
    denominator = weights.sum()
    return (values * weights.unsqueeze(0)).sum(dim=1) / denominator


# x2_face = 154D


def build_x2_face(*, embedding2, logits2, prior):
    probability2 = torch.sigmoid(logits2)
    entropy2 = binary_entropy(probability2)
    margin2 = margin_from_half(probability2)
    parts = [embedding2]
    for group in GROUP_ORDER:
        parts.append(
            current_attribute_stats(
                probability=(probability2),
                entropy=(entropy2),
                margin=(margin2),
                mask=(prior["group_masks"][group]),
            )
        )
    parts.append(
        current_attribute_stats(
            probability=(probability2),
            entropy=(entropy2),
            margin=(margin2),
            mask=(prior["stable_mask"]),
        )
    )
    parts.append(
        current_attribute_stats(
            probability=(probability2),
            entropy=(entropy2),
            margin=(margin2),
            mask=(prior["boundary_mask"]),
        )
    )
    deep_weight = prior["deep_weight"]
    weighted = torch.stack(
        [
            weighted_mean(values=(entropy2), weights=(deep_weight)),
            weighted_mean(values=(margin2), weights=(deep_weight)),
        ],
        dim=1,
    )
    parts.append(weighted)
    result = torch.cat(parts, dim=1)
    if result.shape[1] != 154:
        raise RuntimeError(f"x2_face dimension {result.shape}")
    return (result, probability2)


# x3_face = 166D


def build_x3_face(*, embedding3, logits2, logits3, prior):
    probability2 = torch.sigmoid(logits2)
    probability3 = torch.sigmoid(logits3)
    entropy3 = binary_entropy(probability3)
    margin3 = margin_from_half(probability3)
    parts = [embedding3]

    # Current S3: 16D
    for group in GROUP_ORDER:
        parts.append(
            current_attribute_stats(
                probability=(probability3),
                entropy=(entropy3),
                margin=(margin3),
                mask=(prior["group_masks"][group]),
            )
        )

    # Stable + boundary: 8D
    parts.append(
        current_attribute_stats(
            probability=(probability3),
            entropy=(entropy3),
            margin=(margin3),
            mask=(prior["stable_mask"]),
        )
    )
    parts.append(
        current_attribute_stats(
            probability=(probability3),
            entropy=(entropy3),
            margin=(margin3),
            mask=(prior["boundary_mask"]),
        )
    )

    # 4 groups * 2 = 8D
    for group in GROUP_ORDER:
        parts.append(
            transition_stats(
                probability2=(probability2),
                probability3=(probability3),
                mask=(prior["group_masks"][group]),
            )
        )

    # Stable + boundary transition = 4D
    parts.append(
        transition_stats(
            probability2=(probability2),
            probability3=(probability3),
            mask=(prior["stable_mask"]),
        )
    )
    parts.append(
        transition_stats(
            probability2=(probability2),
            probability3=(probability3),
            mask=(prior["boundary_mask"]),
        )
    )
    absolute_delta = torch.abs(probability3 - probability2)
    s4_weight = prior["s4_value_weight"]
    weighted = torch.stack(
        [
            weighted_mean(values=(entropy3), weights=(s4_weight)),
            weighted_mean(values=(absolute_delta), weights=(s4_weight)),
        ],
        dim=1,
    )
    parts.append(weighted)
    result = torch.cat(parts, dim=1)
    if result.shape[1] != 166:
        raise RuntimeError(f"x3_face dimension {result.shape}")
    return result


# Prior loading


def load_face_prior(path, device):
    prior = pd.read_csv(path)
    required = {
        "attribute",
        "default_group",
        "consensus_ratio",
        "s2_headroom",
        "s4_gain_over_s3",
        "prior_strength",
    }
    missing = required - set(prior.columns)
    if missing:
        raise RuntimeError(f"Prior missing: {sorted(missing)}")
    prior = prior.set_index("attribute")
    missing_attributes = [
        name for name in FACE_ATTRIBUTE_NAMES if name not in prior.index
    ]
    if missing_attributes:
        raise RuntimeError(f"Prior missing attributes: {missing_attributes}")
    prior = prior.loc[list(FACE_ATTRIBUTE_NAMES)].reset_index()
    default_group = prior["default_group"].astype(str).to_numpy()
    group_masks = {}
    for group in GROUP_ORDER:
        mask = default_group == group
        if mask.sum() == 0:
            raise RuntimeError(f"Empty group: {group}")
        group_masks[group] = torch.as_tensor(mask, dtype=torch.bool, device=device)
    strength = prior["prior_strength"].astype(str).str.lower().to_numpy()
    stable = strength == "strong"
    boundary = ~stable
    consensus = prior["consensus_ratio"].to_numpy(dtype=np.float32)
    s2_headroom = prior["s2_headroom"].to_numpy(dtype=np.float32)
    s4_gain = prior["s4_gain_over_s3"].to_numpy(dtype=np.float32)
    deep_weight = (s2_headroom * consensus).astype(np.float32)
    s4_value_weight = (np.maximum(s4_gain, 0.0) * consensus).astype(np.float32)
    return {
        "group_masks": (group_masks),
        "stable_mask": (torch.as_tensor(stable, dtype=torch.bool, device=device)),
        "boundary_mask": (torch.as_tensor(boundary, dtype=torch.bool, device=device)),
        "deep_weight": (
            torch.as_tensor(deep_weight, dtype=torch.float32, device=device)
        ),
        "s4_value_weight": (
            torch.as_tensor(s4_value_weight, dtype=torch.float32, device=device)
        ),
    }


# Runtime standardization


def standardize(x, mean, std):
    safe_std = torch.where(torch.abs(std) > 1e-12, std, torch.ones_like(std))
    return (x - mean) / safe_std


# Official Test metadata resolver
#
# We want REAL formal-controller eligibility:
#
# G2 Face eligible:
#     r2_auth < tau2_auth
#     AND Stage2 predicts Live
#
# G3 Face eligible:
#     reaches Stage3
#     AND r3_auth < tau3_auth
#     AND Stage3 predicts Live
#
# The actual Gate forward is still re-executed during timing.
# These stored scores ONLY decide workload replay.


def resolve_array(arrays, candidates, *, override=None, description):
    lower_map = {key.lower(): key for key in arrays.keys()}
    if override is not None:
        key = lower_map.get(override.lower())
        if key is None:
            raise RuntimeError(
                f"{description}: requested key "
                f"{override!r} not found.\n"
                f"Available keys:\n"
                f"{sorted(arrays.keys())}"
            )
        return (np.asarray(arrays[key]), key)
    for candidate in candidates:
        key = lower_map.get(candidate.lower())
        if key is not None:
            return (np.asarray(arrays[key]), key)
    return (None, None)


def load_official_replay_metadata(
    *,
    scores_path,
    predictions_path,
    threshold2,
    threshold3,
    tau2_auth,
    tau3_auth,
    r2_auth_key=None,
    r3_auth_key=None,
    stage2_pred_key=None,
    stage3_pred_key=None,
):
    arrays = {}

    # NPZ
    z = np.load(scores_path, allow_pickle=False)
    for key in z.files:
        arrays[key] = np.asarray(z[key])

    # CSV
    if predictions_path is not None and Path(predictions_path).exists():
        frame = pd.read_csv(predictions_path)
        for column in frame.columns:
            if column not in arrays:
                arrays[column] = frame[column].to_numpy()

    # exit_stage
    exit_stage, exit_key = resolve_array(
        arrays,
        ["exit_stage", "dynamic_exit_stage", "routed_stage"],
        description=("exit_stage"),
    )
    if exit_stage is None:
        raise RuntimeError(
            f"Could not resolve exit_stage.\nAvailable keys:\n{sorted(arrays.keys())}"
        )
    exit_stage = exit_stage.reshape(-1).astype(np.int64)

    # Auth risks
    r2_auth, r2_key = resolve_array(
        arrays,
        [
            "r2_auth",
            "g2_auth_score",
            "g2_auth_risk",
            "g2_auth_risk_score",
            "stage2_auth_risk",
            "stage2_auth_risk_score",
            "auth_risk_stage2",
            "stage2_risk_score",
        ],
        override=(r2_auth_key),
        description=("G2 Auth risk"),
    )
    r3_auth, r3_key = resolve_array(
        arrays,
        [
            "r3_auth",
            "g3_auth_score",
            "g3_auth_risk",
            "g3_auth_risk_score",
            "stage3_auth_risk",
            "stage3_auth_risk_score",
            "auth_risk_stage3",
            "stage3_risk_score",
        ],
        override=(r3_auth_key),
        description=("G3 Auth risk"),
    )
    if r2_auth is None or r3_auth is None:
        raise RuntimeError(
            "\nCould not automatically resolve "
            "stored Official-Test r2_auth/r3_auth.\n"
            "These are required to reproduce the "
            "exact Face-Gate workload.\n\n"
            "Available keys are:\n"
            f"{sorted(arrays.keys())}\n\n"
            "If the names differ, rerun with:\n"
            "  --r2-auth-key YOUR_KEY "
            "--r3-auth-key YOUR_KEY"
        )
    r2_auth = np.asarray(r2_auth, dtype=np.float32).reshape(-1)
    r3_auth = np.asarray(r3_auth, dtype=np.float32).reshape(-1)

    # Stage2 prediction
    pred2, pred2_key = resolve_array(
        arrays,
        ["stage2_pred", "stage2_prediction", "stage2_auth_pred", "pred2", "s2_pred"],
        override=(stage2_pred_key),
        description=("Stage2 prediction"),
    )
    if pred2 is None:
        score2, score2_key = resolve_array(
            arrays,
            [
                "stage2_score",
                "s2_score",
                "score2",
                "stage2_spoof_probability",
                "stage2_probability",
            ],
            description=("Stage2 score"),
        )
        if score2 is None:
            raise RuntimeError("Cannot resolve Stage2 prediction or score.")
        pred2 = (np.asarray(score2, dtype=np.float32).reshape(-1) >= threshold2).astype(
            np.uint8
        )
        pred2_key = f"derived_from:{score2_key}"
    else:
        pred2 = np.asarray(pred2).reshape(-1).astype(np.uint8)

    # Stage3 prediction
    pred3, pred3_key = resolve_array(
        arrays,
        ["stage3_pred", "stage3_prediction", "stage3_auth_pred", "pred3", "s3_pred"],
        override=(stage3_pred_key),
        description=("Stage3 prediction"),
    )
    if pred3 is None:
        score3, score3_key = resolve_array(
            arrays,
            [
                "stage3_score",
                "s3_score",
                "score3",
                "stage3_spoof_probability",
                "stage3_probability",
            ],
            description=("Stage3 score"),
        )
        if score3 is None:
            raise RuntimeError("Cannot resolve Stage3 prediction or score.")
        pred3 = (np.asarray(score3, dtype=np.float32).reshape(-1) >= threshold3).astype(
            np.uint8
        )
        pred3_key = f"derived_from:{score3_key}"
    else:
        pred3 = np.asarray(pred3).reshape(-1).astype(np.uint8)

    # Length validation
    n = len(exit_stage)
    if n != 67170:
        raise RuntimeError(f"Expected 67170 Official-Test rows, got {n}.")
    for name, array in [
        ("r2_auth", r2_auth),
        ("r3_auth", r3_auth),
        ("stage2_pred", pred2),
        ("stage3_pred", pred3),
    ]:
        if len(array) != n:
            raise RuntimeError(f"{name} length mismatch: {len(array)} vs {n}")

    # Face Gate workload
    g2_face_eligible = (r2_auth < tau2_auth) & (pred2 == 0)
    reaches_stage3 = exit_stage >= 3
    g3_face_eligible = reaches_stage3 & (r3_auth < tau3_auth) & (pred3 == 0)

    # Face Gate cannot execute at S3
    # on an S2-exited sample.
    if np.any(g3_face_eligible & (exit_stage < 3)):
        raise RuntimeError("Invalid G3 Face workload.")
    print()
    print("=" * 110)
    print("OFFICIAL CONTROLLER WORKLOAD REPLAY")
    print("=" * 110)
    print("exit_stage key:", exit_key)
    print("r2_auth key:", r2_key)
    print("r3_auth key:", r3_key)
    print("Stage2 pred:", pred2_key)
    print("Stage3 pred:", pred3_key)
    print()
    print("Official samples:", n)
    print("S2 exit:", int(np.sum(exit_stage == 2)))
    print("S3 exit:", int(np.sum(exit_stage == 3)))
    print("S4:", int(np.sum(exit_stage == 4)))
    print(
        "G2 Face eligible:",
        int(g2_face_eligible.sum()),
        f"({g2_face_eligible.mean():.6f})",
    )
    print(
        "G3 Face eligible:",
        int(g3_face_eligible.sum()),
        f"({g3_face_eligible.mean():.6f})",
    )
    return {
        "exit_stage": (exit_stage),
        "g2_face_eligible": (g2_face_eligible),
        "g3_face_eligible": (g3_face_eligible),
        "resolved_keys": {
            "exit_stage": (exit_key),
            "r2_auth": (r2_key),
            "r3_auth": (r3_key),
            "stage2_pred": (pred2_key),
            "stage3_pred": (pred3_key),
        },
    }


# Joint workload-plan construction
#
# Preserve joint distribution of:
#
#   exit_stage
#   G2 Face eligibility
#   G3 Face eligibility
#
# instead of preserving only marginal exit-stage counts.


def build_joint_replay_plan(*, metadata, batch_size, num_batches, seed):
    exit_stage = metadata["exit_stage"]
    g2 = metadata["g2_face_eligible"].astype(np.int64)
    g3 = metadata["g3_face_eligible"].astype(np.int64)
    categories = np.stack([exit_stage, g2, g3], axis=1)
    unique_categories, counts = np.unique(categories, axis=0, return_counts=True)
    total_source = int(counts.sum())
    total_target = int(batch_size * num_batches)
    raw = counts.astype(np.float64) / total_source * total_target
    scaled = np.floor(raw).astype(np.int64)
    remainder = int(total_target - scaled.sum())
    fractions = raw - scaled
    order = np.argsort(-fractions)
    for i in range(remainder):
        scaled[order[i % len(order)]] += 1
    rows = []
    for category, count in zip(unique_categories, scaled):
        if count <= 0:
            continue
        repeated = np.repeat(category[None, :], int(count), axis=0)
        rows.append(repeated)
    replay = np.concatenate(rows, axis=0)
    if replay.shape != (total_target, 3):
        raise RuntimeError("Joint replay shape mismatch.")
    rng = np.random.default_rng(seed)
    rng.shuffle(replay, axis=0)
    replay = replay.reshape(num_batches, batch_size, 3)
    return replay


# Plan -> Torch indices


def index_tensor(array, device):
    return torch.as_tensor(
        np.asarray(array, dtype=np.int64), dtype=torch.long, device=device
    )


def prepare_full_plans(*, replay, device):
    plans = []
    for batch_rows in replay:
        route = batch_rows[:, 0].astype(np.int64)
        g2_face = batch_rows[:, 1].astype(bool)
        g3_face = batch_rows[:, 2].astype(bool)

        # Stage3 / Stage4
        idx3_cpu = np.flatnonzero(route >= 3).astype(np.int64)
        route3 = route[idx3_cpu]
        idx4_in_stage3_cpu = np.flatnonzero(route3 == 4).astype(np.int64)
        idx4_global_cpu = np.flatnonzero(route == 4).astype(np.int64)

        # G2 Face
        idx_g2_face_cpu = np.flatnonzero(g2_face).astype(np.int64)

        # G3 Face
        #
        # Need matching S2 and S3 Attribute outputs.
        #
        # Reuse:
        #   sample already ran S2 Attribute for G2 Face.
        #
        # Need:
        #   sample skipped G2 Face, so lazily run S2
        #   Attribute now using cached f2.
        g3_reuse_global = np.flatnonzero(g3_face & g2_face).astype(np.int64)
        g3_need_global = np.flatnonzero(g3_face & (~g2_face)).astype(np.int64)

        # Global -> Stage3 position.
        stage3_position = {
            int(global_index): position
            for position, global_index in enumerate(idx3_cpu)
        }

        # Global -> G2-face output position.
        g2_position = {
            int(global_index): position
            for position, global_index in enumerate(idx_g2_face_cpu)
        }
        reuse_in_stage3 = np.asarray(
            [stage3_position[int(index)] for index in g3_reuse_global], dtype=np.int64
        )
        need_in_stage3 = np.asarray(
            [stage3_position[int(index)] for index in g3_need_global], dtype=np.int64
        )
        reuse_in_g2 = np.asarray(
            [g2_position[int(index)] for index in g3_reuse_global], dtype=np.int64
        )
        g3_order_in_stage3 = np.concatenate([reuse_in_stage3, need_in_stage3], axis=0)
        plans.append(
            {
                # Core-compatible fields
                "idx3": (index_tensor(idx3_cpu, device)),
                "idx4_in_stage3": (index_tensor(idx4_in_stage3_cpu, device)),
                "idx4_global": (index_tensor(idx4_global_cpu, device)),
                "n3": int(len(idx3_cpu)),
                "n4": int(len(idx4_global_cpu)),
                # Full-controller fields
                "idx_g2_face": (index_tensor(idx_g2_face_cpu, device)),
                "n_g2_face": int(len(idx_g2_face_cpu)),
                "idx_g3_reuse_in_g2": (index_tensor(reuse_in_g2, device)),
                "idx_g3_need_global": (index_tensor(g3_need_global, device)),
                "idx_g3_order_in_stage3": (index_tensor(g3_order_in_stage3, device)),
                "n_g3_reuse": int(len(g3_reuse_global)),
                "n_g3_need": int(len(g3_need_global)),
                "n_g3_face": int(len(g3_reuse_global) + len(g3_need_global)),
            }
        )
    return plans


# Full Dynamic Controller
#
# IMPORTANT:
#
# Official Test route / face-gate eligibility determines
# workload only.
#
# ALL neural modules and feature construction below execute
# for real and are included in CPU timing.


@torch.inference_mode()
def true_dynamic_full_forward(
    *,
    model,
    backbone_inner,
    face,
    context_low,
    context_high,
    plan,
    threshold2,
    threshold3,
    tau2_auth,
    tau2_face,
    tau3_auth,
    tau3_face,
    g2_auth,
    g3_auth,
    g2_face,
    g3_face,
    g2_auth_mean,
    g2_auth_std,
    g3_auth_mean,
    g3_auth_std,
    g2_face_mean,
    g2_face_std,
    g3_face_mean,
    g3_face_std,
    attribute2,
    attribute3,
    prior,
):

    # Stage2
    x2 = backbone_to_stage2(backbone_inner, face)
    f2 = model._global_pool(x2)
    c_low = model.context_encoder(context_low)
    fused2 = torch.cat([f2, c_low], dim=1)
    logit2 = model.stage2_auth_head(fused2).squeeze(dim=-1)
    result = logit2.sum()

    # G2 Auth 6D
    state2 = build_auth_state(logit=(logit2), threshold=(threshold2))
    g2_auth_input = standardize(state2, g2_auth_mean, g2_auth_std)
    g2_auth_logit = g2_auth(g2_auth_input)
    g2_auth_score = torch.sigmoid(g2_auth_logit)

    # Controller comparisons are part of runtime.
    g2_auth_low = g2_auth_score < tau2_auth
    stage2_pred_spoof = state2[:, 5] > 0.5
    result = (
        result
        + g2_auth_score.sum()
        + g2_auth_low.float().sum() * 1e-6
        + stage2_pred_spoof.float().sum() * 1e-6
    )

    # G2 Face eligible only
    attr2_logits_g2 = None
    if plan["n_g2_face"] > 0:
        idx_g2 = plan["idx_g2_face"]
        f2_g2 = torch.index_select(f2, 0, idx_g2)
        (attr2_embedding_g2, attr2_logits_g2) = attribute2(f2_g2)
        x2_face, _ = build_x2_face(
            embedding2=(attr2_embedding_g2), logits2=(attr2_logits_g2), prior=(prior)
        )
        x2_face_std = standardize(x2_face, g2_face_mean, g2_face_std)
        g2_face_logit = g2_face(x2_face_std)
        g2_face_score = torch.sigmoid(g2_face_logit)
        g2_face_exit = g2_face_score < tau2_face
        result = result + g2_face_score.sum() + g2_face_exit.float().sum() * 1e-6

    # Stage3 survivors
    if plan["n3"] > 0:
        idx3 = plan["idx3"]
        x2_survivor = torch.index_select(x2, 0, idx3)
        c_low_survivor = torch.index_select(c_low, 0, idx3)
        state2_survivor = torch.index_select(state2, 0, idx3)
        x3 = stage2_to_stage3(backbone_inner, x2_survivor)
        f3 = model._global_pool(x3)
        fused3 = torch.cat([f3, c_low_survivor], dim=1)
        logit3 = model.stage3_auth_head(fused3).squeeze(dim=-1)
        state3 = build_auth_state(logit=(logit3), threshold=(threshold3))

        # Formal selected G3_auth:
        #
        # current state 6D
        # +
        # S2->S3 transition 6D
        # =
        # 12D
        transition = build_auth_transition(state2=(state2_survivor), state3=(state3))
        g3_auth_raw = torch.cat([state3, transition], dim=1)
        if g3_auth_raw.shape[1] != 12:
            raise RuntimeError("G3 Auth feature must be 12D.")
        g3_auth_input = standardize(g3_auth_raw, g3_auth_mean, g3_auth_std)
        g3_auth_logit = g3_auth(g3_auth_input)
        g3_auth_score = torch.sigmoid(g3_auth_logit)
        g3_auth_low = g3_auth_score < tau3_auth
        stage3_pred_spoof = state3[:, 5] > 0.5
        result = (
            result
            + logit3.sum()
            + g3_auth_score.sum()
            + g3_auth_low.float().sum() * 1e-6
            + stage3_pred_spoof.float().sum() * 1e-6
        )

        # G3 Face eligible only
        #
        # Requires:
        #   Stage3 Attribute embedding/logits
        #   matching Stage2 Attribute logits
        #
        # Stage2 Attribute is lazily computed if this sample
        # did not execute G2 Face.
        if plan["n_g3_face"] > 0:
            attr2_parts = []

            # Reuse S2 Attribute result already computed
            # during G2 Face.
            if plan["n_g3_reuse"] > 0:
                if attr2_logits_g2 is None:
                    raise RuntimeError("Expected cached G2 Attribute logits.")
                reused_logits2 = torch.index_select(
                    attr2_logits_g2, 0, plan["idx_g3_reuse_in_g2"]
                )
                attr2_parts.append(reused_logits2)

            # Lazy S2 Attribute for samples that skipped
            # G2 Face but later need G3 Face.
            if plan["n_g3_need"] > 0:
                f2_need = torch.index_select(f2, 0, plan["idx_g3_need_global"])
                (_, new_logits2) = attribute2(f2_need)
                attr2_parts.append(new_logits2)
            if len(attr2_parts) == 1:
                attr2_logits_g3 = attr2_parts[0]
            else:
                attr2_logits_g3 = torch.cat(attr2_parts, dim=0)

            # Matching Stage3 samples in exactly the
            # same [reuse, lazy] ordering.
            f3_g3 = torch.index_select(f3, 0, plan["idx_g3_order_in_stage3"])
            (attr3_embedding, attr3_logits) = attribute3(f3_g3)
            if attr2_logits_g3.shape[0] != attr3_logits.shape[0]:
                raise RuntimeError("G3 Attribute alignment failed.")
            x3_face = build_x3_face(
                embedding3=(attr3_embedding),
                logits2=(attr2_logits_g3),
                logits3=(attr3_logits),
                prior=(prior),
            )
            x3_face_std = standardize(x3_face, g3_face_mean, g3_face_std)
            g3_face_logit = g3_face(x3_face_std)
            g3_face_score = torch.sigmoid(g3_face_logit)
            g3_face_exit = g3_face_score < tau3_face
            result = result + g3_face_score.sum() + g3_face_exit.float().sum() * 1e-6

        # Stage4 survivors
        if plan["n4"] > 0:
            x3_survivor = torch.index_select(x3, 0, plan["idx4_in_stage3"])
            context_high_survivor = torch.index_select(
                context_high, 0, plan["idx4_global"]
            )
            x4 = stage3_to_stage4(backbone_inner, x3_survivor)
            f4 = model._global_pool(x4)
            c_high = model.context_encoder(context_high_survivor)
            fused4 = torch.cat([f4, c_high], dim=1)
            logit4 = model.stage4_auth_head(fused4).squeeze(dim=-1)
            result = result + logit4.sum()
    return result


# Main


def main():
    parser = argparse.ArgumentParser()

    # Core
    parser.add_argument(
        "--fas-checkpoint",
        default=(
            "outputs/"
            "multistage_context_112_112_224_"
            "efficientformerv2_s0_seed42_robust_v1_final/"
            "checkpoints/best_auc.pt"
        ),
    )
    parser.add_argument(
        "--attribute-checkpoint",
        default=(
            "outputs/"
            "face_attribute_heads_B_seed42_formal/"
            "checkpoints/"
            "best_mean_macro_auc.pt"
        ),
    )
    parser.add_argument(
        "--prior-csv",
        default=(
            "outputs/"
            "face_attribute_heads_B_seed42_formal/"
            "analysis/gate_prior/"
            "gate_attribute_prior.csv"
        ),
    )

    # Gates
    parser.add_argument(
        "--g2-auth-checkpoint",
        default=(
            "outputs/oof_gate_B_seed42/auth_gates/g2_3formal/checkpoints/best_val_ap.pt"
        ),
    )
    parser.add_argument(
        "--g3-auth-checkpoint",
        default=(
            "outputs/"
            "oof_gate_B_seed42/"
            "auth_gates/"
            "g3_candidate_selection_3formal/"
            "current_transition_12d/"
            "checkpoints/best_val_ap.pt"
        ),
    )
    parser.add_argument(
        "--g2-face-checkpoint",
        default=(
            "outputs/"
            "oof_gate_B_seed42/"
            "face_gates/g2_3formal/"
            "checkpoints/"
            "best_val_spearman.pt"
        ),
    )
    parser.add_argument(
        "--g3-face-checkpoint",
        default=(
            "outputs/"
            "oof_gate_B_seed42/"
            "face_gates/g3_3formal/"
            "checkpoints/"
            "best_val_spearman.pt"
        ),
    )

    # Official replay
    parser.add_argument(
        "--dynamic-scores",
        default=(
            "outputs/"
            "oof_gate_B_seed42/"
            "official_test_dynamic_3formal/"
            "official_test_dynamic_scores.npz"
        ),
    )
    parser.add_argument(
        "--dynamic-predictions",
        default=(
            "outputs/"
            "oof_gate_B_seed42/"
            "official_test_dynamic_3formal/"
            "official_test_dynamic_predictions.csv"
        ),
    )

    # Optional manual key overrides if output naming differs.
    parser.add_argument("--r2-auth-key", default=None)
    parser.add_argument("--r3-auth-key", default=None)
    parser.add_argument("--stage2-pred-key", default=None)
    parser.add_argument("--stage3-pred-key", default=None)

    # Frozen calibration
    parser.add_argument("--tau2-auth", type=float, default=(0.7475950717926025))
    parser.add_argument("--tau2-face", type=float, default=(0.23461639881134033))
    parser.add_argument("--tau3-auth", type=float, default=(0.17508023977279663))
    parser.add_argument("--tau3-face", type=float, default=(0.2118135690689087))

    # Benchmark
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--num-batches", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        default=(
            "outputs/"
            "oof_gate_B_seed42/"
            "official_test_dynamic_3formal/"
            "latency_benchmark_cpu_full"
        ),
    )
    args = parser.parse_args()

    # CPU
    device = torch.device("cpu")
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print("=" * 110)
    print("TRUE DYNAMIC FULL-CONTROLLER CPU LATENCY BENCHMARK")
    print("=" * 110)
    print("Device:", device)
    print("Platform:", platform.platform())
    print("Machine:", platform.machine())
    print("PyTorch:", torch.__version__)
    print("Logical CPUs:", os.cpu_count())
    print("Intra-op threads:", torch.get_num_threads())
    print("Inter-op threads:", torch.get_num_interop_threads())
    print("MKLDNN:", torch.backends.mkldnn.enabled)
    print("Precision: FP32")
    print("I/O / preprocessing: EXCLUDED")
    print("Route: Official-Test formal route replay")
    print("Gate/Attribute computation: INCLUDED")

    # FAS
    print()
    print("[Model] Loading FAS...")
    fas_ckpt = torch.load(args.fas_checkpoint, map_location="cpu", weights_only=True)
    model = MultiStageContextAuthModel(
        backbone_name=(fas_ckpt["backbone"]),
        pretrained=False,
        context_dim=int(fas_ckpt["context_dim"]),
        hidden_dim=int(fas_ckpt["hidden_dim"]),
        dropout=float(fas_ckpt["dropout"]),
    )
    model.load_state_dict(fas_ckpt["model"], strict=True)
    model = model.to(device)
    model.eval()
    backbone_inner = model.backbone.model
    threshold2 = float(fas_ckpt["dev_results"]["stage2"]["threshold"])
    threshold3 = float(fas_ckpt["dev_results"]["stage3"]["threshold"])
    print("Stage2 DEV threshold:", threshold2)
    print("Stage3 DEV threshold:", threshold3)

    # Numerical staged validation
    validate_staged_forward(model=model, backbone_inner=(backbone_inner), device=device)

    # Attribute Heads
    print()
    print("[Attribute] Loading checkpoint...")
    attr_ckpt = torch.load(
        args.attribute_checkpoint, map_location="cpu", weights_only=True
    )
    projection_dim = int(attr_ckpt["projection_dim"])
    num_attributes = int(attr_ckpt["num_attributes"])
    attr_dropout = float(attr_ckpt["attribute_dropout"])
    if num_attributes != 40:
        raise RuntimeError("Expected 40 attributes.")
    if list(attr_ckpt["attribute_names"]) != list(FACE_ATTRIBUTE_NAMES):
        raise RuntimeError("Attribute name/order mismatch.")
    attribute2 = load_attribute_head(
        checkpoint=(attr_ckpt),
        stage=("stage2"),
        input_dim=int(attr_ckpt["stage2_dim"]),
        projection_dim=(projection_dim),
        num_attributes=(num_attributes),
        dropout=(attr_dropout),
        device=device,
    )
    attribute3 = load_attribute_head(
        checkpoint=(attr_ckpt),
        stage=("stage3"),
        input_dim=int(attr_ckpt["stage3_dim"]),
        projection_dim=(projection_dim),
        num_attributes=(num_attributes),
        dropout=(attr_dropout),
        device=device,
    )

    # Prior
    prior = load_face_prior(args.prior_csv, device)

    # Auth Gates
    print()
    print("[Gate] Loading G2_auth...")
    g2_auth_ckpt = torch.load(
        args.g2_auth_checkpoint, map_location="cpu", weights_only=True
    )
    g2_arch = g2_auth_ckpt["architecture"]
    g2_auth = AuthRiskGate(
        input_dim=int(g2_arch["input_dim"]),
        hidden_dim1=int(g2_arch["hidden_dim1"]),
        hidden_dim2=int(g2_arch["hidden_dim2"]),
        dropout=float(g2_arch["dropout"]),
    ).to(device)
    load_gate_state(g2_auth, g2_auth_ckpt, "G2_auth")
    g2_auth.eval()
    if int(g2_arch["input_dim"]) != 6:
        raise RuntimeError("G2_auth must be 6D.")
    g2_auth_mean = checkpoint_tensor(g2_auth_ckpt, "feature_mean", 6, device)
    g2_auth_std = checkpoint_tensor(g2_auth_ckpt, "feature_std", 6, device)
    print()
    print("[Gate] Loading G3_auth...")
    g3_auth_ckpt = torch.load(
        args.g3_auth_checkpoint, map_location="cpu", weights_only=True
    )
    g3_arch = g3_auth_ckpt["architecture"]
    if int(g3_arch["input_dim"]) != 12:
        raise RuntimeError("Formal G3_auth checkpoint must be current_transition_12d.")
    g3_auth = AuthRiskGate(
        input_dim=12,
        hidden_dim1=int(g3_arch["hidden_dim1"]),
        hidden_dim2=int(g3_arch["hidden_dim2"]),
        dropout=float(g3_arch["dropout"]),
    ).to(device)
    load_gate_state(g3_auth, g3_auth_ckpt, "G3_auth")
    g3_auth.eval()
    g3_auth_mean = checkpoint_tensor(g3_auth_ckpt, "feature_mean", 12, device)
    g3_auth_std = checkpoint_tensor(g3_auth_ckpt, "feature_std", 12, device)

    # Face Gates
    def load_face_gate(path, expected_dim, name):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        arch = checkpoint.get("architecture", {})
        input_dim = int(arch.get("input_dim", expected_dim))
        if input_dim != expected_dim:
            raise RuntimeError(f"{name}: expected {expected_dim}D, got {input_dim}.")
        gate = FaceRiskGate(
            input_dim=(input_dim),
            hidden_dim1=int(arch.get("hidden_dim1", 64)),
            hidden_dim2=int(arch.get("hidden_dim2", 32)),
            dropout=float(arch.get("dropout", 0.1)),
        ).to(device)
        load_gate_state(gate, checkpoint, name)
        gate.eval()
        mean = checkpoint_tensor(checkpoint, "feature_mean", expected_dim, device)
        std = checkpoint_tensor(checkpoint, "feature_std", expected_dim, device)
        return (gate, mean, std)

    (g2_face, g2_face_mean, g2_face_std) = load_face_gate(
        args.g2_face_checkpoint, 154, "G2_face"
    )
    (g3_face, g3_face_mean, g3_face_std) = load_face_gate(
        args.g3_face_checkpoint, 166, "G3_face"
    )

    # Official workload metadata
    metadata = load_official_replay_metadata(
        scores_path=(args.dynamic_scores),
        predictions_path=(args.dynamic_predictions),
        threshold2=(threshold2),
        threshold3=(threshold3),
        tau2_auth=(args.tau2_auth),
        tau3_auth=(args.tau3_auth),
        r2_auth_key=(args.r2_auth_key),
        r3_auth_key=(args.r3_auth_key),
        stage2_pred_key=(args.stage2_pred_key),
        stage3_pred_key=(args.stage3_pred_key),
    )

    # Benchmark
    all_results = []
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for batch_size in args.batch_sizes:
        print()
        print("=" * 110)
        print(f"BATCH SIZE = {batch_size}")
        print("=" * 110)
        replay = build_joint_replay_plan(
            metadata=(metadata),
            batch_size=(batch_size),
            num_batches=(args.num_batches),
            seed=(args.seed + batch_size),
        )
        plans = prepare_full_plans(replay=(replay), device=device)
        route_flat = replay[:, :, 0].reshape(-1)
        g2_flat = replay[:, :, 1].reshape(-1)
        g3_flat = replay[:, :, 2].reshape(-1)
        print("Replay workload:")
        print("  S2 exit:", int(np.sum(route_flat == 2)))
        print("  S3 exit:", int(np.sum(route_flat == 3)))
        print("  S4:", int(np.sum(route_flat == 4)))
        print("  G2 Face:", int(g2_flat.sum()))
        print("  G3 Face:", int(g3_flat.sum()))

        # Fixed CPU-resident tensors
        torch.manual_seed(args.seed + batch_size)
        face = torch.randn(batch_size, 3, 224, 224, device=device, dtype=torch.float32)
        context_low = torch.randn(
            batch_size, 3, 112, 112, device=device, dtype=torch.float32
        )
        context_high = torch.randn(
            batch_size, 3, 224, 224, device=device, dtype=torch.float32
        )

        # Optimized Always-S4
        static_times = benchmark_method(
            name=("Optimized-Always-S4"),
            plans=(plans),
            warmup=(args.warmup),
            function_builder=(
                lambda plan, face=face, context_high=context_high: (
                    lambda: optimized_always_s4(
                        model=(model),
                        backbone_inner=(backbone_inner),
                        face=(face),
                        context_high=(context_high),
                    )
                )
            ),
        )
        static_summary = summarize_times(
            times_ms=(static_times), batch_size=(batch_size)
        )
        static_summary["method"] = "Optimized-Always-S4"
        static_summary["batch_size"] = batch_size
        all_results.append(static_summary)

        # Dynamic Core
        core_times = benchmark_method(
            name=("True-Dynamic-Core"),
            plans=(plans),
            warmup=(args.warmup),
            function_builder=(
                lambda plan, face=face, context_low=context_low, context_high=context_high: (
                    lambda: true_dynamic_core_forward(
                        model=(model),
                        backbone_inner=(backbone_inner),
                        face=(face),
                        context_low=(context_low),
                        context_high=(context_high),
                        plan=(plan),
                    )
                )
            ),
        )
        core_summary = summarize_times(times_ms=(core_times), batch_size=(batch_size))
        core_summary["method"] = "True-Dynamic-Core"
        core_summary["batch_size"] = batch_size
        all_results.append(core_summary)

        # Dynamic FULL
        full_times = benchmark_method(
            name=("True-Dynamic-Full-Controller"),
            plans=(plans),
            warmup=(args.warmup),
            function_builder=(
                lambda plan, face=face, context_low=context_low, context_high=context_high: (
                    lambda: true_dynamic_full_forward(
                        model=(model),
                        backbone_inner=(backbone_inner),
                        face=(face),
                        context_low=(context_low),
                        context_high=(context_high),
                        plan=(plan),
                        threshold2=(threshold2),
                        threshold3=(threshold3),
                        tau2_auth=(args.tau2_auth),
                        tau2_face=(args.tau2_face),
                        tau3_auth=(args.tau3_auth),
                        tau3_face=(args.tau3_face),
                        g2_auth=(g2_auth),
                        g3_auth=(g3_auth),
                        g2_face=(g2_face),
                        g3_face=(g3_face),
                        g2_auth_mean=(g2_auth_mean),
                        g2_auth_std=(g2_auth_std),
                        g3_auth_mean=(g3_auth_mean),
                        g3_auth_std=(g3_auth_std),
                        g2_face_mean=(g2_face_mean),
                        g2_face_std=(g2_face_std),
                        g3_face_mean=(g3_face_mean),
                        g3_face_std=(g3_face_std),
                        attribute2=(attribute2),
                        attribute3=(attribute3),
                        prior=(prior),
                    )
                )
            ),
        )
        full_summary = summarize_times(times_ms=(full_times), batch_size=(batch_size))
        full_summary["method"] = "True-Dynamic-Full-Controller"
        full_summary["batch_size"] = batch_size

        # Comparisons
        static_total = float(np.sum(static_times))
        core_total = float(np.sum(core_times))
        full_total = float(np.sum(full_times))
        core_reduction = 1.0 - core_total / static_total
        full_reduction = 1.0 - full_total / static_total
        core_speedup = static_total / core_total
        full_speedup = static_total / full_total
        controller_overhead_ms = (
            full_summary["mean_batch_latency_ms"]
            - core_summary["mean_batch_latency_ms"]
        )
        controller_overhead_pct_core = (
            controller_overhead_ms / core_summary["mean_batch_latency_ms"]
        )
        full_summary["latency_reduction_vs_optimized_s4"] = float(full_reduction)
        full_summary["speedup_vs_optimized_s4"] = float(full_speedup)
        full_summary["controller_overhead_ms_vs_core"] = float(controller_overhead_ms)
        full_summary["controller_overhead_fraction_vs_core"] = float(
            controller_overhead_pct_core
        )
        all_results.append(full_summary)

        # Print
        print()
        print("=" * 110)
        print(f"RESULTS — BATCH {batch_size}")
        print("=" * 110)
        for summary in [static_summary, core_summary, full_summary]:
            print()
            print(summary["method"])
            print(f"  Mean latency       : {summary['mean_batch_latency_ms']:.4f} ms")
            print(f"  Median             : {summary['median_batch_latency_ms']:.4f} ms")
            print(f"  P95                : {summary['p95_batch_latency_ms']:.4f} ms")
            print(f"  P99                : {summary['p99_batch_latency_ms']:.4f} ms")
            print(
                f"  Mean / image       : {summary['mean_latency_ms_per_image']:.6f} ms"
            )
            print(
                "  Throughput         : "
                f"{summary['throughput_images_per_second']:.2f} img/s"
            )
        print()
        print("Dynamic Core vs Optimized-S4:")
        print(f"  Reduction          : {100.0 * core_reduction:.4f}%")
        print(f"  Speedup            : {core_speedup:.4f}x")
        print()
        print("Dynamic FULL vs Optimized-S4:")
        print(f"  Reduction          : {100.0 * full_reduction:.4f}%")
        print(f"  Speedup            : {full_speedup:.4f}x")
        print()
        print("Controller overhead:")
        print(f"  Full - Core        : {controller_overhead_ms:.4f} ms/batch")
        print(f"  vs Core            : {100.0 * controller_overhead_pct_core:.4f}%")
        del face
        del context_low
        del context_high
        del plans
        del replay

    # Save
    json_path = output_dir / "true_dynamic_cpu_full_latency_summary.json"
    csv_path = output_dir / "true_dynamic_cpu_full_latency_summary.csv"
    output = {
        "protocol": {
            "device": ("cpu"),
            "cpu_proxy": (True),
            "mps": (False),
            "precision": ("FP32"),
            "threads": (args.threads),
            "timing": ("time.perf_counter"),
            "io_included": (False),
            "preprocessing_included": (False),
            "formal_route_replay": (True),
            "formal_face_gate_eligibility_replay": (True),
            "gate_forward_included": (True),
            "attribute_head_included": (True),
            "face_feature_construction_included": (True),
            "g3_auth": ("current_transition_12d"),
            "resolved_official_keys": (metadata["resolved_keys"]),
            "tau2_auth": (args.tau2_auth),
            "tau2_face": (args.tau2_face),
            "tau3_auth": (args.tau3_auth),
            "tau3_face": (args.tau3_face),
        },
        "results": (all_results),
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    fieldnames = []
    for row in all_results:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=(fieldnames))
        writer.writeheader()
        for row in all_results:
            writer.writerow(row)
    print()
    print("=" * 110)
    print("CPU FULL-CONTROLLER BENCHMARK COMPLETE")
    print("=" * 110)
    print("Saved:", json_path)
    print("Saved:", csv_path)


if __name__ == "__main__":
    main()
