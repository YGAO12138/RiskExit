from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch


# Project

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from models.auth_multistage_context import MultiStageContextAuthModel


# Statistics


def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summarize_times(*, times_ms, batch_size):
    times = np.asarray(times_ms, dtype=np.float64)
    if len(times) == 0:
        raise RuntimeError("No timing samples.")
    total_images = int(len(times) * batch_size)
    total_time_ms = float(times.sum())
    mean_batch_ms = float(times.mean())
    median_batch_ms = float(np.median(times))
    p95_batch_ms = percentile(times, 95)
    p99_batch_ms = percentile(times, 99)
    min_batch_ms = float(times.min())
    max_batch_ms = float(times.max())
    mean_ms_per_image = total_time_ms / total_images
    throughput = total_images / (total_time_ms / 1000.0)
    median = float(np.median(times))
    outlier_2x = int(np.sum(times > 2.0 * median))
    return {
        "num_batches": int(len(times)),
        "num_images": (total_images),
        "mean_batch_latency_ms": (mean_batch_ms),
        "median_batch_latency_ms": (median_batch_ms),
        "p95_batch_latency_ms": (p95_batch_ms),
        "p99_batch_latency_ms": (p99_batch_ms),
        "min_batch_latency_ms": (min_batch_ms),
        "max_batch_latency_ms": (max_batch_ms),
        "mean_latency_ms_per_image": (float(mean_ms_per_image)),
        "throughput_images_per_second": (float(throughput)),
        "batches_above_2x_median": (outlier_2x),
    }


# Official-Test routing replay


def build_route_plan(*, official_exit_stage, batch_size, num_batches, seed):
    official_exit_stage = np.asarray(official_exit_stage, dtype=np.int64)
    if not np.all(np.isin(official_exit_stage, [2, 3, 4])):
        raise RuntimeError("exit_stage contains values outside {2,3,4}.")
    total = int(batch_size * num_batches)
    official_counts = {
        stage: int(np.sum(official_exit_stage == stage)) for stage in [2, 3, 4]
    }
    official_total = int(len(official_exit_stage))
    probabilities = np.asarray(
        [
            official_counts[2] / official_total,
            official_counts[3] / official_total,
            official_counts[4] / official_total,
        ],
        dtype=np.float64,
    )
    raw_counts = probabilities * total
    scaled_counts = np.floor(raw_counts).astype(np.int64)
    remainder = int(total - scaled_counts.sum())
    fractional = raw_counts - scaled_counts
    order = np.argsort(-fractional)
    for i in range(remainder):
        scaled_counts[order[i % len(order)]] += 1
    route = np.concatenate(
        [
            np.full(int(scaled_counts[0]), 2, dtype=np.int64),
            np.full(int(scaled_counts[1]), 3, dtype=np.int64),
            np.full(int(scaled_counts[2]), 4, dtype=np.int64),
        ],
        axis=0,
    )
    if len(route) != total:
        raise RuntimeError("Route-plan length mismatch.")
    rng = np.random.default_rng(seed)
    rng.shuffle(route)
    route = route.reshape(num_batches, batch_size)
    scaled = {
        2: int(scaled_counts[0]),
        3: int(scaled_counts[1]),
        4: int(scaled_counts[2]),
    }
    return (route, official_counts, scaled)


# Compaction indices
#
# Prepared OUTSIDE timed region.
#
# Stage3:
#     all samples with exit_stage >= 3
#
# Stage4:
#     all samples with exit_stage == 4


def prepare_dynamic_plans(*, route_plan, device):
    plans = []
    for route in route_plan:
        route = np.asarray(route, dtype=np.int64)
        idx3_cpu = np.flatnonzero(route >= 3).astype(np.int64)
        route3 = route[idx3_cpu]
        idx4_in_stage3_cpu = np.flatnonzero(route3 == 4).astype(np.int64)
        idx4_global_cpu = np.flatnonzero(route == 4).astype(np.int64)
        idx3 = torch.from_numpy(idx3_cpu).to(device=device, dtype=torch.long)
        idx4_in_stage3 = torch.from_numpy(idx4_in_stage3_cpu).to(
            device=device, dtype=torch.long
        )
        idx4_global = torch.from_numpy(idx4_global_cpu).to(
            device=device, dtype=torch.long
        )
        plans.append(
            {
                "idx3": (idx3),
                "idx4_in_stage3": (idx4_in_stage3),
                "idx4_global": (idx4_global),
                "n3": int(len(idx3_cpu)),
                "n4": int(len(idx4_global_cpu)),
            }
        )
    return plans


# Manual staged EfficientFormerV2
#
# Confirmed execution chain:
#
# stem_conv1
# -> stem_conv2
# -> stages_0 = Stage1
# -> stages_1 = Stage2
# -> stages_2 = Stage3
# -> stages_3 = Stage4


def backbone_to_stage2(backbone_inner, face):
    x = backbone_inner.stem_conv1(face)
    x = backbone_inner.stem_conv2(x)
    x = backbone_inner.stages_0(x)
    x = backbone_inner.stages_1(x)
    return x


def stage2_to_stage3(backbone_inner, x):
    return backbone_inner.stages_2(x)


def stage3_to_stage4(backbone_inner, x):
    return backbone_inner.stages_3(x)


# Original full model
#
# Current MultiStageContextAuthModel.forward:
#
#   full S1-S4 backbone
#   context_low
#   context_high
#   S2 auth head
#   S3 auth head
#   S4 auth head
#
# This is NOT the fair static deployment baseline.


@torch.inference_mode()
def original_full_forward(model, face, context_low, context_high):
    output = model(face=face, context_low=context_low, context_high=context_high)
    return output["stage4_logit"]


# Fair deployment-oriented Always-S4
#
# Only computes what a pure Always-S4 system needs:
#
#   Backbone through S4
#   context_high
#   Stage4 auth head
#
# It skips:
#
#   context_low
#   S2 auth head
#   S3 auth head


@torch.inference_mode()
def optimized_always_s4(model, backbone_inner, face, context_high):
    x2 = backbone_to_stage2(backbone_inner, face)
    x3 = stage2_to_stage3(backbone_inner, x2)
    x4 = stage3_to_stage4(backbone_inner, x3)
    f4 = model._global_pool(x4)
    c_high = model.context_encoder(context_high)
    stage4_fused = torch.cat([f4, c_high], dim=1)
    stage4_logit = model.stage4_auth_head(stage4_fused).squeeze(dim=-1)
    return stage4_logit


# True Dynamic CORE inference
#
# Real computation:
#
# ALL:
#   Stage2 + context_low + S2 auth
#
# Survivors:
#   Stage3 + S3 auth
#
# Final survivors:
#   context_high + Stage4 + S4 auth
#
# INCLUDED:
#   - true stage skipping
#   - survivor index_select / batch compaction
#   - context branches
#   - FAS authentication heads
#
# EXCLUDED:
#   - G2_auth / G3_auth
#   - G2_face / G3_face
#   - Attribute Heads
#   - 154D / 166D Face-Gate feature construction
#
# Routing is frozen Official-Test route replay.


@torch.inference_mode()
def true_dynamic_core_forward(
    *, model, backbone_inner, face, context_low, context_high, plan
):

    # Stage2 — all samples
    x2 = backbone_to_stage2(backbone_inner, face)
    f2 = model._global_pool(x2)
    c_low = model.context_encoder(context_low)
    stage2_fused = torch.cat([f2, c_low], dim=1)
    stage2_logit = model.stage2_auth_head(stage2_fused).squeeze(dim=-1)

    # Keep output dependency alive.
    result = stage2_logit.sum()

    # Stage3 — survivors only
    if plan["n3"] > 0:
        idx3 = plan["idx3"]
        x2_survivor = torch.index_select(x2, 0, idx3)
        c_low_survivor = torch.index_select(c_low, 0, idx3)
        x3 = stage2_to_stage3(backbone_inner, x2_survivor)
        f3 = model._global_pool(x3)
        stage3_fused = torch.cat([f3, c_low_survivor], dim=1)
        stage3_logit = model.stage3_auth_head(stage3_fused).squeeze(dim=-1)
        result = result + stage3_logit.sum()

        # Stage4 — final survivors only
        if plan["n4"] > 0:
            idx4_in_stage3 = plan["idx4_in_stage3"]
            idx4_global = plan["idx4_global"]
            x3_survivor = torch.index_select(x3, 0, idx4_in_stage3)
            context_high_survivor = torch.index_select(context_high, 0, idx4_global)
            x4 = stage3_to_stage4(backbone_inner, x3_survivor)
            f4 = model._global_pool(x4)
            c_high = model.context_encoder(context_high_survivor)
            stage4_fused = torch.cat([f4, c_high], dim=1)
            stage4_logit = model.stage4_auth_head(stage4_fused).squeeze(dim=-1)
            result = result + stage4_logit.sum()
    return result


# Numerical validation
#
# Manual staged execution MUST reproduce original model.


@torch.inference_mode()
def validate_staged_forward(*, model, backbone_inner, device):
    print()
    print("=" * 110)
    print("STAGED FORWARD NUMERICAL VALIDATION")
    print("=" * 110)
    batch_size = 4
    torch.manual_seed(12345)
    face = torch.randn(batch_size, 3, 224, 224, device=device, dtype=torch.float32)
    context_low = torch.randn(
        batch_size, 3, 112, 112, device=device, dtype=torch.float32
    )
    context_high = torch.randn(
        batch_size, 3, 224, 224, device=device, dtype=torch.float32
    )

    # Original backbone wrapper
    reference_backbone = model.backbone(face)

    # Manual staged backbone
    x2 = backbone_to_stage2(backbone_inner, face)
    x3 = stage2_to_stage3(backbone_inner, x2)
    x4 = stage3_to_stage4(backbone_inner, x3)
    comparisons = {
        "Stage2 feature": (x2, reference_backbone["stage2"]),
        "Stage3 feature": (x3, reference_backbone["stage3"]),
        "Stage4 feature": (x4, reference_backbone["stage4"]),
    }
    max_feature_diff = 0.0
    for name, (manual, reference) in comparisons.items():
        diff = float((manual - reference).abs().max().item())
        max_feature_diff = max(max_feature_diff, diff)
        print(f"{name:25s} max_abs_diff = {diff:.10e}")

    # Full model Stage4 logit
    # vs
    # Optimized static Stage4 logit
    full_output = model(face=face, context_low=context_low, context_high=context_high)
    manual_stage4 = optimized_always_s4(
        model=model,
        backbone_inner=(backbone_inner),
        face=face,
        context_high=(context_high),
    )
    stage4_logit_diff = float(
        (manual_stage4 - full_output["stage4_logit"]).abs().max().item()
    )
    print(f"{'Stage4 logit':25s} max_abs_diff = {stage4_logit_diff:.10e}")
    tolerance = 1e-5
    if max_feature_diff > tolerance:
        raise RuntimeError("Manual staged backbone does not match original backbone.")
    if stage4_logit_diff > tolerance:
        raise RuntimeError(
            "Optimized Stage4 logit does not match original Stage4 logit."
        )
    print()
    print("[Validation] PASSED.")


# CPU timing
#
# CPU execution is synchronous from Python's point of view
# for these eager PyTorch operators, so perf_counter is valid.


def cpu_time_once(function):
    start = time.perf_counter()
    output = function()
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    # Preserve reference until timing has completed.
    _ = output
    return float(elapsed_ms)


# Benchmark one method


def benchmark_method(*, name, function_builder, plans, warmup):
    print()
    print(f"[Benchmark] {name}")

    # Warm-up
    for i in range(warmup):
        plan = plans[i % len(plans)]
        function_builder(plan)()

    # Timed iterations
    times = []
    for index, plan in enumerate(plans):
        function = function_builder(plan)
        elapsed_ms = cpu_time_once(function)
        times.append(elapsed_ms)
        if index == 0 or (index + 1) % 100 == 0 or index == len(plans) - 1:
            print(f"  {index + 1}/{len(plans)}")
    times_np = np.asarray(times, dtype=np.float64)
    median = float(np.median(times_np))
    print(
        "  Min / P99 / Max      : "
        f"{times_np.min():.4f} / "
        f"{np.percentile(times_np, 99):.4f} / "
        f"{times_np.max():.4f} ms"
    )
    print(f"  >2x median batches   : {int(np.sum(times_np > 2.0 * median))}")
    return times


# Main


def main():
    parser = argparse.ArgumentParser()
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
        "--dynamic-scores",
        default=(
            "outputs/"
            "oof_gate_B_seed42/"
            "official_test_dynamic_3formal/"
            "official_test_dynamic_scores.npz"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=(
            "outputs/"
            "oof_gate_B_seed42/"
            "official_test_dynamic_3formal/"
            "latency_benchmark_cpu_core"
        ),
    )
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--num-batches", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Device / thread configuration
    device = torch.device("cpu")
    if args.threads <= 0:
        raise ValueError("--threads must be > 0.")
    torch.set_num_threads(args.threads)

    # Must normally be called before substantial
    # inter-op parallel work begins.
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError as error:
        print("[Warning] Could not set interop threads:", error)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Environment
    print("=" * 110)
    print("TRUE DYNAMIC EARLY-EXIT CPU LATENCY BENCHMARK")
    print("=" * 110)
    print("Device:", device)
    print("Platform:", platform.platform())
    print("Machine:", platform.machine())
    print("PyTorch:", torch.__version__)
    print("Logical CPUs:", os.cpu_count())
    print("PyTorch intra-op threads:", torch.get_num_threads())
    print("PyTorch inter-op threads:", torch.get_num_interop_threads())
    print("MKLDNN enabled:", torch.backends.mkldnn.enabled)
    print("Precision: FP32")
    print("Timing: time.perf_counter")
    print("Input transfer / disk I/O / preprocessing: EXCLUDED")
    print("Dynamic controller: Official-Test route replay")
    print("Online Gate/Attribute overhead: EXCLUDED")
    print("Purpose: CPU core-compute deployment proxy")

    # CPU model name
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    print("CPU:", line.split(":", 1)[1].strip())
                    break
    except Exception as error:
        print("[Warning] CPU model name unavailable:", error)

    # Load Official-Test routes
    scores = np.load(args.dynamic_scores, allow_pickle=False)
    if "exit_stage" not in scores.files:
        raise RuntimeError("dynamic scores missing exit_stage.")
    exit_stage = scores["exit_stage"].astype(np.int64)
    if len(exit_stage) != 67170:
        raise RuntimeError(f"Expected 67170 test routes, got {len(exit_stage)}.")
    official_counts = {stage: int(np.sum(exit_stage == stage)) for stage in [2, 3, 4]}
    print()
    print("Official route:")
    for stage in [2, 3, 4]:
        count = official_counts[stage]
        print(f"  Stage{stage}: {count:6d} ({count / len(exit_stage):.6f})")

    # Load FAS model
    print()
    print("[Model] Loading FAS checkpoint...")
    checkpoint = torch.load(args.fas_checkpoint, map_location="cpu", weights_only=True)
    model = MultiStageContextAuthModel(
        backbone_name=(checkpoint["backbone"]),
        pretrained=False,
        context_dim=int(checkpoint["context_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        dropout=float(checkpoint["dropout"]),
    )
    load_result = model.load_state_dict(checkpoint["model"], strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError("Strict model loading failed.")
    model = model.to(device)
    model.eval()
    backbone_inner = model.backbone.model
    print("[Model] Loaded.")
    print("[Model] Stage channels:", model.backbone.stage_channels)

    # Numerical validation
    validate_staged_forward(model=model, backbone_inner=(backbone_inner), device=device)

    # Output
    all_results = []
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Per-batch-size benchmark
    for batch_size in args.batch_sizes:
        print()
        print("=" * 110)
        print(f"BATCH SIZE = {batch_size}")
        print("=" * 110)
        (route_plan, _, scaled_counts) = build_route_plan(
            official_exit_stage=(exit_stage),
            batch_size=(batch_size),
            num_batches=(args.num_batches),
            seed=(args.seed + batch_size),
        )
        print("Benchmark route counts:")
        total_benchmark_samples = batch_size * args.num_batches
        for stage in [2, 3, 4]:
            print(
                f"  Stage{stage}: "
                f"{scaled_counts[stage]:6d} "
                f"("
                f"{scaled_counts[stage] / total_benchmark_samples:.6f}"
                f")"
            )
        plans = prepare_dynamic_plans(route_plan=route_plan, device=device)

        # Fixed CPU-resident synthetic inputs
        #
        # This deliberately excludes:
        #   disk I/O
        #   image decode
        #   face detection
        #   crop
        #   normalization
        #
        # We measure model inference only.
        torch.manual_seed(args.seed + batch_size)
        face = torch.randn(batch_size, 3, 224, 224, device=device, dtype=torch.float32)
        context_low = torch.randn(
            batch_size, 3, 112, 112, device=device, dtype=torch.float32
        )
        context_high = torch.randn(
            batch_size, 3, 224, 224, device=device, dtype=torch.float32
        )

        # 1. Original full forward
        full_times = benchmark_method(
            name=("Original-Full-Forward"),
            plans=plans,
            warmup=args.warmup,
            function_builder=(
                lambda plan, face=face, context_low=context_low, context_high=context_high: (
                    lambda: original_full_forward(
                        model, face, context_low, context_high
                    )
                )
            ),
        )
        full_summary = summarize_times(times_ms=(full_times), batch_size=(batch_size))
        full_summary["method"] = "Original-Full-Forward"
        full_summary["batch_size"] = batch_size
        all_results.append(full_summary)

        # 2. Fair optimized Always-S4
        static_times = benchmark_method(
            name=("Optimized-Always-S4"),
            plans=plans,
            warmup=args.warmup,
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

        # 3. True Dynamic Core
        dynamic_times = benchmark_method(
            name=("True-Dynamic-Core"),
            plans=plans,
            warmup=args.warmup,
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
        dynamic_summary = summarize_times(
            times_ms=(dynamic_times), batch_size=(batch_size)
        )
        dynamic_summary["method"] = "True-Dynamic-Core"
        dynamic_summary["batch_size"] = batch_size

        # Dynamic vs optimized S4
        static_total_ms = float(np.sum(static_times))
        dynamic_total_ms = float(np.sum(dynamic_times))
        speedup_vs_static = static_total_ms / dynamic_total_ms
        reduction_vs_static = 1.0 - (dynamic_total_ms / static_total_ms)
        dynamic_summary["speedup_vs_optimized_s4"] = float(speedup_vs_static)
        dynamic_summary["latency_reduction_vs_optimized_s4"] = float(
            reduction_vs_static
        )

        # Dynamic vs original full implementation
        full_total_ms = float(np.sum(full_times))
        speedup_vs_full = full_total_ms / dynamic_total_ms
        reduction_vs_full = 1.0 - (dynamic_total_ms / full_total_ms)
        dynamic_summary["speedup_vs_original_full"] = float(speedup_vs_full)
        dynamic_summary["latency_reduction_vs_original_full"] = float(reduction_vs_full)
        all_results.append(dynamic_summary)

        # Print results
        print()
        print("=" * 110)
        print(f"RESULTS — BATCH {batch_size}")
        print("=" * 110)
        for summary in [full_summary, static_summary, dynamic_summary]:
            print()
            print(summary["method"])
            print(f"  Mean batch latency : {summary['mean_batch_latency_ms']:.4f} ms")
            print(f"  Median batch       : {summary['median_batch_latency_ms']:.4f} ms")
            print(f"  P95 batch          : {summary['p95_batch_latency_ms']:.4f} ms")
            print(f"  P99 batch          : {summary['p99_batch_latency_ms']:.4f} ms")
            print(
                "  Min / Max          : "
                f"{summary['min_batch_latency_ms']:.4f} / "
                f"{summary['max_batch_latency_ms']:.4f} ms"
            )
            print(
                f"  Mean / image       : {summary['mean_latency_ms_per_image']:.6f} ms"
            )
            print(
                "  Throughput         : "
                f"{summary['throughput_images_per_second']:.2f} img/s"
            )
            print(f"  >2x median batches : {summary['batches_above_2x_median']}")
        print()
        print("True-Dynamic-Core vs Optimized-Always-S4:")
        print(f"  Speedup             : {speedup_vs_static:.4f}x")
        print(f"  Latency reduction   : {100.0 * reduction_vs_static:.4f}%")
        print()
        print("True-Dynamic-Core vs Original-Full-Forward:")
        print(f"  Speedup             : {speedup_vs_full:.4f}x")
        print(f"  Latency reduction   : {100.0 * reduction_vs_full:.4f}%")

        # Release batch-size-specific tensors.
        del face
        del context_low
        del context_high
        del plans

    # Save
    json_path = output_dir / "true_dynamic_cpu_core_latency_summary.json"
    csv_path = output_dir / "true_dynamic_cpu_core_latency_summary.csv"
    result = {
        "protocol": {
            "device": ("cpu"),
            "platform": (platform.platform()),
            "machine": (platform.machine()),
            "pytorch": (torch.__version__),
            "precision": ("FP32"),
            "timing": ("time.perf_counter"),
            "torch_num_threads": (torch.get_num_threads()),
            "torch_num_interop_threads": (torch.get_num_interop_threads()),
            "logical_cpu_count": (os.cpu_count()),
            "mkldnn_enabled": (torch.backends.mkldnn.enabled),
            "input_io_included": (False),
            "preprocessing_included": (False),
            "routing": ("Official-Test frozen exit_stage replay"),
            "true_stage_skipping": (True),
            "survivor_batch_compaction": (True),
            "online_gate_overhead_included": (False),
            "attribute_head_overhead_included": (False),
            "face_gate_feature_overhead_included": (False),
            "num_batches_per_batch_size": (args.num_batches),
            "warmup_batches": (args.warmup),
            "official_route": {
                "stage2": (official_counts[2]),
                "stage3": (official_counts[3]),
                "stage4": (official_counts[4]),
            },
        },
        "results": (all_results),
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    if all_results:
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
    print("CPU BENCHMARK COMPLETE")
    print("=" * 110)
    print("Saved:", json_path)
    print("Saved:", csv_path)


if __name__ == "__main__":
    main()
