from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap


# Locked Formal-K3 constants

EXPECTED_TOTAL = 445869
EXPECTED_LIVE = 146279
EXPECTED_SPOOF = 299590

EXPECTED_FOLD_SIZES = [148628, 148622, 148619]

AUTH_X2_DIM = 182
AUTH_X3_DIM = 242

FACE_X2_DIM = 154
FACE_X3_DIM = 166


# Expected input files

AUTH_FILES = {
    "x2_auth": ["x2_auth.npy"],
    "x3_auth": ["x3_auth.npy"],
    "stage2_auth_risk_target": ["stage2_auth_risk_target.npy", "stage2_auth_error.npy"],
    "stage3_auth_risk_target": ["stage3_auth_risk_target.npy", "stage3_auth_error.npy"],
    "original_index": ["original_index.npy"],
    "label": ["label.npy"],
}


FACE_FILES = {
    "x2_face": ["x2_face.npy"],
    "x3_face": ["x3_face.npy"],
    "stage2_face_risk_target": [
        "stage2_face_risk_target.npy",
        "stage2_face_error_rate.npy",
        "stage2_face_risk.npy",
    ],
    "stage3_face_risk_target": [
        "stage3_face_risk_target.npy",
        "stage3_face_error_rate.npy",
        "stage3_face_risk.npy",
    ],
    "face_attribute_mask": [
        # Preferred canonical name.
        "face_attribute_mask.npy",
        # Current Face feature builder name.
        "face_risk_target_mask.npy",
        # Compatibility aliases.
        "face_risk_mask.npy",
        "stage2_face_risk_mask.npy",
        "attribute_mask.npy",
    ],
    # IMPORTANT:
    # required for exact Auth / Face row alignment
    "original_index": ["original_index.npy"],
    "label": ["label.npy"],
}


# Helpers


def resolve_first_existing(
    directory: Path, candidates: list[str], description: str
) -> Path:
    for filename in candidates:
        path = directory / filename
        if path.exists():
            return path
    tried = "\n".join(str(directory / name) for name in candidates)
    raise FileNotFoundError(f"Could not find {description}.\nTried:\n{tried}")


def load_mmap(path: Path):
    return np.load(path, mmap_mode="r")


def ensure_1d(array, name: str):
    if array.ndim != 1:
        raise RuntimeError(f"{name} must be 1-D, got shape {array.shape}.")


def ensure_matrix(array, name: str, expected_dim: int):
    if array.ndim != 2:
        raise RuntimeError(f"{name} must be 2-D, got shape {array.shape}.")
    if array.shape[1] != expected_dim:
        raise RuntimeError(
            f"{name} expected second dimension {expected_dim}, got {array.shape}."
        )


def ensure_same_length(arrays: dict[str, np.ndarray], expected_length: int):
    for name, array in arrays.items():
        if len(array) != expected_length:
            raise RuntimeError(
                f"{name} length mismatch: {len(array)} vs expected {expected_length}."
            )


def save_json(path: Path, obj):
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def safe_replace(source: Path, target: Path):
    if target.exists():
        target.unlink()
    os.replace(source, target)


def save_atomic_npy(path: Path, array):
    tmp_path = path.with_name(path.stem + ".tmp" + path.suffix)
    if tmp_path.exists():
        tmp_path.unlink()
    np.save(tmp_path, array)
    safe_replace(tmp_path, path)


# Resolve one fold


def resolve_fold_sources(*, fold_id: int, auth_dir: Path, face_dir: Path):
    if not auth_dir.exists():
        raise FileNotFoundError(
            f"Fold{fold_id} Auth directory does not exist:\n{auth_dir}"
        )
    if not face_dir.exists():
        raise FileNotFoundError(
            f"Fold{fold_id} Face directory does not exist:\n{face_dir}"
        )
    auth_paths = {}
    for key, candidates in AUTH_FILES.items():
        auth_paths[key] = resolve_first_existing(
            auth_dir, candidates, (f"Fold{fold_id} Auth {key}")
        )
    face_paths = {}
    for key, candidates in FACE_FILES.items():
        face_paths[key] = resolve_first_existing(
            face_dir, candidates, (f"Fold{fold_id} Face {key}")
        )
    return {
        "fold_id": fold_id,
        "auth_dir": auth_dir,
        "face_dir": face_dir,
        "auth": auth_paths,
        "face": face_paths,
    }


# First pass


def inspect_fold(source, expected_size: int | None):
    fold_id = source["fold_id"]

    # Metadata
    auth_index = load_mmap(source["auth"]["original_index"])
    auth_label = load_mmap(source["auth"]["label"])
    face_index = load_mmap(source["face"]["original_index"])
    face_label = load_mmap(source["face"]["label"])
    face_mask = load_mmap(source["face"]["face_attribute_mask"])
    ensure_1d(auth_index, f"Fold{fold_id} Auth original_index")
    ensure_1d(auth_label, f"Fold{fold_id} Auth label")
    ensure_1d(face_index, f"Fold{fold_id} Face original_index")
    ensure_1d(face_label, f"Fold{fold_id} Face label")
    ensure_1d(face_mask, f"Fold{fold_id} Face mask")
    n = len(auth_index)
    if expected_size is not None and n != expected_size:
        raise RuntimeError(
            f"Fold{fold_id} size mismatch: {n} vs expected {expected_size}."
        )
    if len(auth_label) != n:
        raise RuntimeError(f"Fold{fold_id} Auth label length mismatch.")
    if len(face_index) != n:
        raise RuntimeError(f"Fold{fold_id} Auth/Face sample-count mismatch.")
    if len(face_label) != n:
        raise RuntimeError(f"Fold{fold_id} Face label length mismatch.")
    if len(face_mask) != n:
        raise RuntimeError(f"Fold{fold_id} Face mask length mismatch.")

    # Materialize small metadata arrays
    auth_index_np = np.asarray(auth_index, dtype=np.int64)
    face_index_np = np.asarray(face_index, dtype=np.int64)
    auth_label_np = np.asarray(auth_label, dtype=np.uint8)
    face_label_np = np.asarray(face_label, dtype=np.uint8)
    face_mask_np = np.asarray(face_mask, dtype=bool)

    # Auth / Face exact alignment
    if not np.array_equal(auth_index_np, face_index_np):
        mismatch = np.flatnonzero(auth_index_np != face_index_np)
        raise RuntimeError(
            f"Fold{fold_id} Auth/Face "
            "original_index alignment failed.\n"
            f"First mismatch row: "
            f"{int(mismatch[0])}"
        )
    if not np.array_equal(auth_label_np, face_label_np):
        mismatch = np.flatnonzero(auth_label_np != face_label_np)
        raise RuntimeError(
            f"Fold{fold_id} Auth/Face "
            "label alignment failed.\n"
            f"First mismatch row: "
            f"{int(mismatch[0])}"
        )

    # No duplicate original_index inside fold
    if len(np.unique(auth_index_np)) != n:
        raise RuntimeError(f"Fold{fold_id} contains duplicated original_index.")

    # Label convention
    # 0 = Live
    # 1 = Spoof
    unique_labels = set(np.unique(auth_label_np).tolist())
    if not unique_labels.issubset({0, 1}):
        raise RuntimeError(f"Fold{fold_id} invalid labels: {sorted(unique_labels)}")

    # Face mask MUST equal Live-only
    expected_face_mask = auth_label_np == 0
    if not np.array_equal(face_mask_np, expected_face_mask):
        mismatch_count = int(np.sum(face_mask_np != expected_face_mask))
        raise RuntimeError(
            f"Fold{fold_id} Face mask is not "
            "exactly label == 0.\n"
            f"Mismatch rows: {mismatch_count}"
        )

    # Feature matrices
    x2_auth = load_mmap(source["auth"]["x2_auth"])
    x3_auth = load_mmap(source["auth"]["x3_auth"])
    x2_face = load_mmap(source["face"]["x2_face"])
    x3_face = load_mmap(source["face"]["x3_face"])
    ensure_matrix(x2_auth, f"Fold{fold_id} x2_auth", AUTH_X2_DIM)
    ensure_matrix(x3_auth, f"Fold{fold_id} x3_auth", AUTH_X3_DIM)
    ensure_matrix(x2_face, f"Fold{fold_id} x2_face", FACE_X2_DIM)
    ensure_matrix(x3_face, f"Fold{fold_id} x3_face", FACE_X3_DIM)

    # Targets
    s2_auth_target = load_mmap(source["auth"]["stage2_auth_risk_target"])
    s3_auth_target = load_mmap(source["auth"]["stage3_auth_risk_target"])
    s2_face_target = load_mmap(source["face"]["stage2_face_risk_target"])
    s3_face_target = load_mmap(source["face"]["stage3_face_risk_target"])
    ensure_1d(s2_auth_target, (f"Fold{fold_id} stage2_auth_risk_target"))
    ensure_1d(s3_auth_target, (f"Fold{fold_id} stage3_auth_risk_target"))
    ensure_1d(s2_face_target, (f"Fold{fold_id} stage2_face_risk_target"))
    ensure_1d(s3_face_target, (f"Fold{fold_id} stage3_face_risk_target"))
    ensure_same_length(
        {
            "x2_auth": x2_auth,
            "x3_auth": x3_auth,
            "x2_face": x2_face,
            "x3_face": x3_face,
            "stage2_auth_risk_target": s2_auth_target,
            "stage3_auth_risk_target": s3_auth_target,
            "stage2_face_risk_target": s2_face_target,
            "stage3_face_risk_target": s3_face_target,
        },
        n,
    )

    # Auth targets must be binary
    for target_name, target in [
        ("stage2_auth_risk_target", s2_auth_target),
        ("stage3_auth_risk_target", s3_auth_target),
    ]:
        target_np = np.asarray(target)
        if not np.isfinite(target_np).all():
            raise RuntimeError(
                f"Fold{fold_id} {target_name} contains non-finite values."
            )
        values = set(np.unique(target_np).tolist())
        if not values.issubset({0, 1, 0.0, 1.0}):
            raise RuntimeError(
                f"Fold{fold_id} {target_name} is not binary: {sorted(values)}"
            )

    # Face targets
    #
    # Live: [0,1]
    # Spoof: sentinel -1
    live = auth_label_np == 0
    spoof = auth_label_np == 1
    for target_name, target in [
        ("stage2_face_risk_target", s2_face_target),
        ("stage3_face_risk_target", s3_face_target),
    ]:
        live_values = np.asarray(target[live], dtype=np.float32)
        if not np.isfinite(live_values).all():
            raise RuntimeError(
                f"Fold{fold_id} {target_name} contains non-finite Live targets."
            )
        if len(live_values) > 0:
            if float(live_values.min()) < 0.0 or float(live_values.max()) > 1.0:
                raise RuntimeError(
                    f"Fold{fold_id} {target_name} Live values are outside [0,1]."
                )
        spoof_values = np.asarray(target[spoof], dtype=np.float32)
        if len(spoof_values) > 0:
            if not np.allclose(spoof_values, -1.0, atol=1e-6, rtol=0.0):
                bad_count = int(
                    np.sum(~np.isclose(spoof_values, -1.0, atol=1e-6, rtol=0.0))
                )
                raise RuntimeError(
                    f"Fold{fold_id} "
                    f"{target_name} Spoof rows "
                    "must use sentinel -1.\n"
                    f"Bad rows: {bad_count}"
                )

    # Summary
    summary = {
        "fold_id": int(fold_id),
        "samples": int(n),
        "live": int(live.sum()),
        "spoof": int(spoof.sum()),
        "stage2_auth_errors": int(np.asarray(s2_auth_target, dtype=np.uint8).sum()),
        "stage3_auth_errors": int(np.asarray(s3_auth_target, dtype=np.uint8).sum()),
        "stage2_face_mean_risk_live": float(
            np.asarray(s2_face_target[live], dtype=np.float32).mean()
        ),
        "stage3_face_mean_risk_live": float(
            np.asarray(s3_face_target[live], dtype=np.float32).mean()
        ),
    }
    return {
        "original_index": auth_index_np,
        "label": auth_label_np,
        "face_mask": face_mask_np,
        "summary": summary,
    }


# Optional subject map


def load_subject_map(path: Path, canonical_index: np.ndarray):
    if not path.exists():
        raise FileNotFoundError(f"Subject map CSV does not exist:\n{path}")
    df = pd.read_csv(path)
    required = {"original_index", "subject_id"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Subject map CSV missing columns: {sorted(missing)}")
    if df["original_index"].duplicated().any():
        raise RuntimeError("Subject map contains duplicated original_index.")
    mapping = df[["original_index", "subject_id"]].copy()
    mapping["original_index"] = mapping["original_index"].astype(np.int64)
    mapping["subject_id"] = mapping["subject_id"].astype(str)
    mapping = mapping.set_index("original_index")
    canonical_set = set(canonical_index.tolist())
    map_set = set(mapping.index.tolist())
    missing_indices = canonical_set - map_set
    if missing_indices:
        first_missing = sorted(missing_indices)[:10]
        raise RuntimeError(
            "Subject map does not cover every "
            "Formal OOF sample.\n"
            f"First missing original_index: "
            f"{first_missing}"
        )
    subject_ids = mapping.loc[canonical_index, "subject_id"].to_numpy(dtype=str)
    if len(subject_ids) != len(canonical_index):
        raise RuntimeError("Subject ID alignment failed.")
    return subject_ids


# Output memmap helpers


def create_output_memmap(path: Path, *, dtype, shape):
    tmp_path = path.with_name(path.stem + ".tmp" + path.suffix)
    if tmp_path.exists():
        tmp_path.unlink()
    mmap = open_memmap(tmp_path, mode="w+", dtype=dtype, shape=shape)
    return (mmap, tmp_path)


def copy_matrix_in_chunks(
    *,
    source_path: Path,
    output_memmap,
    positions: np.ndarray,
    expected_dim: int,
    chunk_size: int,
    name: str,
):
    source = np.load(source_path, mmap_mode="r")
    ensure_matrix(source, name, expected_dim)
    if len(source) != len(positions):
        raise RuntimeError(f"{name} row-count mismatch.")
    for start in range(0, len(source), chunk_size):
        end = min(start + chunk_size, len(source))
        block = np.asarray(source[start:end], dtype=np.float32)
        if not np.isfinite(block).all():
            raise RuntimeError(
                f"{name} contains non-finite values in rows [{start}:{end})."
            )
        output_memmap[positions[start:end]] = block


def copy_vector_in_chunks(
    *,
    source_path: Path,
    output_memmap,
    positions: np.ndarray,
    dtype,
    chunk_size: int,
    name: str,
):
    source = np.load(source_path, mmap_mode="r")
    ensure_1d(source, name)
    if len(source) != len(positions):
        raise RuntimeError(f"{name} row-count mismatch.")
    for start in range(0, len(source), chunk_size):
        end = min(start + chunk_size, len(source))
        block = np.asarray(source[start:end], dtype=dtype)
        output_memmap[positions[start:end]] = block


# Main


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Build the canonical Formal K=3 "
            "OOF Gate dataset by merging the "
            "three subject-disjoint held-out folds."
        )
    )
    parser.add_argument(
        "--fold-auth-dirs",
        nargs=3,
        required=True,
        metavar=("FOLD0_AUTH", "FOLD1_AUTH", "FOLD2_AUTH"),
    )
    parser.add_argument(
        "--fold-face-dirs",
        nargs=3,
        required=True,
        metavar=("FOLD0_FACE", "FOLD1_FACE", "FOLD2_FACE"),
    )
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--subject-map-csv",
        type=str,
        default=None,
        help=(
            "Optional CSV containing at least "
            "original_index and subject_id. "
            "If supplied, subject-disjointness "
            "across OOF folds is re-verified."
        ),
    )
    parser.add_argument(
        "--verify-original-errors",
        action="store_true",
        help="Also check the historical run's stage 2 and 3 error counts (281, 193).",
    )
    parser.add_argument("--expected-total", type=int, default=EXPECTED_TOTAL)
    parser.add_argument("--expected-live", type=int, default=EXPECTED_LIVE)
    parser.add_argument("--expected-spoof", type=int, default=EXPECTED_SPOOF)
    parser.add_argument(
        "--expected-fold-sizes", nargs=3, type=int, default=EXPECTED_FOLD_SIZES
    )
    parser.add_argument("--chunk-size", type=int, default=16384)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{manifest_path} already exists.\n"
            "Use --overwrite only if rebuilding "
            "the Formal canonical dataset is intended."
        )

    # Resolve inputs
    sources = []
    for fold_id in range(3):
        source = resolve_fold_sources(
            fold_id=fold_id,
            auth_dir=Path(args.fold_auth_dirs[fold_id]),
            face_dir=Path(args.fold_face_dirs[fold_id]),
        )
        sources.append(source)

    # First pass
    print()
    print("=" * 100)
    print("FORMAL K=3 GATE DATASET: FIRST PASS")
    print("=" * 100)
    fold_metadata = []
    for fold_id, source in enumerate(sources):
        print()
        print(f"[Fold {fold_id}] Inspecting...")
        metadata = inspect_fold(
            source, expected_size=(args.expected_fold_sizes[fold_id])
        )
        fold_metadata.append(metadata)
        print(metadata["summary"])

    # Cross-fold integrity
    all_indices = np.concatenate(
        [item["original_index"] for item in fold_metadata]
    ).astype(np.int64, copy=False)
    if len(all_indices) != (args.expected_total):
        raise RuntimeError(
            "Total Formal K3 row count mismatch: "
            f"{len(all_indices)} vs "
            f"{args.expected_total}."
        )
    unique_indices = np.unique(all_indices)
    if len(unique_indices) != len(all_indices):
        duplicate_count = len(all_indices) - len(unique_indices)
        raise RuntimeError(
            "Held-out folds overlap in "
            "original_index.\n"
            f"Duplicate count: "
            f"{duplicate_count}"
        )
    print()
    print("[Integrity] Fold0/Fold1/Fold2 original_index are mutually disjoint.")

    # Canonical row order:
    # ascending original_index
    canonical_index = np.sort(all_indices)
    n = len(canonical_index)

    # Canonical metadata
    canonical_label = np.empty(n, dtype=np.uint8)
    canonical_fold_id = np.empty(n, dtype=np.int8)
    canonical_face_mask = np.empty(n, dtype=bool)
    written = np.zeros(n, dtype=bool)
    fold_positions = []
    for fold_id, metadata in enumerate(fold_metadata):
        index = metadata["original_index"]
        positions = np.searchsorted(canonical_index, index)
        if not np.array_equal(canonical_index[positions], index):
            raise RuntimeError(f"Fold{fold_id} canonical index mapping failed.")
        if written[positions].any():
            raise RuntimeError(
                f"Fold{fold_id} attempts to write already occupied canonical rows."
            )
        canonical_label[positions] = metadata["label"]
        canonical_fold_id[positions] = fold_id
        canonical_face_mask[positions] = metadata["face_mask"]
        written[positions] = True
        fold_positions.append(positions)
    if not written.all():
        raise RuntimeError("Some canonical rows were never assigned.")

    # Global counts
    live_count = int((canonical_label == 0).sum())
    spoof_count = int((canonical_label == 1).sum())
    if live_count != (args.expected_live):
        raise RuntimeError(
            f"Live count mismatch: {live_count} vs {args.expected_live}."
        )
    if spoof_count != (args.expected_spoof):
        raise RuntimeError(
            f"Spoof count mismatch: {spoof_count} vs {args.expected_spoof}."
        )
    if not np.array_equal(canonical_face_mask, canonical_label == 0):
        raise RuntimeError("Canonical Face mask is not exactly label == 0.")
    print()
    print("[Integrity] Total samples:", n)
    print("[Integrity] Live:", live_count)
    print("[Integrity] Spoof:", spoof_count)
    print("[Integrity] Face-valid:", int(canonical_face_mask.sum()))

    # Optional subject IDs
    subject_ids = None
    if args.subject_map_csv is not None:
        subject_ids = load_subject_map(Path(args.subject_map_csv), canonical_index)
        subject_to_fold = {}
        for subject_id, fold_id in zip(subject_ids, canonical_fold_id):
            subject_id = str(subject_id)
            fold_id = int(fold_id)
            if subject_id in subject_to_fold:
                if subject_to_fold[subject_id] != fold_id:
                    raise RuntimeError(
                        "Subject leakage across "
                        "OOF folds detected:\n"
                        f"subject_id={subject_id}\n"
                        f"folds="
                        f"{subject_to_fold[subject_id]},"
                        f"{fold_id}"
                    )
            else:
                subject_to_fold[subject_id] = fold_id
        print("[Integrity] Subject-disjointness across folds: VERIFIED")
        print("[Integrity] Unique subjects:", len(subject_to_fold))

    # Second pass
    print()
    print("=" * 100)
    print("FORMAL K=3 GATE DATASET: SECOND PASS")
    print("=" * 100)
    output_specs = {
        "x2_auth": {"shape": (n, AUTH_X2_DIM), "dtype": np.float32},
        "x3_auth": {"shape": (n, AUTH_X3_DIM), "dtype": np.float32},
        "x2_face": {"shape": (n, FACE_X2_DIM), "dtype": np.float32},
        "x3_face": {"shape": (n, FACE_X3_DIM), "dtype": np.float32},
        "stage2_auth_risk_target": {"shape": (n,), "dtype": np.uint8},
        "stage3_auth_risk_target": {"shape": (n,), "dtype": np.uint8},
        "stage2_face_risk_target": {"shape": (n,), "dtype": np.float32},
        "stage3_face_risk_target": {"shape": (n,), "dtype": np.float32},
    }
    output_memmaps = {}
    temp_paths = {}
    for name, spec in output_specs.items():
        final_path = output_dir / f"{name}.npy"
        mmap_obj, tmp_path = create_output_memmap(
            final_path, dtype=spec["dtype"], shape=spec["shape"]
        )
        output_memmaps[name] = mmap_obj
        temp_paths[name] = tmp_path

    # Copy all three folds
    for fold_id, source in enumerate(sources):
        positions = fold_positions[fold_id]
        print()
        print(f"[Fold {fold_id}] Writing {len(positions)} rows...")

        # Auth matrices
        copy_matrix_in_chunks(
            source_path=(source["auth"]["x2_auth"]),
            output_memmap=(output_memmaps["x2_auth"]),
            positions=positions,
            expected_dim=AUTH_X2_DIM,
            chunk_size=args.chunk_size,
            name=(f"Fold{fold_id} x2_auth"),
        )
        copy_matrix_in_chunks(
            source_path=(source["auth"]["x3_auth"]),
            output_memmap=(output_memmaps["x3_auth"]),
            positions=positions,
            expected_dim=AUTH_X3_DIM,
            chunk_size=args.chunk_size,
            name=(f"Fold{fold_id} x3_auth"),
        )

        # Face matrices
        copy_matrix_in_chunks(
            source_path=(source["face"]["x2_face"]),
            output_memmap=(output_memmaps["x2_face"]),
            positions=positions,
            expected_dim=FACE_X2_DIM,
            chunk_size=args.chunk_size,
            name=(f"Fold{fold_id} x2_face"),
        )
        copy_matrix_in_chunks(
            source_path=(source["face"]["x3_face"]),
            output_memmap=(output_memmaps["x3_face"]),
            positions=positions,
            expected_dim=FACE_X3_DIM,
            chunk_size=args.chunk_size,
            name=(f"Fold{fold_id} x3_face"),
        )

        # Auth targets
        copy_vector_in_chunks(
            source_path=(source["auth"]["stage2_auth_risk_target"]),
            output_memmap=(output_memmaps["stage2_auth_risk_target"]),
            positions=positions,
            dtype=np.uint8,
            chunk_size=args.chunk_size,
            name=(f"Fold{fold_id} stage2_auth_risk_target"),
        )
        copy_vector_in_chunks(
            source_path=(source["auth"]["stage3_auth_risk_target"]),
            output_memmap=(output_memmaps["stage3_auth_risk_target"]),
            positions=positions,
            dtype=np.uint8,
            chunk_size=args.chunk_size,
            name=(f"Fold{fold_id} stage3_auth_risk_target"),
        )

        # Face targets
        copy_vector_in_chunks(
            source_path=(source["face"]["stage2_face_risk_target"]),
            output_memmap=(output_memmaps["stage2_face_risk_target"]),
            positions=positions,
            dtype=np.float32,
            chunk_size=args.chunk_size,
            name=(f"Fold{fold_id} stage2_face_risk_target"),
        )
        copy_vector_in_chunks(
            source_path=(source["face"]["stage3_face_risk_target"]),
            output_memmap=(output_memmaps["stage3_face_risk_target"]),
            positions=positions,
            dtype=np.float32,
            chunk_size=args.chunk_size,
            name=(f"Fold{fold_id} stage3_face_risk_target"),
        )

    # Flush and close memmaps
    for mmap_obj in output_memmaps.values():
        mmap_obj.flush()
    output_memmaps.clear()

    # Promote temporary .npy files
    for name, tmp_path in temp_paths.items():
        final_path = output_dir / f"{name}.npy"
        safe_replace(tmp_path, final_path)

    # Save canonical metadata
    save_atomic_npy(
        output_dir / "original_index.npy", canonical_index.astype(np.int64, copy=False)
    )
    save_atomic_npy(
        output_dir / "label.npy", canonical_label.astype(np.uint8, copy=False)
    )
    save_atomic_npy(
        output_dir / "fold_id.npy", canonical_fold_id.astype(np.int8, copy=False)
    )
    save_atomic_npy(
        output_dir / "face_attribute_mask.npy",
        canonical_face_mask.astype(bool, copy=False),
    )

    # Final shape checks
    print()
    print("=" * 100)
    print("FINAL CANONICAL INTEGRITY CHECK")
    print("=" * 100)
    final_shapes = {
        "x2_auth": (args.expected_total, AUTH_X2_DIM),
        "x3_auth": (args.expected_total, AUTH_X3_DIM),
        "x2_face": (args.expected_total, FACE_X2_DIM),
        "x3_face": (args.expected_total, FACE_X3_DIM),
        "stage2_auth_risk_target": (args.expected_total,),
        "stage3_auth_risk_target": (args.expected_total,),
        "stage2_face_risk_target": (args.expected_total,),
        "stage3_face_risk_target": (args.expected_total,),
    }
    for name, expected_shape in final_shapes.items():
        array = np.load(output_dir / f"{name}.npy", mmap_mode="r")
        if array.shape != (expected_shape):
            raise RuntimeError(
                f"Final {name} shape {array.shape}, expected {expected_shape}."
            )
        print(f"[OK] {name}: {array.shape} {array.dtype}")

    # Global Auth error counts
    final_s2_auth = np.load(output_dir / "stage2_auth_risk_target.npy", mmap_mode="r")
    final_s3_auth = np.load(output_dir / "stage3_auth_risk_target.npy", mmap_mode="r")
    stage2_auth_errors = int(np.asarray(final_s2_auth, dtype=np.uint8).sum())
    stage3_auth_errors = int(np.asarray(final_s3_auth, dtype=np.uint8).sum())
    print()
    print("Stage2 Auth errors:", stage2_auth_errors)
    print("Stage3 Auth errors:", stage3_auth_errors)

    # The last current-state feature is the stage's binary prediction.
    # Check the complete row mapping on every run, including retrained folds.
    for stage, column, target in ((2, 181, final_s2_auth), (3, 229, final_s3_auth)):
        predictions = np.load(output_dir / f"x{stage}_auth.npy", mmap_mode="r")[
            :, column
        ]
        if not np.isin(predictions, [0, 1]).all():
            raise RuntimeError(f"Invalid binary predictions at stage {stage}.")
        if not np.array_equal(predictions != canonical_label, target):
            raise RuntimeError(
                f"Stage {stage} errors do not match predictions and labels."
            )
    if args.verify_original_errors and (stage2_auth_errors, stage3_auth_errors) != (
        281,
        193,
    ):
        raise RuntimeError(
            "The original experiment recorded 281 stage 2 errors and 193 stage 3 errors."
        )
    print("[Integrity] Per-row authentication errors: VERIFIED")

    # Sample summary CSV
    sample_summary = pd.DataFrame(
        {
            "canonical_row": np.arange(n, dtype=np.int64),
            "original_index": canonical_index,
            "label": canonical_label,
            "fold_id": canonical_fold_id,
            "face_attribute_mask": canonical_face_mask,
        }
    )
    if subject_ids is not None:
        sample_summary["subject_id"] = subject_ids
    sample_summary.to_csv(output_dir / "sample_summary.csv", index=False)

    # Fold summary CSV
    fold_summary = pd.DataFrame([item["summary"] for item in fold_metadata])
    fold_summary.to_csv(output_dir / "fold_summary.csv", index=False)

    # Schema
    schema = {
        "num_samples": int(n),
        "row_order": "ascending original_index",
        "label_convention": {"0": "Live", "1": "Spoof"},
        "x2_auth": {
            "shape": [int(n), AUTH_X2_DIM],
            "layout": {
                "0:176": "Stage2 fused representation",
                "176:182": "Stage2 Auth state",
            },
            "formal_g2_auth_input": "x2_auth[:, 176:182]",
        },
        "x3_auth": {
            "shape": [int(n), AUTH_X3_DIM],
            "layout": {
                "0:224": "Stage3 fused representation",
                "224:230": "Stage3 current Auth state",
                "230:236": "Stage2 previous Auth state",
                "236:242": "S2->S3 transition",
            },
            "formal_g3_auth_candidates": {
                "current_state_6d": "x3_auth[:, 224:230]",
                "current_transition_12d": "concat(x3_auth[:,224:230], "
                "x3_auth[:,236:242])",
                "state_transition_all_18d": "x3_auth[:,224:242]",
            },
        },
        "x2_face": {
            "shape": [int(n), FACE_X2_DIM],
            "formal_g2_face_input": "all 154 dimensions",
        },
        "x3_face": {"shape": [int(n), FACE_X3_DIM]},
        "stage2_auth_risk_target": {"type": "binary Stage2 Auth error"},
        "stage3_auth_risk_target": {"type": "binary Stage3 Auth error"},
        "stage2_face_risk_target": {
            "type": "continuous mean binary error rate over 40 facial attributes",
            "supervision": "Live-only",
            "spoof_sentinel": -1.0,
        },
        "stage3_face_risk_target": {
            "type": "continuous mean binary error rate over 40 facial attributes",
            "supervision": "Live-only",
            "spoof_sentinel": -1.0,
        },
        "face_attribute_mask": "exactly label == 0",
    }
    save_json(output_dir / "schema.json", schema)

    # Manifest
    manifest = {
        "experiment": "formal_k3_gate_dataset",
        "protocol": {
            "k": 3,
            "canonical_row_order": "ascending original_index",
            "expected_total": int(args.expected_total),
            "expected_live": int(args.expected_live),
            "expected_spoof": int(args.expected_spoof),
            "expected_fold_sizes": [int(x) for x in args.expected_fold_sizes],
            "face_supervision": (
                "Live-only; Spoof rows retained for global row alignment"
            ),
            "gate_split_created_here": False,
            "feature_reconstruction": False,
            "attribute_prior_recomputed": False,
            "stage4_sample_information_used": False,
        },
        "actual": {
            "samples": int(n),
            "live": live_count,
            "spoof": spoof_count,
            "face_valid": int(canonical_face_mask.sum()),
            "stage2_auth_errors": stage2_auth_errors,
            "stage3_auth_errors": stage3_auth_errors,
            "subject_map_used": (subject_ids is not None),
        },
        "folds": [
            {
                "fold_id": int(source["fold_id"]),
                "auth_dir": str(source["auth_dir"].resolve()),
                "face_dir": str(source["face_dir"].resolve()),
                "summary": fold_metadata[source["fold_id"]]["summary"],
            }
            for source in sources
        ],
        "outputs": [
            "x2_auth.npy",
            "x3_auth.npy",
            "x2_face.npy",
            "x3_face.npy",
            "stage2_auth_risk_target.npy",
            "stage3_auth_risk_target.npy",
            "stage2_face_risk_target.npy",
            "stage3_face_risk_target.npy",
            "face_attribute_mask.npy",
            "original_index.npy",
            "label.npy",
            "fold_id.npy",
            "sample_summary.csv",
            "fold_summary.csv",
            "schema.json",
            "manifest.json",
        ],
    }
    save_json(manifest_path, manifest)

    # Final report
    print()
    print("=" * 100)
    print("FORMAL K=3 CANONICAL GATE DATASET BUILT")
    print("=" * 100)
    print("Output:", output_dir.resolve())
    print()
    print("Samples:", n)
    print("Live:", live_count)
    print("Spoof:", spoof_count)
    print("Face-valid:", int(canonical_face_mask.sum()))
    print()
    print("Stage2 Auth errors:", stage2_auth_errors)
    print("Stage3 Auth errors:", stage3_auth_errors)
    print()
    if subject_ids is None:
        print("[NOTE] --subject-map-csv was not provided.")
        print(
            "[NOTE] Existing Formal OOF fold membership "
            "is retained, but subject IDs were not "
            "re-verified inside this aggregation script."
        )
    else:
        print("Subject-disjointness: VERIFIED")
    print()
    print("Next step:")
    print(
        "Create ONE shared subject-disjoint "
        "Gate-Train / Gate-Val / Gate-Calib split "
        f"over the canonical {n} rows."
    )
    print("=" * 100)


if __name__ == "__main__":
    main()
