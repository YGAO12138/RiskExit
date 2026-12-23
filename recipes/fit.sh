#!/usr/bin/env bash
# Stages run separately so a failed job can be resumed at a stage boundary.
set -euo pipefail
root=${DATA_ROOT:-data/CelebA-Spoof}
case "${1:-}" in
  prepare)
    python -m scripts.train_prepare_splits --root "$root"
    python -m scripts.train_prepare_splits --root "$root" --split test
    ;;
  model)
    python -m scripts.train_multistage_context --root "$root" \
      --split-path outputs/splits/train_dev.npz --output-dir outputs/final_b
    python -m scripts.train_face_attribute_heads --root "$root" \
      --base-checkpoint outputs/final_b/checkpoints/best_auc.pt \
      --split-path outputs/splits/train_dev.npz
    python -m scripts.build_dev_prior --attribute-dir outputs/face_attribute_heads_B_seed42 \
      --output outputs/gate_attribute_prior.csv
    ;;
  fold)
    case "${2:-}" in 0|1|2) fold="$2";; *) echo "Expected fold 0, 1 or 2" >&2; exit 2;; esac
    common=(--root "$root" --fold-id "$fold" --oof-folds-path outputs/splits/oof.npz)
    python -m scripts.train_oof_temporary_b "${common[@]}"
    python -m scripts.train_face_attribute_heads "${common[@]}"
    python -m scripts.export_oof "${common[@]}"
    ;;
  merge)
    python -m scripts.prepare_gate_data --root "$root"
    ;;
  *) echo "Usage: bash recipes/fit.sh {prepare|model|fold N|merge}" >&2; exit 2;;
esac
