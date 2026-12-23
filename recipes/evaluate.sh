#!/usr/bin/env bash
# Run from the repo root. Add --replay for the optional CPU timing experiment.
set -euo pipefail

if [[ $# -gt 1 || ( $# -eq 1 && $1 != --replay ) ]]; then
  echo "Usage: bash recipes/evaluate.sh [--replay]" >&2
  exit 2
fi

python_bin=${PYTHON:-python}
root=${DATA_ROOT:-data/CelebA-Spoof}
out=${OUTPUT_ROOT:-outputs}
gates="$out/gates"
cache="$out/bbox_cache/celeba_spoof_test_bbox"
heads="$out/face_attribute_heads_B_seed42/checkpoints/best_mean_macro_auc.pt"
results="$out/official_test"

if [[ ! -s "$cache.npy" || ! -s "${cache}_invalid.json" ]]; then
  "$python_bin" -m scripts.train_prepare_splits --split test --root "$root" --output-dir "$out"
fi

models=(
  --fas-checkpoint "$out/final_b/checkpoints/best_auc.pt"
  --prior-csv "$out/gate_attribute_prior.csv"
  --g2-auth-checkpoint "$gates/g2/checkpoints/best_val_ap.pt"
  --g2-face-checkpoint "$gates/f2/checkpoints/best_val_spearman.pt"
  --g3-auth-checkpoint "$gates/g3/current_transition_12d/checkpoints/best_val_ap.pt"
  --g3-face-checkpoint "$gates/f3/checkpoints/best_val_spearman.pt"
)
tau2a="$gates/tau2a/selected_tau2_auth.json"
tau2f="$gates/tau2f/selected_tau2_face.json"
tau3a="$gates/tau3/selected_tau3_auth.json"
tau3f="$gates/tau3/selected_tau3_face.json"

"$python_bin" -m scripts.eval_dynamic_official_test "${models[@]}" \
  --root "$root" --bbox-cache-path "$cache.npy" --invalid-bbox-report "${cache}_invalid.json" \
  --reference-auth-dir "$out/merged" --with-attributes \
  --stage2-attribute-checkpoint "$heads" --stage3-attribute-checkpoint "$heads" \
  --stage4-attribute-checkpoint "$heads" \
  --tau2-auth-json "$tau2a" --tau2-face-json "$tau2f" \
  --tau3-auth-json "$tau3a" --tau3-face-json "$tau3f" \
  --batch-size "${BATCH_SIZE:-64}" --num-workers "${WORKERS:-4}" --output-dir "$results"

"$python_bin" -m scripts.evaluate_attribute_predictions \
  --input "$results/official_test_attribute_predictions.npz" --output-dir "$results/attributes"

if [[ ${1:-} == --replay ]]; then
  # The CPU benchmark accepts numbers. Reuse the evaluator's frozen thresholds.
  thresholds=$("$python_bin" - "$tau2a" "$tau2f" "$tau3a" "$tau3f" <<'PY'
import json
import sys
from pathlib import Path

keys = ("tau2_auth", "selected_tau2_face", "selected_tau3_auth", "selected_tau3_face")
print(*(float(json.loads(Path(path).read_text())[key]) for path, key in zip(sys.argv[1:], keys)))
PY
  )
  read -r a2 f2 a3 f3 <<< "$thresholds"
  "$python_bin" -m scripts.benchmark_dynamic_full_cpu "${models[@]}" \
    --attribute-checkpoint "$heads" --dynamic-scores "$results/official_test_dynamic_scores.npz" \
    --dynamic-predictions "$results/official_test_dynamic_predictions.csv" \
    --tau2-auth "$a2" --tau2-face "$f2" --tau3-auth "$a3" --tau3-face "$f3" \
    --batch-sizes 1 --threads "${THREADS:-8}" --output-dir "$results/cpu_replay"
fi
