#!/usr/bin/env bash
# Run at the repository root. Both inputs and outputs must be local to your run.
set -euo pipefail
M=${1:-outputs/merged}
D=${2:-outputs/gates}
mkdir -p "$D"
split=(--formal-split-path "$D/split.npz")
python -m scripts.train_formal_g2_auth_gate "${split[@]}" --num-workers "${GATE_WORKERS:-0}" --auth-gate-dir "$M" --attribute-summary "$M/sample_summary.csv" --output-dir "$D/g2"
python -m scripts.train_g3_auth_candidates "${split[@]}" --num-workers "${GATE_WORKERS:-0}" --auth-gate-dir "$M" --output-dir "$D/g3"
for s in 2 3; do
  python -m scripts.train_formal_g2_face_gate "${split[@]}" --stage "$s" --face-gate-dir "$M" --output-dir "$D/f$s"
done
g2="$D/g2/checkpoints/best_val_ap.pt"
f2="$D/f2/checkpoints/best_val_spearman.pt"
python -m scripts.calibrate_tau2_auth "${split[@]}" --auth-gate-dir "$M" --checkpoint "$g2" --output-dir "$D/tau2a"
python -m scripts.calibrate_tau2_face "${split[@]}" --face-gate-dir "$M" --face-checkpoint "$f2" \
  --auth-feature-dir "$M" --auth-checkpoint "$g2" --auth-calibration-json "$D/tau2a/selected_tau2_auth.json" --output-dir "$D/tau2f"
python -m scripts.calibrate_stage3 "${split[@]}" --auth-gate-dir "$M" --face-gate-dir "$M" \
  --g2-auth-checkpoint "$g2" --g2-face-checkpoint "$f2" \
  --g3-auth-checkpoint "$D/g3/current_transition_12d/checkpoints/best_val_ap.pt" \
  --g3-face-checkpoint "$D/f3/checkpoints/best_val_spearman.pt" \
  --tau2-auth-json "$D/tau2a/selected_tau2_auth.json" --tau2-face-json "$D/tau2f/selected_tau2_face.json" \
  --output-dir "$D/tau3"
