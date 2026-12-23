"""Release companion for conditional G3 calibration, using the original G2 rules.

This is a new implementation. Only the existing subject-disjoint Gate-Calib rows
that pass through S2 are used. The face-risk cutoff comes from Gate-Train.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from models.auth_risk_gate import AuthRiskGate
from models.face_risk_gate import FaceRiskGate
from scripts.calibrate_tau2_auth import threshold_for_s2l_recall
from scripts.calibrate_tau2_face import select_operating_point
from scripts.eval_dynamic_official_test import gate_score, load_gate, load_threshold
from scripts.train_formal_g2_auth_gate import hash_int_array


def deferred_to_stage3(pred2, auth2, face2, tau2_auth, tau2_face):
    """Spoof predictions bypass the face gate. Threshold ties continue."""
    exit2 = (auth2 < tau2_auth) & ((pred2 == 1) | (face2 < tau2_face))
    return ~exit2


def calibrate_deferred(*, label, pred3, auth3, face3, true_risk, train_q90):
    """Inputs contain deferred calibration rows only. Never use test labels."""
    s2l = (label == 1) & (pred3 == 0)
    tau_auth, _, positives = threshold_for_s2l_recall(
        risk_score=auth3, spoof_to_live=s2l, target_recall=1.0
    )
    eligible = (label == 0) & (pred3 == 0) & (auth3 < tau_auth)
    targets = true_risk[eligible]
    if not np.isfinite(targets).all() or np.any((targets < 0) | (targets > 1)):
        raise ValueError("Invalid genuine-face attribute error fraction.")
    point = select_operating_point(
        face_score=face3[eligible],
        true_face_risk=targets,
        high_risk_mask=targets >= train_q90,
        target_recall=0.95,
    )
    auth = {
        "selected_tau3_auth": tau_auth,
        "deferred_samples": int(len(label)),
        "spoof_to_live_samples": int(positives),
        "target_spoof_to_live_recall": 1.0,
        "spoof_to_live_recall": float((auth3[s2l] >= tau_auth).mean()),
    }
    face = {
        "selected_tau3_face": point.pop("tau2_face"),
        "high_risk_cutoff_train_q90": train_q90,
        **point,
    }
    return auth, face


def calibration_rows(path, original_index):
    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if manifest["original_index_sha256"] != hash_int_array(original_index):
        raise ValueError("Subject split belongs to a different feature ordering.")
    with np.load(path, allow_pickle=False) as split:
        rows = [split[f"gate_{part}_rows"] for part in ("train", "val", "calib")]
    if not np.array_equal(
        np.sort(np.concatenate(rows)), np.arange(len(original_index))
    ):
        raise ValueError("Formal split must be a disjoint partition of all rows.")
    return rows[2]


def score(path, kind, dim, features):
    model, mean, std, checkpoint = load_gate(
        checkpoint_path=path,
        gate_class=AuthRiskGate if kind == "auth" else FaceRiskGate,
        expected_dim=dim,
        default_hidden1=32 if kind == "auth" else 64,
        default_hidden2=16 if kind == "auth" else 32,
        device="cpu",
        name=path.name,
    )
    if dim == 12 and checkpoint.get("candidate_name") != "current_transition_12d":
        raise ValueError("Expected the 12D current + transition G3 auth model.")
    scores = gate_score(model, features, mean, std, "cpu")
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite gate scores from {path}.")
    return scores, checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "auth-gate-dir",
        "face-gate-dir",
        "formal-split-path",
        "output-dir",
        "g2-auth-checkpoint",
        "g2-face-checkpoint",
        "g3-auth-checkpoint",
        "g3-face-checkpoint",
        "tau2-auth-json",
        "tau2-face-json",
    ):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    auth, face = args.auth_gate_dir, args.face_gate_dir

    def read(folder, name):
        return np.load(folder / (name + ".npy"), mmap_mode="r", allow_pickle=False)

    for key in ("label", "original_index"):
        if not np.array_equal(read(auth, key), read(face, key)):
            raise ValueError(f"Auth and face rows disagree on {key}.")
    rows = calibration_rows(args.formal_split_path, read(auth, "original_index"))
    tau2a = load_threshold(
        args.tau2_auth_json, ["tau2_auth", "selected_tau2_auth"], "tau2_auth"
    )
    tau2f = load_threshold(
        args.tau2_face_json, ["selected_tau2_face", "tau2_face"], "tau2_face"
    )
    x2 = read(auth, "x2_auth")[rows, 176:182]
    a2, _ = score(args.g2_auth_checkpoint, "auth", 6, x2)
    f2, _ = score(args.g2_face_checkpoint, "face", 154, read(face, "x2_face")[rows])
    rows = rows[deferred_to_stage3(x2[:, 5], a2, f2, tau2a, tau2f)]
    x3 = read(auth, "x3_auth")
    current = x3[rows, 224:230]
    features = np.column_stack((current, x3[rows, 236:242]))
    a3, _ = score(args.g3_auth_checkpoint, "auth", 12, features)
    f3, checkpoint = score(
        args.g3_face_checkpoint, "face", 166, read(face, "x3_face")[rows]
    )
    results = calibrate_deferred(
        label=read(auth, "label")[rows],
        pred3=current[:, 5],
        auth3=a3,
        face3=f3,
        true_risk=read(face, "stage3_face_risk_target")[rows],
        train_q90=float(checkpoint["high_risk_cutoff_train_q90"]),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, result in zip(("auth", "face"), results):
        path = args.output_dir / f"selected_tau3_{name}.json"
        result.update(split="Gate-Calib", tau2_auth=tau2a, tau2_face=tau2f)
        path.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(path, result[f"selected_tau3_{name}"])


if __name__ == "__main__":
    main()
