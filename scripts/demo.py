"""Offline smoke test for RiskExit. Run from the repo root with python -m scripts.demo."""

import argparse

import numpy as np
import torch

from models.auth_multistage_context import MultiStageContextAuthModel
from models.auth_risk_gate import AuthRiskGate
from models.face_attribute_heads import FaceAttributeHead
from models.face_risk_gate import FaceRiskGate
from scripts import benchmark_dynamic_full_cpu as full
from scripts import benchmark_true_dynamic_latency_cpu as core
from scripts.eval_dynamic_official_test import choose_exit_stage


def synthetic_prior():
    # Four disjoint groups and two nonempty stability cohorts.
    indices = torch.arange(40)
    return {
        "group_masks": {
            name: indices % 4 == i for i, name in enumerate(full.GROUP_ORDER)
        },
        "stable_mask": indices < 20,
        "boundary_mask": indices >= 20,
        "deep_weight": torch.linspace(0.5, 1.5, 40),
        "s4_value_weight": torch.linspace(1.5, 0.5, 40),
    }


@torch.inference_mode()
def run_demo(seed: int = 42) -> np.ndarray:
    """Score a synthetic batch, then replay its routes with real stage skipping."""
    torch.manual_seed(seed)
    model = MultiStageContextAuthModel("efficientformerv2_s0", pretrained=False).eval()
    inputs = {
        "face": torch.randn(8, 3, 224, 224),
        "context_low": torch.randn(8, 3, 112, 112),
        "context_high": torch.randn(8, 3, 224, 224),
    }
    output = model(**inputs)
    prior = synthetic_prior()
    head2 = FaceAttributeHead(model.stage2_dim, 128, 40, 0).eval()
    head3 = FaceAttributeHead(model.stage3_dim, 128, 40, 0).eval()
    emb2, logits2 = head2(output["stage2_face_feature"])
    emb3, logits3 = head3(output["stage3_face_feature"])
    face2, _ = full.build_x2_face(embedding2=emb2, logits2=logits2, prior=prior)
    face3 = full.build_x3_face(
        embedding3=emb3, logits2=logits2, logits3=logits3, prior=prior
    )

    state2 = full.build_auth_state(logit=output["stage2_logit"], threshold=0.5)
    state3 = full.build_auth_state(logit=output["stage3_logit"], threshold=0.5)
    transition = full.build_auth_transition(state2=state2, state3=state3)
    features = {
        "2_auth": state2,
        "3_auth": torch.cat([state3, transition], dim=1),
        "2_face": face2,
        "3_face": face3,
    }
    risks, cutoffs, gates = {}, {}, {}
    for key, x in features.items():
        gate_type = AuthRiskGate if key.endswith("auth") else FaceRiskGate
        width = x.shape[1]
        gate = gate_type(input_dim=width).eval()
        gates["g" + key] = gate
        gates[f"g{key}_mean"] = torch.zeros(width)
        gates[f"g{key}_std"] = torch.ones(width)
        scores = torch.sigmoid(gate(x)).numpy()
        risks["r" + key] = scores
        # Exercise branching with untrained weights. Real runs use frozen cutoffs.
        cutoffs["tau" + key] = float(np.median(scores))

    pred2, pred3 = state2[:, 5].numpy(), state3[:, 5].numpy()
    routes = choose_exit_stage(pred2=pred2, pred3=pred3, **risks, **cutoffs)
    check2 = (risks["r2_auth"] < cutoffs["tau2_auth"]) & (pred2 == 0)
    check3 = (routes >= 3) & (risks["r3_auth"] < cutoffs["tau3_auth"]) & (pred3 == 0)
    replay = np.stack((routes, check2, check3), axis=1)[None, ...]
    (plan,) = full.prepare_full_plans(replay=replay, device="cpu")
    args = dict(model=model, backbone_inner=model.backbone.model, plan=plan, **inputs)

    # The replay kernel sums every computed logit, including intermediate stages.
    expected = sum(output[f"stage{s}_logit"][routes >= s].sum() for s in (2, 3, 4))
    torch.testing.assert_close(
        core.true_dynamic_core_forward(**args), expected, rtol=1e-4, atol=1e-5
    )
    result = full.true_dynamic_full_forward(
        **args,
        **gates,
        **cutoffs,
        threshold2=0.5,
        threshold3=0.5,
        attribute2=head2,
        attribute3=head3,
        prior=prior,
    )
    if not torch.isfinite(result):
        raise RuntimeError("Non-finite controller output.")
    return routes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(
        "Offline demo: random weights and inputs, toy priors and batch-median risk cutoffs."
    )
    print(
        "These counts illustrate routing only. They do not measure accuracy or speed."
    )
    routes = run_demo(seed=args.seed)
    print("Risk gates: 6 / 12 auth features, 154 / 166 attribute features")
    print("Exits: " + ", ".join(f"S{s} = {(routes == s).sum()}" for s in (2, 3, 4)))
    print(
        "CPU replay passed: staged logits agree with the reference and gate outputs are finite."
    )


if __name__ == "__main__":
    main()
