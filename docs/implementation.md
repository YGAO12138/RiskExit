# Implementation notes

This release consolidates the research code for the public CelebA-Spoof experiments. The final server directory and original model artifacts were unavailable for comparison. It is possible to train new models with these recipes. The release has not been shown to regenerate the original checkpoints or reproduce the reported numbers.

## What the gates learn

The authentication state consists of the spoof probability, its logit, normalized binary entropy, signed and absolute distances from the development threshold, and the stage prediction. The Stage 3 transition adds the probability and logit changes, their absolute values, the entropy change and a prediction-flip indicator. The target is whether the stage prediction is wrong.

An attribute head projects the stage face features into 128 dimensions and predicts 40 binary attributes. Its gate combines this projection with uncertainty summaries and development-set priors. Only genuine faces have an attribute error target. A low authentication risk can therefore end an attack prediction immediately. An accepted face must also meet the attribute threshold. See the [exit policy](../scripts/eval_dynamic_official_test.py) and [routing tests](../tests/test_evaluation.py).

## Research code retained

| Component | Source in this release |
|---|---|
| Face-only baseline and context controls | [Baseline](../scripts/train.py), [shuffled context](../scripts/evaluate_face_shuffled_context.py), [masked context](../scripts/evaluate_face_masked_context.py) |
| Multistage predictor | [Model](../models/auth_multistage_context.py), [training](../scripts/train_multistage_context.py), [temporary predictor](../scripts/train_oof_temporary_b.py) |
| Attribute fitting | [Frozen-backbone training](../scripts/train_face_attribute_heads.py) |
| Subject partition and feature assembly | [Fold assignment](../scripts/make_formal_oof_folds.py), [authentication](../scripts/build_oof_auth_features.py), [attributes](../scripts/build_oof_face_features.py), [merge](../scripts/merge_oof_gate_dataset.py) |
| Risk estimation | [Authentication gate](../models/auth_risk_gate.py), [Stage 2 training](../scripts/train_formal_g2_auth_gate.py), [Stage 3 variants](../scripts/train_g3_auth_candidates.py), [attribute training](../scripts/train_formal_g2_face_gate.py) |
| Calibration and evaluation | [Authentication calibration](../scripts/calibrate_tau2_auth.py), [attribute calibration](../scripts/calibrate_tau2_face.py), [official test](../scripts/eval_dynamic_official_test.py), [attribute metrics](../scripts/evaluate_attribute_predictions.py) |
| CPU benchmarks | [Routed backbone](../scripts/benchmark_true_dynamic_latency_cpu.py), [full controller](../scripts/benchmark_dynamic_full_cpu.py) |

These files include formatting, portable paths, checkpoint and interface fixes. The lead experimental version takes precedence over redundant versions. Old experiment fingerprints are optional. Current runs validate alignment and recompute error counts from the predictions. The face-only baseline has its own data adapter. The context controls need separately trained crop-plus-context weights and are outside the main recipe.

## What was reconstructed

- **Model interfaces.** The [attribute dataset](../datasets/celeba_spoof_attributes.py), [attribute heads](../models/face_attribute_heads.py) and [attribute risk gate](../models/face_risk_gate.py) follow the recovered training and inference interfaces. Matching shapes and parameter counts alone cannot establish equivalence to historical weights.
- **Training and export.** The [multistage trainer](../engine/trainer_multistage_context.py) and [evaluator](../engine/evaluator_multistage_context.py) implement the stage losses and metrics used by the recovered entry points. New helpers prepare splits, fit fold-specific attribute heads, export held-out predictions and connect the feature builders to the gate trainers.
- **Attribute prior.** The historical prior table and its exact generator are unavailable. The [public estimator](../scripts/build_dev_prior.py) takes the best development AUC for each attribute. It marks values below 0.75 as persistently hard. Otherwise it uses the earliest stage within 0.01 of the best AUC. Agreement over three cutoffs and three tolerances measures how sensitive each assignment is. This heuristic can change the gate features and exit distribution.
- **Stage 3.** The attribute training code now accepts `--stage 3`. The [conditional calibration helper](../scripts/calibrate_stage3.py) applies the Stage 2 procedure to deferred examples. The original Stage 3 calibration program was unavailable.
- **Integration.** The CPU demo, recipes and tests were added for this release. The evaluator now passes genuine-face predictions directly to the attribute scorer. No images, identity lists, weights or private evaluation files are distributed.

## Verification boundaries

Local checks used synthetic images, labels, features and randomly initialized weights. They exercised one-epoch model training, attribute training, fold export, three-fold merging, gate fitting, conditional calibration, attribute scoring and staged CPU execution in separate fixtures. The tests cover identity overlap, label alignment, threshold equality and numerical agreement between the dense model and CPU replay. No full dataset run or on-device deployment was performed for this release.
