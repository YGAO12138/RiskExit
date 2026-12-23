# Training and evaluation

Start with the [CPU smoke test](../README.md#quick-start). Run all commands in the repository root with the virtual environment activated. The recipes use Bash and Python 3.10 or later. For a GPU run, install a matching PyTorch and torchvision build for your accelerator before installing the other requirements.

The research pipeline trains one full model and three temporary models. Each has a separate attribute-training pass. No pretrained project checkpoints are distributed. The default backbone initialization uses ImageNet weights through timm. For isolated training runs, the multistage and temporary-model entry points accept `--no-pretrained`.

## Prepare the data

Obtain [CelebA-Spoof](https://github.com/ZhangYuanhan-AI/CelebA-Spoof) from its authors and follow their access terms. Set `DATA_ROOT` to the directory containing the image tree and annotations. The default is `data/CelebA-Spoof`.

- Use the intra-dataset train and test annotations under `metas/intra_test/`. The loader also recognizes `train_label.json` and `test_label.json` at the root. If both formats exist, check which one is selected in [the loader](../datasets/celeba_spoof.py).
- Use the rich 44-field labels for attribute training and evaluation. The first 40 entries are the attributes. Field 43 (zero-based) is the authentication label, with 0 for live and 1 for spoof. Verify [the attribute order](../datasets/celeba_spoof_attributes.py) for your copy.
- Keep the original file order. The bounding box cache uses original annotation indices even when training on a subset. Sidecars use the `*_BB.txt` convention and a 224 × 224 reference grid.

```bash
export DATA_ROOT=/path/to/CelebA-Spoof
bash recipes/fit.sh prepare
```

Preparation writes box caches and invalid-row reports under `outputs/bbox_cache/`. The development split and three identity-disjoint folds are saved in `outputs/splits/`. The original study had 445,869 training images, 48,536 development entries (one invalid box) and 67,170 official test images. A new split may differ. Use a fresh output directory or checkout when changing annotations, identities, label order or seed.

## Train the predictors

```bash
bash recipes/fit.sh model
```

The authentication model uses a 224 × 224 face crop and two full-frame resolutions. Stage losses have weights 0.25, 0.25 and 0.50. The recipe selects a checkpoint on development data, freezes the encoder and trains three 40-output attribute heads on genuine faces.

| Output | Contents |
|---|---|
| `outputs/final_b/checkpoints/best_auc.pt` | Authentication weights and stage-specific development thresholds |
| `outputs/face_attribute_heads_B_seed42/checkpoints/best_mean_macro_auc.pt` | Attribute projections and classifiers |
| `outputs/gate_attribute_prior.csv` | One frozen prior per attribute, estimated from development data |

The public prior generator is a [replacement](implementation.md#what-was-reconstructed). It rejects missing labels, empty groups and unusable weights. If this happens, check the full development metrics and the checkpoint before fitting gates. Never fill missing groups with test-set statistics.

## Generate out-of-fold predictions

```bash
for fold in 0 1 2; do
  bash recipes/fit.sh fold "$fold"
done
bash recipes/fit.sh merge
```

For each fold, the model and its attribute heads train on the other two folds. The exporter verifies the checkpoint's training and development indices before reading held-out examples. The three runs can be launched independently. The merger checks identity separation, row coverage and target consistency.

The four feature matrices in `outputs/merged/` contain 182 and 242 authentication features, and 154 and 166 attribute features. The authentication gates select subsets of those columns. Budget disk space for all three per-fold exports, the merged arrays and the model checkpoints. Keep the merged authentication features for evaluation.

## Fit the gates

```bash
bash recipes/gates.sh
```

This recipe shares one 70/15/15 identity split between all gates. Only training rows contribute to normalization. The validation group selects authentication weights by average precision and attribute weights by Spearman correlation. Calibration rows are reserved for the four continuation thresholds.

- The Stage 2 authentication gate takes six state features. At Stage 3, the selected 12-dimensional variant adds six transition features. The training script also evaluates the 6- and 18-dimensional candidates.
- The attribute gates estimate the fraction of wrong bits on genuine faces. The training group's 90th percentile defines high error.
- The calibration procedure targets all observed spoof-to-live errors and 95% of eligible high-attribute-error cases. Ties continue to the next stage. Stage 3 calibration uses only rows deferred by Stage 2. A target measured on calibration rows cannot guarantee test recall.

If a calibration group has no relevant errors, the recipe stops instead of inventing a cutoff. Check the class counts and calibration coverage. Set `GATE_WORKERS` to change the default of zero data-loader subprocesses.

## Evaluate and replay

```bash
bash recipes/evaluate.sh
# Alternatively, run evaluation followed by recorded-route CPU timing.
THREADS=8 bash recipes/evaluate.sh --replay
```

For a machine with restricted shared memory, set `WORKERS=0`. Adjust `BATCH_SIZE` to match the device memory. The optional replay uses batch size one for timing.

The evaluator checks all 19,923 genuine faces and 47,247 attacks. It saves the summary, per-image predictions and route scores in `outputs/official_test/`. The attribute report is under `attributes/` and timing results are under `cpu_replay/`. These output files can expose image-level information. Keep them local.

During evaluation the complete set of per-stage scores is available for comparing policies. During replay a recorded plan decides which rows enter deeper stages. Use the [reported latency scope](../README.md#experiments) when comparing configurations.
