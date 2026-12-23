# RiskExit

[![CPU tests](https://github.com/YGAO12138/RiskExit/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/YGAO12138/RiskExit/actions/workflows/tests.yml)

**Risk-aware early exits for face anti-spoofing and facial attribute prediction**

[Yiwei Gao](https://ygao12138.github.io/) &nbsp; · &nbsp; [Quick start](#quick-start) &nbsp; · &nbsp; [Experiments](#experiments) &nbsp; · &nbsp; [Training guide](docs/training.md) &nbsp; · &nbsp; [Implementation notes](docs/implementation.md)

A face model can be ready to reject a print attack long before it can reliably describe a genuine face. RiskExit uses that asymmetry to decide how much computation to spend on each input.

![RiskExit uses two intermediate decisions, with shared low-resolution context and a full-resolution fallback at Stage 4.](docs/architecture.svg)

At each intermediate stage, one gate estimates whether the live/spoof prediction is wrong. A second gate estimates the fraction of incorrect facial attributes. **A predicted attack needs only the first check to exit. A predicted live face needs both.** Uncertain inputs continue to the next stage.

The backbone is EfficientFormerV2-S0. Three stage heads fuse the face crop with full-frame context. Separate attribute heads read the face features. The complete model has **3.53M parameters** including the final attribute head.

## Quick start

Run a CPU example with random weights and synthetic inputs. It checks the routed computation against a full forward pass. No photographs, credentials, or pretrained weights are required.

```bash
git clone https://github.com/YGAO12138/RiskExit.git
cd RiskExit
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.demo
```

The demo prints the number of samples that exit at each stage. It uses batch medians to exercise different routes. Real experiments use thresholds fitted on a separate calibration set.

```bash
python -m unittest discover -s tests -v
```

## Experiments

The tables report the original research runs. The public implementation combines recovered experiment scripts with documented replacements for missing components. **The original checkpoints and dataset are not included.** The checks in this repository use synthetic data. See [implementation notes](docs/implementation.md) for the scope of verification.

### CelebA-Spoof · official intra-dataset test

The test set contains 19,923 genuine images and 47,247 attacks. Each system uses its own development thresholds. Classification error is measured on all 67,170 images.

| System | Accuracy ↑ | APCER ↓ | BPCER ↓ | ACER ↓ | Attribute bit accuracy ↑ | Macro-F1 ↑ |
|:--|--:|--:|--:|--:|--:|--:|
| Fixed-depth multitask baseline | 88.96% | 15.65% | 0.10% | 7.88% | 65.22% | 0.3561 |
| **RiskExit** | **90.94%** | **12.84%** | 0.10% | **6.47%** | **74.18%** | **0.4566** |

APCER is the fraction of attacks accepted as live. BPCER is the fraction of genuine faces rejected. ACER averages the two. Attribute accuracy covers all 796,920 binary labels on genuine images, including rejected faces. The two systems have different heads, so the comparison does not isolate the effect of routing.

### CPU latency · recorded route replay

| Execution path | Mean per image | 95th percentile |
|:--|--:|--:|
| Always run to Stage 4 | 22.23 ms | **23.41 ms** |
| RiskExit with gate computation | **13.64 ms** | 24.87 ms |

Mean latency fell **38.6%**. The 95th percentile rose **1.46 ms**. These timings used an Intel Xeon Gold 6330, eight threads, FP32 and batch size one. Synthetic tensors followed routes recorded on the official test set. The timer excludes image I/O, preprocessing, online route construction, the final Stage 4 attribute head and output assembly.

## Run the research pipeline

1. [Prepare CelebA-Spoof and train the model](docs/training.md#train-the-predictors). Train the three authentication heads, freeze the backbone and fit the attribute heads on genuine faces.
2. [Build out-of-fold supervision](docs/training.md#generate-out-of-fold-predictions). Hold out identities in three folds so the gates learn from errors on unseen people.
3. [Fit and calibrate the gates](docs/training.md#fit-the-gates). Learn from one subject group, select checkpoints on another and calibrate thresholds on the third.
4. [Evaluate and replay](docs/training.md#evaluate-and-replay). Score the official test set and measure the cost of the recorded routing plan separately.

## Related work

- [CelebA-Spoof](https://github.com/ZhangYuanhan-AI/CelebA-Spoof) provides the dataset, annotations and official protocols.
- [EfficientFormerV2](https://github.com/snap-research/EfficientFormer) provides the backbone architecture, instantiated through [timm](https://github.com/huggingface/pytorch-image-models).
- [Dynamic Perceiver](https://github.com/LeapLabTHU/Dynamic_Perceiver) is a reference for evaluating dynamic inference.

RiskExit is a research implementation. The reported error rates apply to the specified dataset and operating points. The repository contains no trained biometric system or subject records.
