<div align="center">

# When Models Fail Together: Measuring Cross-Model Failure Universality in Image Classification

### An Empirical Audit of 12 Vision Models Across Five Distribution Shifts

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**[📊 View the figures](figures/)** · **[💻 See the code](src/)**

*Anonymous submission — WACV 2027 Datasets Track (Paper #3761)*

</div>

---

## TL;DR

> **7.10%** of ImageNet validation images are misclassified by every one of 12 diverse vision architectures simultaneously. Under ImageNet-C corruption at severity 5, this universal-failure rate climbs to **35.9%** — while the number of universally-hard semantic classes *falls* from 23 to 5.08 over the same conditions.

<div align="center">
  <img src="figures/imagenet_observed_vs_independence_null.png" alt="Clean ImageNet universal failures vs. independence null" width="600"/>
</div>

This project audits twelve off-the-shelf ImageNet-pretrained vision models — ResNet, ConvNeXt, EfficientNet, ViT, Swin, MaxViT, and a SWAG-pretrained ViT — across five distribution-shift settings. Beyond aggregate top-1 accuracy, we measure per-image agreement on errors, calibration, and selective-prediction quality, surfacing patterns that aggregate metrics obscure.

---

## 🔬 Pipeline

```mermaid
flowchart TD
    A["<b>5 distribution-shift datasets</b><br/>ImageNet val · ImageNet-V2 · ImageNet-A<br/>ImageNet-R · ImageNet-C (15 corruptions × 5 sev)"]
    B["<b>12 ImageNet-pretrained models</b><br/>ResNet-50 V1/V2 · ResNet-101 · ConvNeXt T/S<br/>EfficientNet B0/B4 · ViT-B · ViT-L · ViT-B SWAG<br/>Swin-T · MaxViT-T"]
    C["<b>Per-model, per-dataset arrays</b><br/>per-class accuracy<br/>per-sample correctness<br/>per-sample confidence"]
    D["<b>Cross-model analysis</b><br/>Sample-level universality + independence null<br/>Class-level universality under shift<br/>Selective prediction · AURC<br/>Calibration · ECE"]

    A ==> C
    B ==> D
    C ==> E
    D ==> E

    style E fill:#2d3748,color:#fff,stroke:#1a202c,stroke-width:2px
```

---

## 🎯 Headline findings

| # | Finding | Key number |
|---|---------|------------|
| 1 | **Sample-level failure universality** on clean ImageNet — a specific subset of validation images defeats every architecture | **7.102%** (3,551 images) |
| 2 | **Universality grows monotonically with corruption severity**, pooled across matched blur/digital/weather conditions | **35.90%** at severity 5 |
| 3 | **Sample- and class-level universality dissociate** — class-level falls as sample-level rises | **23 → 5.08** classes |
| 4 | **Observed overlap vastly exceeds an independence null** built from marginal error rates alone | enrichment **2.67×10⁷** |

**1. Sample-level failure universality on clean ImageNet.**
The wrongness-count distribution is bimodal — most images are classified correctly by all 12 models or wrongly by all of them, with a sparse middle region.

**2. Universality grows monotonically with corruption severity.**
Pooled across matched blur, digital, and weather ImageNet-C conditions, the universal-failure fraction climbs from 7.10% (clean) → 12.32% (severity 1) → 20.51% (severity 3) → **35.90%** (severity 5).

**3. Sample- and class-level universality dissociate.**
Classes appearing in every model's bottom-50 fall from 23 (clean) → 5.08 (severity 5) — *opposite* the sample-level direction. Hardness becomes less concentrated by class but more concentrated by image as corruption increases.

**4. Marginal error rates alone cannot explain the overlap.**
On clean ImageNet, an independence null predicts an expected universal-failure rate of 2.66×10⁻⁹ against an observed 7.102% — an enrichment of 2.67×10⁷. The same qualitative excess holds across matched ImageNet-C conditions.

---

## 📁 Repository structure

```
imagenet-failure-universality/
├── 📋 README.md                        (you are here)
├── 📃 LICENSE                          MIT
├── 📦 requirements.txt
│
├── 📓 notebooks/                       One per dataset, runnable end-to-end
│   ├── 01_evaluate_baseline.ipynb
│   ├── 02_evaluate_imagenet_a.ipynb
│   ├── 03_evaluate_imagenet_r.ipynb
│   └── 04_evaluate_imagenet_c.ipynb
│
├── 🐍 src/                             Shared utilities imported by notebooks
│   ├── models.py                       Model loading + transforms
│   ├── metrics.py                       ECE, Gini, AURC, per-class stats
│   ├── universality.py                 Cross-model failure-universality metrics (reusable, numpy-only)
│   └── wnid_mapping.py                 WNID → ImageNet class-index mapping
│
├── 🧪 examples/
│   └── quickstart.py                   Synthetic-data walkthrough of src/universality.py
│
├── ✅ tests/
│   └── test_universality.py            Unit tests for src/universality.py
│
├── 🔬 analysis/                        Standalone analysis scripts
│   ├── parse_data.py                   Load saved per-class / per-sample arrays
│   ├── universality_analysis.py        Universal failure + permutation null
│   ├── independence_null_validation.py Reproduces the paper's universal-failure numbers from data/parsed.npz
│   ├── generate_baseline_figures.py    Regenerate main-text figures
│   ├── generate_extra_figures.py       Regenerate supplementary figures
│   └── integrate_imagenet_c.py         Integrate ImageNet-C results
│
├── 📊 data/                            Processed results (small, in-repo)
│   ├── parsed.npz                      All per-class / per-sample arrays
│   ├── c_leaderboard.csv               ImageNet-C mCE table
│   └── ...
│
└── 🖼️ figures/                          All figure PDFs
```

---

## 🚀 Quick start

The figures and headline findings can be reproduced from `data/` **without re-running models**:

```bash
git clone <ANONYMIZED_REPO_URL>
cd imagenet-failure-universality
pip install -r requirements.txt

python analysis/universality_analysis.py     # prints all headline numbers
python analysis/generate_extra_figures.py    # regenerates supplementary figures
```

To re-run model evaluation from scratch (requires GPU, several hours):

```bash
export IMAGENET_DATA_ROOT=/path/to/your/imagenet/datasets
export IMAGENET_RESULTS_ROOT=/path/to/save/results
jupyter notebook notebooks/01_evaluate_baseline.ipynb
# repeat for 02, 03, 04
```

---

## 🧰 Universality Toolkit (`src/universality.py`)

Reusable, numpy-only functions for measuring **cross-model failure
universality**: given M classifiers evaluated on the same N samples, how
often do all M fail on the same sample, and how does that compare to what
independent errors would predict. These are the functions used to compute
this project's core numbers above, and are not tied to this project's specific
models or data files — they take a plain correctness matrix as input, so
the same code can audit any other model suite or benchmark.

### Input convention: the correctness matrix

Every function takes (or is derived from) a **correctness matrix** `C` of
shape `(M, N)`:
- `M` = number of models, `N` = number of samples.
- `C[m, i] = 1` if model `m` predicted sample `i` correctly, `0` otherwise.
- **1 = correct, 0 = incorrect.** This is easy to get backwards — if your
  metrics come out inverted (e.g. suspiciously high universal-failure
  rates), check this first.
- Any numeric dtype with values in `{0, 1}` works (`uint8`, `bool`, `float`, etc).

Some functions instead take a **per-class accuracy array**, shape `(C,)`,
one float per class — see the table below.

### Function → paper equation

| Function | Computes | Paper eq. |
|---|---|---|
| `wrongness_distribution(C)` | Histogram of how many models fail per sample | eq. 6 |
| `universal_failure_rate(C)` | Fraction of samples all M models fail | eq. 5, 7 |
| `marginal_error_rates(C)` | Per-model error rate `p_m` | eq. 10 |
| `independence_null(error_rates)` | Expected universal-failure rate if errors were independent | eq. 11 |
| `enrichment_ratio(observed, null)` | `observed / null` | eq. 12 |
| `pairwise_kappa(C)` | Cohen's kappa between every pair of models | — |
| `class_bottom_k(per_class_acc, k)` | A model's K lowest-accuracy classes | eq. 9, `B_m^(K)` |
| `class_universality(per_model_class_acc, k)` | Classes in *every* model's bottom-K | eq. 9, `B_univ^(K)` |

### Quickstart (synthetic data)

```python
import numpy as np
from src.universality import universal_failure_rate, independence_null, enrichment_ratio, wrongness_distribution

# toy example: 3 models, 10 samples, 1 = correct, 0 = incorrect
correctness = np.array([
    [1, 1, 0, 1, 1, 0, 1, 1, 1, 0],
    [1, 0, 0, 1, 1, 1, 1, 0, 1, 0],
    [0, 1, 0, 1, 1, 1, 0, 1, 1, 0],
])

rate = universal_failure_rate(correctness)
assert abs(rate - 0.2) < 1e-9  # samples 2 and 9 fail all 3 models
print("universal-failure rate:", rate)
```

Run the full version, which also covers the independence null,
enrichment ratio, pairwise kappa, and class-level universality, with:

```bash
python examples/quickstart.py
```

### Reproducing this project's own numbers

To rebuild the correctness matrix from this project's own experiment data
and reproduce the reported 7.102% universal-failure rate, see
`analysis/independence_null_validation.py` — it loads `data/parsed.npz`,
stacks the twelve `psc__<model>` correctness vectors into a `(12, 50000)`
matrix, and runs the same functions documented above.

### Tests

```bash
pip install pytest
pytest tests/test_universality.py
```

---

## 📚 Datasets

Raw images are not redistributed. Download from the original sources:

| Dataset | Source | Size |
|---|---|---|
| ImageNet | [image-net.org](https://www.image-net.org) | 50K val · 1000 cls |
| ImageNet-V2 | [modestyachts/ImageNetV2](https://github.com/modestyachts/ImageNetV2) | 10K · 1000 cls |
| ImageNet-A | [hendrycks/natural-adv-examples](https://github.com/hendrycks/natural-adv-examples) | 7.5K · 200 cls |
| ImageNet-R | [hendrycks/imagenet-r](https://github.com/hendrycks/imagenet-r) | 30K · 200 cls |
| ImageNet-C | [zenodo.org/record/2235448](https://zenodo.org/record/2235448) | 15 corr × 5 sev |

---

## 🧠 Models

All twelve models load from `torchvision` pretrained weights. See [`src/models.py`](src/models.py) for exact checkpoint identifiers.

Three deliberate contrast pairs separate architecture from training-recipe and pretraining effects:

| Contrast | What it isolates |
|---|---|
| **ResNet-50 V1 vs. V2** | Training recipe (label smoothing + RandAugment in V2) |
| **EfficientNet-B0 vs. B4** | Model scale |
| **ViT-B/16 supervised vs. SWAG** | Weakly-supervised pretraining (Instagram hashtags) |

---

## 📖 Citation

This work is under double-blind review. A full citation will be provided upon acceptance. In the interim, please reference:

```bibtex
@misc{anonymous2026universality,
  title        = {When Models Fail Together: Measuring Cross-Model Failure Universality in Image Classification},
  author       = {Anonymous},
  year         = {2026},
  howuploaded  = {WACV 2027 Datasets Track submission, Paper \#3761},
  note         = {Code available at <ANONYMIZED_REPO_URL>}
}
```

---

## 🙏 Acknowledgments

Built on [PyTorch](https://pytorch.org) and [torchvision](https://github.com/pytorch/vision). This codebase were prepared with writing assistance from a large-language-model coding assistant; all numerical results, figures, and citations were independently verified.

---

<div align="center">

**[⬆ Back to top](#when-models-fail-together-measuring-cross-model-failure-universality-in-image-classification)**

 📊 [Figures](figures/) · 💻 [Code](src/) · 📓 [Notebooks](notebooks/) · 🧰 [Toolkit](#-universality-toolkit-srcuniversalitypy)

</div>