<div align="center">

# How Universal Are ImageNet Failure Modes?

### A Cross-Architectural Audit of 12 Vision Models on Five Distribution Shifts

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Report](https://img.shields.io/badge/📄_full_report-PDF-red.svg)](report.pdf)
[![Last Commit](https://img.shields.io/github/last-commit/CodeNinjaSarthak/imagenet-failure-universality)](https://github.com/CodeNinjaSarthak/imagenet-failure-universality/commits/main)

**[📄 Read the full technical report](report.pdf)** · **[📊 View the figures](figures/)** · **[💻 See the code](src/)**

</div>

---

## TL;DR

> **7.10%** of ImageNet validation images are misclassified by every one of 12 diverse vision architectures simultaneously. A permutation null rejects chance at *p* < 10⁻⁴. Under ImageNet-C corruption at severity 5, this universal-failure rate climbs monotonically to **35.9%**.

<div align="center">
  <img src="figures/fig9_wrongness_histogram.png" alt="Sample-level universal failure on clean ImageNet" width="600"/>
</div>

This project audits twelve off-the-shelf ImageNet-pretrained vision models — ResNet, ConvNeXt, EfficientNet, ViT, Swin, MaxViT, and a SWAG-pretrained ViT — across five distribution-shift settings. Beyond aggregate top-1 accuracy, I measure per-image agreement on errors, calibration, and selective-prediction quality, surfacing patterns that aggregate metrics obscure.

---

## 🔬 Pipeline

```mermaid
flowchart TD
    A["<b>5 distribution-shift datasets</b><br/>ImageNet val · ImageNet-V2 · ImageNet-A<br/>ImageNet-R · ImageNet-C (15 corruptions × 5 sev)"]
    B["<b>12 ImageNet-pretrained models</b><br/>ResNet-50 V1/V2 · ResNet-101 · ConvNeXt T/S<br/>EfficientNet B0/B4 · ViT-B · ViT-L · ViT-B SWAG<br/>Swin-T · MaxViT-T"]
    C["<b>Per-model, per-dataset arrays</b><br/>per-class accuracy<br/>per-sample correctness<br/>per-sample confidence"]
    D["<b>Cross-model analysis</b><br/>Sample-level universality + perm null<br/>Class-level universality under shift<br/>Selective prediction · AURC<br/>Calibration · ECE"]
    E["<b>report.pdf + 13 figures</b>"]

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
| 1 | **Sample-level failure universality** on clean ImageNet — a specific subset of validation images defeats every architecture | **7.10%** (3,551 images) |
| 2 | **Universality grows monotonically with corruption severity** across all 12 ImageNet-C corruption types tested | **35.9%** at severity 5 |
| 3 | **Sample- and class-level universality dissociate** — class-level falls as sample-level rises | **23 → 5** classes |
| 4 | **Confidence collapses on ImageNet-A** — only the SWAG ViT-B retains a usable selective-prediction signal | **AURC 0.46** vs. 0.87–0.99 |

**1. Sample-level failure universality on clean ImageNet.**
The wrongness-count distribution is bimodal — most images are classified correctly by all 12 models or wrongly by all of them, with a sparse middle. Mean pairwise error-set Jaccard similarity: **0.57** across the 66 model pairs.

**2. Universality grows monotonically with corruption severity.**
On ImageNet-C, the universal-failure fraction climbs from 7.1% (clean) → 12.3% (severity 1) → 20.5% (severity 3) → **35.9%** (severity 5), averaged across 12 corruption types. Every corruption type confirms the trend.

**3. Sample- and class-level universality dissociate.**
Classes appearing in every model's bottom-50 fall from 23 (clean) → 5.1 (severity 5) — *opposite* the sample-level direction. Hardness becomes **less concentrated by class but more concentrated by image** as corruption increases.

**4. Off-the-shelf confidence is shift-specific.**
On ImageNet-A, three of four contrast models can't improve their error rate by abstaining (AURC 0.87–0.99). The SWAG-pretrained ViT-B is the lone exception (AURC 0.46) — but on synthetic ImageNet-C noise, SWAG's robustness *vanishes* (top-1 35% vs. 58% for the supervised ViT-B). **Pretraining transfers to natural shifts, not to all shifts.**

---

## 📁 Repository structure

```
imagenet-failure-universality/
├── 📄 report.pdf                       Full technical report (8 pages)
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
│   ├── metrics.py                      ECE, Gini, AURC, per-class stats
│   └── wnid_mapping.py                 WNID → ImageNet class-index mapping
│
├── 🔬 analysis/                        Standalone analysis scripts
│   ├── parse_data.py                   Load saved per-class / per-sample arrays
│   ├── universality_analysis.py        Universal failure + permutation null
│   ├── generate_baseline_figures.py    Regenerate fig1–fig8
│   ├── generate_extra_figures.py       Regenerate fig9–fig11
│   └── integrate_imagenet_c.py         Integrate ImageNet-C results
│
├── 📊 data/                            Processed results (small, in-repo)
│   ├── parsed.npz                      All per-class / per-sample arrays
│   ├── c_leaderboard.csv               ImageNet-C mCE table
│   └── ...
│
└── 🖼️ figures/                          All 13 figure PDFs from the report
```

---

## 🚀 Quick start

The figures and headline findings can be reproduced from `data/` **without re-running models**:

```bash
git clone https://github.com/CodeNinjaSarthak/imagenet-failure-universality.git
cd imagenet-failure-universality
pip install -r requirements.txt

python analysis/universality_analysis.py     # prints all headline numbers
python analysis/generate_extra_figures.py    # regenerates fig9–fig11
```

To re-run model evaluation from scratch (requires GPU, several hours):

```bash
export IMAGENET_DATA_ROOT=/path/to/your/imagenet/datasets
export IMAGENET_RESULTS_ROOT=/path/to/save/results
jupyter notebook notebooks/01_evaluate_baseline.ipynb
# repeat for 02, 03, 04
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

If you find this work useful, please cite:

```bibtex
@misc{chauhan2026universality,
  title  = {How Universal Are ImageNet Failure Modes? A Cross-Architectural Audit of 12 Vision Models on Five Distribution Shifts},
  author = {Chauhan, Sarthak},
  year   = {2026},
  howpublished = {\url{https://github.com/CodeNinjaSarthak/imagenet-failure-universality}},
}
```

---

## 🙏 Acknowledgments

Built on [PyTorch](https://pytorch.org) and [torchvision](https://github.com/pytorch/vision). Model evaluation performed on [your compute setup]. This report and codebase were prepared with writing assistance from a large-language-model coding assistant; all numerical results, figures, and citations were independently verified by the author.

---

<div align="center">

**[⬆ Back to top](#how-universal-are-imagenet-failure-modes)**

📄 [Report](report.pdf) · 📊 [Figures](figures/) · 💻 [Code](src/) · 📓 [Notebooks](notebooks/)

</div>