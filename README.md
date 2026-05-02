# How Universal Are ImageNet Failure Modes?

A cross-architectural audit of 12 ImageNet-pretrained vision models on five distribution-shift datasets.

📄 **[Read the full report (PDF)](report.pdf)**

---

## TL;DR

> 7.10% of ImageNet validation images are misclassified by every one of 12 diverse vision architectures simultaneously — a permutation null rejects the chance hypothesis at *p* < 10⁻⁴. Under ImageNet-C corruption at severity 5, this universal-failure rate grows monotonically to 35.9%.

![Sample-level universal failure on clean ImageNet](figures/fig9_wrongness_histogram.png)

This project audits twelve off-the-shelf ImageNet-pretrained vision models — including ResNet, ConvNeXt, EfficientNet, ViT, Swin, MaxViT, and a SWAG-pretrained ViT — on five distribution-shift settings: clean ImageNet, ImageNet-V2, ImageNet-A, ImageNet-R, and ImageNet-C. Beyond aggregate top-1 accuracy, I measure per-image agreement on errors, calibration, and selective-prediction quality, and find several patterns that aggregate metrics obscure.

## Pipeline

```mermaid
flowchart TB
    subgraph Inputs["5 distribution-shift datasets"]
        direction LR
        D1[ImageNet val<br/>50K · 1000 cls]
        D2[ImageNet-V2<br/>10K · 1000 cls]
        D3[ImageNet-A<br/>7.5K · 200 cls]
        D4[ImageNet-R<br/>30K · 200 cls]
        D5[ImageNet-C<br/>15 corruptions × 5 sev]
    end

    subgraph Backbones["12 ImageNet-pretrained models"]
        direction LR
        M1[ResNet-50 V1/V2<br/>ResNet-101]
        M2[ConvNeXt T/S]
        M3[EfficientNet B0/B4]
        M4[ViT-B · ViT-L<br/>ViT-B SWAG]
        M5[Swin-T · MaxViT-T]
    end

    subgraph Recorded["Per-model, per-dataset arrays"]
        direction LR
        E1[per-class accuracy]
        E2[per-sample correctness]
        E3[per-sample confidence]
    end

    subgraph Analyses["Cross-model analysis"]
        direction LR
        A1[Sample-level<br/>universality + perm null]
        A2[Class-level<br/>universality under shift]
        A3[Selective prediction<br/>AURC · coverage-risk]
        A4[Calibration<br/>ECE · reliability]
    end

    Inputs ==> Backbones
    Backbones ==> Recorded
    Recorded ==> Analyses
    Analyses ==> Output[report.pdf<br/>+ 13 figures]

    style Output fill:#2d3748,color:#fff,stroke:#1a202c,stroke-width:2px
```

## Headline findings

**1. Sample-level failure universality on clean ImageNet.**
A specific 7.10% of the validation set (3,551 images) is misclassified by every one of 12 architecturally distinct models. The wrongness-count distribution is bimodal — most images are classified correctly by all models or wrongly by all of them, with a sparse middle. Mean pairwise error-set Jaccard similarity is 0.57 across the 66 model pairs.

**2. Universality grows monotonically with corruption severity.**
On ImageNet-C, the universal-failure fraction climbs from 7.1% (clean) to 12.3% (severity 1) to 20.5% (severity 3) to 35.9% (severity 5), averaged across 12 corruption types where ≥7 models have data. Every corruption type confirms the trend.

**3. Sample- and class-level universality dissociate.**
The number of classes appearing in every model's bottom-50 falls from 23 (clean) to 5.1 (severity 5) — opposite the sample-level direction. Hardness becomes *less* concentrated by class but *more* concentrated by image as corruption increases.

**4. Off-the-shelf confidence is shift-specific.**
On ImageNet-A, three of four contrast models cannot improve their error rate by abstaining (AURC 0.87–0.99). The SWAG-pretrained ViT-B is the lone exception (AURC 0.46) — but on synthetic ImageNet-C noise, SWAG's robustness *vanishes* (top-1 35% vs. 58% for the supervised ViT-B). Pretraining transfers to natural shifts, not to all shifts.

## Repository structure

```
imagenet-failure-universality/
├── README.md                        ← you are here
├── report.pdf                       ← full technical report (8 pages)
├── requirements.txt
├── LICENSE
│
├── notebooks/                       ← one per dataset, runnable end-to-end
│   ├── 01_evaluate_baseline.ipynb
│   ├── 02_evaluate_imagenet_a.ipynb
│   ├── 03_evaluate_imagenet_r.ipynb
│   └── 04_evaluate_imagenet_c.ipynb
│
├── src/                             ← shared utilities imported by notebooks
│   ├── models.py                    ← model loading + transforms
│   ├── metrics.py                   ← ECE, Gini, AURC, per-class stats
│   └── wnid_mapping.py              ← WNID → ImageNet class-index mapping
│
├── analysis/                        ← standalone analysis scripts
│   ├── parse_data.py                ← load saved per-class / per-sample arrays
│   ├── universality_analysis.py     ← universal failure + permutation null
│   ├── generate_baseline_figures.py ← regenerate fig1–fig8
│   ├── generate_extra_figures.py    ← regenerate fig9–fig11
│   └── integrate_imagenet_c.py      ← integrate ImageNet-C results
│
├── data/                            ← processed results (small, in-repo)
│   ├── parsed.npz                   ← all per-class / per-sample arrays
│   ├── c_leaderboard.csv            ← ImageNet-C mCE table
│   ├── c_wrongness.csv              ← universal-failure fractions
│   └── ...
│
└── figures/                         ← all 13 figure PDFs from the report
```

## Reproducing the analysis

The figures and headline findings can be reproduced from the saved arrays in `data/` without re-running models:

```bash
git clone https://github.com/[your-username]/imagenet-failure-universality.git
cd imagenet-failure-universality
pip install -r requirements.txt
python analysis/universality_analysis.py    # prints all headline numbers
python analysis/generate_extra_figures.py   # regenerates fig9–fig11
```

To re-run model evaluation from scratch (requires GPU, several hours):

```bash
export IMAGENET_DATA_ROOT=/path/to/your/imagenet/datasets
export IMAGENET_RESULTS_ROOT=/path/to/save/results
jupyter notebook notebooks/01_evaluate_baseline.ipynb
# ...repeat for 02, 03, 04
```

## Datasets

The raw images are not redistributed. Download from the original sources:

| Dataset | Source |
|---|---|
| ImageNet | https://www.image-net.org |
| ImageNet-V2 | https://github.com/modestyachts/ImageNetV2 |
| ImageNet-A | https://github.com/hendrycks/natural-adv-examples |
| ImageNet-R | https://github.com/hendrycks/imagenet-r |
| ImageNet-C | https://zenodo.org/record/2235448 |

## Models

All twelve models are loaded from torchvision pretrained weights. See `src/models.py` for the exact checkpoint identifiers. Three deliberate contrast pairs let me separate architecture from training-recipe and pretraining effects:

- **ResNet-50 V1 vs. V2** — same architecture, recipe ablation (label smoothing + RandAugment in V2)
- **EfficientNet-B0 vs. B4** — scale ablation
- **ViT-B/16 supervised vs. ViT-B/16 SWAG** — same architecture, weakly-supervised pretraining ablation

## Acknowledgments

Built on PyTorch and torchvision. Computations performed on [your compute setup]. This report and codebase were prepared with writing assistance from a large-language-model coding assistant; all numerical results, figures, and citations were independently verified by the author.

## License

MIT. See [LICENSE](LICENSE).