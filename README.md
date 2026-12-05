<div align="center">

# When Models Fail Together: Measuring Cross-Model Failure Universality in Image Classification

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**[💻 Code (`src/`)](src/)** · **[🔬 Analysis (`analysis/`)](analysis/)** · **[📖 Reproduction Guide](docs/REPRODUCE.md)**

</div>

---

## TL;DR

> Across **12 ImageNet classifiers**, **6.91%** (**3,456 / 50,000**) of validation images are misclassified by every model simultaneously. Even after conditioning on each class's difficulty, this is **~270×** more than class-conditional independence predicts (growing across subsets from **2.4×** for pairs to **270×** at 12 models), and enrichment stays above 1 across all **45 ImageNet-C conditions** on a matched 7-model suite. The universal-failure tail resists ensembling (**1 / 3,456** recovered at top-1), shows identical wrong-class predictions across all 12 models on **43.4%** of items, and exhibits label-space ambiguity in **56.7%** of cases versus **34.0%** of ordinary errors in a two-annotator blind audit.

---

## 🔬 Pipeline

```mermaid
flowchart TD
    A["<b>5 benchmarks</b><br/>ImageNet val (50K) · ImageNet-V2 (10K)<br/>ImageNet-A (7.5K) · ImageNet-R (30K)<br/>ImageNet-C (15 corruptions × s1/s3/s5, 10K subset)"]
    B["<b>12 ImageNet-pretrained models</b><br/>ResNet-50 V1/V2 · ResNet-101 · ConvNeXt-T/S<br/>EfficientNet-B0/B4 · ViT-B/L · Swin-T · MaxViT-T · ViT-B SWAG"]
    C["<b>Per-image correctness & logits</b><br/>Canonical correctness matrices & masks<br/>Ensembles, calibration, OOD logit masking"]
    D["<b>Cross-model universality analysis</b><br/>Sample-level U & class-conditional/permutation nulls<br/>4,083 subset enumerations · ImageNet-C Gini & bottom-K<br/>Blind 300-image audit · SWAG honeycomb case study"]

    A --> C
    B --> C
    C --> D
```

---

## 🎯 Headline Findings

| # | Finding | Key Number |
|---|---------|------------|
| 1 | **Clean ImageNet universal failure** (12 models, 50,000 images) | **6.91%** (`3,456 / 50,000`, 95% CI `[6.71%, 7.12%]`) |
| 2 | **Enrichment beyond class difficulty** (class-conditional & permutation nulls) | **270×** ($U_{\text{class}} = 2.56 \times 10^{-4}$, $p < 10^{-4}$) |
| 3 | **Pairwise consistency vs. $U$** across all 4,083 subsets | $\rho(U, \bar{\kappa} \mid \|S\|) = \mathbf{0.61}$; $\rho = \mathbf{0.76}$ controlling size & best model |
| 4 | **ImageNet-C persistence** (7-model suite, 10K subset, 45 conditions) | Mean $U$: **8.95%** (clean) → **14.3%** (s1) → **22.6%** (s3) → **40.1%** (s5); enrichment **1.25×–14.3×** |
| 5 | **Class-level concentration** (Gini & universal bottom-50 classes) | Bottom-50: **11** (clean) → **9.5** (s1), **5.5** (s3), **5.2** (s5) vs. null **3.9, 3.0, 4.5** |
| 6 | **Ensemble tail & agreement** on the 3,456 universal failures | **1 / 3,456** (0.03%) top-1 recovery; **43.4%** agree on identical wrong class |
| 7 | **Blind controlled audit** ($N = 150$ universal vs. $150$ control errors) | Label artifacts `(a+b+c)`: **56.7%** vs. **34.0%** (OR **2.5**, $p = 1.2 \times 10^{-4}$); `(b+c)`: **26.7%** vs. **11.3%** |
| 8 | **Calibration, SWAG & natural shifts** | Higher confidence on universal errors (AUROC **0.62–0.68**); ImageNet-A/R 200-way masking: **52.7%→29.5%** / **32.0%→15.4%** |

---

## 📁 Repository Structure

```text
.
├── README.md                              (this file)
├── LICENSE                                MIT
├── requirements.txt                       Python dependencies
├── imagenet_class_index.json              ImageNet-1K WNID-to-index mapping
│
├── src/                                   Shared utilities and statistical engine
│   ├── models.py                          TorchVision model loading & transforms
│   ├── nulls.py                           Class-conditional, permutation, Gini & bottom-K nulls
│   ├── metrics.py                         ECE, Gini, AURC, per-class metrics
│   ├── universality.py                    Reusable numpy-only universality toolkit
│   └── wnid_mapping.py                    WNID -> ImageNet class-index helper
│
├── examples/
│   └── quickstart.py                      Synthetic-data walkthrough of src/universality.py
│
├── tests/
│   ├── test_nulls.py                      Unit tests for statistical null estimators
│   └── test_universality.py               Unit tests for src/universality.py
│
├── analysis/                              Core robustness & universality scripts
│   ├── rebuild_clean_matrix.py            Rebuilds canonical v2 matrix from clean logits
│   ├── revision_clean_analysis.py         Clean ImageNet universality, nulls & 4,083 subsets
│   ├── run_imagenet_c.py                  ImageNet-C evaluation runner
│   ├── revision_c_analysis.py             ImageNet-C severity & enrichment analysis
│   ├── c_concentration_null_control.py    ImageNet-C Gini, entropy & bottom-K null controls
│   ├── run_tail_ensemble_full.py          Logit/softmax ensemble tail recovery & agreement
│   ├── run_masked_ood_fig6.py             200-class masked vs. 1000-way ImageNet-A/R
│   ├── revision_clean_other_sets.py       ImageNet-V2, A, R universality baselines
│   ├── run_clean_calibration.py           Clean ECE, AURC & failed-image confidence gaps
│   ├── revision_swag_analysis.py          Supervised vs. SWAG noise & preprocessing check
│   ├── todo_subset_stats.py               Subset partial correlation & dissociation tables
│   ├── todo_verify.py                     End-to-end numeric cross-checks
│   ├── rev_*.py                           Extended controls (smoothing, tie-breaks, audit, temp scaling, honeycomb)
│   ├── make_blind_audit.py / score_audit.py / merge_annotations.py / annotate_viewer.py / adjudicate_viewer.py
│   ├── make_paper_figures.py              Regenerates publication figures into figs_new/
│   ├── make_paper_numbers.py              Compiles authoritative paper numbers table
│   ├── make_robustness_summary.py         Synthesizes extended robustness stress tests
│   └── revision_out/                      Markdown reports & rank arrays (CSVs/figures gitignored; regenerated locally)
│
├── extra_analysis/                        Additional revision analyses & Figure 9 data
│   ├── extra_analysis.py                  Ensemble near-miss buckets, 3-rule tie-breaks, audit (b+c), M-sweep, Table 4 check
│   ├── ensemble_extra_stats.json          Near-universal recovery statistics
│   └── results.md                         Revision analysis summary (CSVs/figures gitignored; regenerated locally)
│
├── data/                                  Pre-computed correctness matrices & subset slices
│   ├── correctness_matrix_v2.npy          Canonical (12, 50000) clean ImageNet correctness matrix
│   ├── clean_universal_set_v2.npy         3,456 universal failure indices
│   ├── imagenet_val_labels.npy            Canonical ImageNet-1K validation labels
│   ├── model_order.npy                    Canonical 12-model ordering
│   ├── sorted_wnids.npy                   Sorted ImageNet WNIDs
│   ├── manual_audit_sample_idx_v2.npy     Audited sample indices
│   ├── model_count_sensitivity_all_subsets.csv Subset summary baseline
│   └── revision_c/                        Per-image ImageNet-C correctness (.npz) across 45 conditions × 7 models
│
└── docs/
    ├── REPRODUCE.md                       Full reproduction guide & script flags
    ├── audit_rubric.md                    Blind manual annotation rubric (categories a–d)
    └── diagnostics/                       Label-mapping and OOD masking validation notes
```

---

## 🚀 Quick Start

Every unit test, statistical table, and publication figure can be verified locally without external datasets:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run unit test suite (26 tests)
python -m pytest tests/ -v

# 3. Run synthetic toolkit walkthrough
python examples/quickstart.py

# 4. Regenerate all 14 main publication figures into figs_new/ (PDF & PNG)
python analysis/make_paper_figures.py

# 5. Regenerate Figure 9 & extra revision tables/report into extra_analysis/
python extra_analysis/extra_analysis.py

# 6. Regenerate unified paper numbers table (analysis/revision_out/paper_numbers.md)
python analysis/make_paper_numbers.py
```

> [!NOTE]
> **Data & Privacy Notes**:
> - Pre-computed clean correctness arrays (`data/correctness_matrix_v2.npy`, `data/clean_universal_set_v2.npy`) are included so clean analyses reproduce directly; generated `.csv`, `.npz`, and figure files are gitignored and can be regenerated locally with the scripts above.
> - Re-running model inference or logit-level evaluations from scratch requires the original ImageNet-1K validation images, ImageNet-C, and/or external saved logits (`--baseline-root <LOGITS_ROOT>`).
> - `data/audit_blind_key.csv` and raw annotator sheets are withheld to preserve audit blinding integrity. The audit pipeline can be tested deterministically with synthetic data via `python analysis/score_audit.py --mock-annotations`; `make_paper_numbers.py` and `rev_audit_controls.py` skip raw-key rows cleanly when the key is absent.

For step-by-step instructions across all scripts and preflight checks, see [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

---

## 🧰 Universality Toolkit (`src/universality.py`)

Reusable, numpy-only functions for measuring **cross-model failure universality** on any `(M, N)` correctness matrix (`1 = correct, 0 = incorrect`):

| Function | Computes | Paper Reference |
|---|---|---|
| `wrongness_distribution(C)` | Histogram of failing models $w_i \in \{0, \dots, M\}$ per image | Section 3.2 |
| `universal_failure_rate(C)` | Fraction of samples misclassified by all $M$ models ($U$) | Section 3.1, Eq. (1) |
| `marginal_error_rates(C)` | Per-model error rate $p_m$ | Section 3.3 |
| `independence_null(error_rates)` | Expected universal-failure rate $U_{\text{naive}} = \prod_m p_m$ | Section 3.3 |
| `enrichment_ratio(observed, null)` | Ratio $\text{observed} / \text{null}$ | Section 3.3 |
| `pairwise_kappa(C)` | Pairwise Cohen's $\kappa$ matrix across models | Section 3.4 |
| `class_bottom_k(per_class_acc, k)` | A model's $K$ lowest-accuracy classes ($B_m^{(K)}$) | Section 3.5 |
| `class_universality(per_model_class_acc, k)` | Intersection $B_{\text{univ}}^{(K)} = \bigcap_m B_m^{(K)}$ across models | Section 3.5 |

Class-conditional independence nulls ($U_{\text{class}}$, Eq. 2), class-stratified permutation tests, Gini coefficients, and Wilson confidence intervals are implemented in [`src/nulls.py`](src/nulls.py).

---

## 📚 Datasets & Models

* **Benchmarks (raw images not redistributed):** ImageNet-1K validation (50K), ImageNet-V2 (10K), ImageNet-A (7.5K, 200 classes), ImageNet-R (30K, 200 classes), and ImageNet-C (15 corruptions × severities 1, 3, 5; evaluated on a class-balanced 10K subset of 10 images/class, seed 42).
* **12 Models (`src/models.py`):** ResNet-50 V1 & V2, ResNet-101, ConvNeXt-Tiny & Small, EfficientNet-B0 & B4, ViT-B/16, ViT-L/16, Swin-T, MaxViT-T, and ViT-B/16 SWAG (`IMAGENET1K_SWAG_LINEAR_V1`).
* **7-Model Matched ImageNet-C Suite:** ResNet-50 V1, ResNet-50 V2, ConvNeXt-S, EfficientNet-B4, MaxViT-T, Swin-T, and supervised ViT-B/16.

---

## 📄 Citation

```bibtex
@misc{chauhan2026universality,
  title        = {When Models Fail Together: Measuring Cross-Model Failure Universality in Image Classification},
  author       = {Chauhan, Sarthak},
  year         = {2026},
  howpublished = {\url{https://github.com/CodeNinjaSarthak/imagenet-failure-universality}}
}
```
