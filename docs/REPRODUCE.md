# Reproduction Guide: ImageNet Failure Universality

This document details the exact sequence of commands and arguments needed to regenerate the empirical findings, statistical null models, and figures for **"When Models Fail Together: Measuring Cross-Model Failure Universality in ImageNet Classification"**.

All command-line flags documented below are taken directly from each script's `--help` interface.

---

## 1. Environment & Requirements

Dependencies are specified in `requirements.txt`:
```
numpy>=1.24
pandas>=2.0
matplotlib>=3.7
scipy>=1.10
torch>=2.0
torchvision>=0.15
tqdm>=4.65
```

Installation:
```bash
pip install -r requirements.txt
```

### Test Suite Execution
Run the unit test suite to verify statistical null estimators and universality metrics:
```bash
python -m pytest tests/ -v
```
- **Measured Runtime:** 0.29 seconds (26 passed).

Synthetic data quickstart verification:
```bash
python examples/quickstart.py
```
- **Measured Runtime:** < 1 second.

---

## 2. Resource & Hardware Prerequisites

The repository contains pre-computed correctness matrices and intermediate tables in `data/` and `analysis/revision_out/` so that publication figures and headline numbers can be generated without external assets. Re-running individual components from raw inputs requires specific external data and hardware:

| Component / Step | External Data Required | Hardware Required |
| :--- | :--- | :--- |
| **Clean Matrix Rebuild** (`rebuild_clean_matrix.py`) | Raw model logits (`imagenet_logits_{model}.pt`) in `<LOGITS_ROOT>` | CPU |
| **Tail Ensemble** (`run_tail_ensemble_full.py`) | Clean model logits in `<LOGITS_ROOT>` | CPU |
| **OOD Evaluation** (`run_masked_ood_fig6.py`, `revision_clean_other_sets.py`) | OOD model logits (`a_logits_*.pt`, `r_logits_*.pt`, V2 correctness) in `<LOGITS_ROOT>` | CPU |
| **Calibration** (`run_clean_calibration.py`, `rev_calibration_extras.py`) | Clean model logits in `<LOGITS_ROOT>` | CPU |
| **ImageNet-C Re-inference** (`run_imagenet_c.py`) | ImageNet-C corruptions directory | Apple Silicon GPU (`--device mps`) or CUDA GPU |
| **Honeycomb Attractor** (`rev_honeycomb_head.py`) | ImageNet validation images, ImageNet-C noise images | Apple Silicon GPU / CUDA GPU |
| **Blind Audit Sheet Generation** (`make_blind_audit.py`) | ImageNet validation images (`ILSVRC2012_img_val`) | CPU |

### Confidentiality of Human Audit Annotations
The private adjudication key (`data/audit_blind_key.csv`) and raw human annotator sheets (`annot1_sheet.csv`, `annot2_sheet.csv`, `adjudicated_labels.csv`) contain manual human judgments and the unblinding key. These raw files are withheld to maintain blinding integrity. Third parties can verify the scoring pipeline deterministically using `--mock-annotations`.

### Bootstrap Determinism
Resampling estimators (e.g. partial correlation bootstrap in `todo_subset_stats.py` and enrichment bootstrap in `rev_null_robustness.py`) depend on random number generation. When specifying a fixed seed (`--seed 42`), outputs are deterministic across repeated runs. Two consecutive executions of `todo_subset_stats.py --b-boot 2000 --seed 42` were verified to yield identical point estimates ($r = 0.6129$) and identical 95% bootstrap confidence intervals ($[0.5868, 0.6397]$).

---

## 3. Fast Preflight & Smoke Verifications

The following smoke tests and preflight checks were executed to verify all active analysis scripts:

```bash
# 1. ImageNet-C failure concentration smoke test
python analysis/c_concentration_null_control.py --smoke

# 2. Extended robustness summary preflight check
python analysis/make_robustness_summary.py --preflight

# 3. Audit controls preflight check
python analysis/rev_audit_controls.py --preflight

# 4. Calibration extras preflight check
python analysis/rev_calibration_extras.py --preflight

# 5. Natural shift baselines preflight check
python analysis/rev_natural_shift_baselines.py --preflight

# 6. Null robustness preflight check
python analysis/rev_null_robustness.py --preflight

# 7. Subset controls preflight check
python analysis/rev_subset_controls.py --preflight

# 8. Subset statistics smoke test
python analysis/todo_subset_stats.py --smoke

# 9. Verification smoke test
python analysis/todo_verify.py --smoke

# 10. Audit scoring synthetic smoke test
python analysis/score_audit.py --mock-annotations

# 11. Master figures smoke test
python analysis/make_paper_figures.py --smoke
```

---

## 4. End-to-End Execution Sequence

### Step 1: Rebuild Canonical Clean Correctness Matrix (v2)
*Required only if regenerating from raw model logits.*
```bash
python analysis/rebuild_clean_matrix.py \
    --baseline-root <LOGITS_ROOT> \
    --data-dir data \
    --output data/correctness_matrix_v2.npy \
    --universal-output data/clean_universal_set_v2.npy
```
- **Inputs:** Clean logits on external storage (`<LOGITS_ROOT>`), `data/imagenet_val_labels.npy`, `data/model_order.npy`.
- **Outputs:** `data/correctness_matrix_v2.npy`, `data/clean_universal_set_v2.npy`.

### Step 2: Clean ImageNet Universality & Statistical Nulls
```bash
python analysis/revision_clean_analysis.py \
    --matrix data/correctness_matrix_v2.npy \
    --universal-set data/clean_universal_set_v2.npy \
    --n-perm 10000 \
    --bootstrap-b 1000 \
    --output-dir analysis/revision_out \
    --seed 42
```
- **Inputs:** `data/correctness_matrix_v2.npy`, `data/clean_universal_set_v2.npy`, `data/imagenet_val_labels.npy`, `data/model_order.npy`.
- **Outputs:** `clean_universality_nulls.csv`, `clean_class_universality_k_sweep.csv`, `clean_subset_kappa_vs_u.csv`, `clean_subset_regression.csv`, `clean_u_vs_kappa_dissociation.csv`, `clean_summary.md`.

### Step 3: ImageNet-C Evaluation & Severity Curves
```bash
# 3a. Re-inference runner (requires GPU/MPS and extracted ImageNet-C files)
python analysis/run_imagenet_c.py \
    --imagenet-c-root /path/to/imagenet-c/extracted \
    --output-dir data/revision_c \
    --models resnet50_v1 resnet50_v2 convnext_small efficientnet_b4 maxvit_t swin_t vit_b_16 \
    --corruptions defocus_blur glass_blur motion_blur zoom_blur contrast elastic_transform pixelate jpeg_compression frost snow fog brightness gaussian_noise shot_noise impulse_noise \
    --severities 1 3 5 \
    --per-class 10 \
    --batch-size 64 \
    --device mps

# 3b. Severity curves and class-conditional nulls (consumes data/revision_c/)
python analysis/revision_c_analysis.py \
    --data-c-dir data/revision_c \
    --output-dir analysis/revision_out \
    --severities 1 3 5 \
    --n-perm 1000 \
    --bootstrap-b 500

# 3c. Class failure concentration and bottom-K sweeps
python analysis/c_concentration_null_control.py \
    --data-c-dir data/revision_c \
    --output-dir analysis/revision_out \
    --n-perm 1000
```
- **Outputs:** `c_revision_summary_table.csv`, `c_concentration_null_results.csv`, `c_k_sweep_summary.csv`.

### Step 4: Tail Ensemble & Error Mode Convergence
```bash
python analysis/run_tail_ensemble_full.py \
    --baseline-root <LOGITS_ROOT> \
    --output-dir analysis/revision_out
```
- **Inputs:** Clean model logits (`<LOGITS_ROOT>`), `data/correctness_matrix_v2.npy`, `data/clean_universal_set_v2.npy`.
- **Outputs:** `tail_ensemble_v2_summary.csv`, `true_class_ranks_universal.npy`, `universal_failure_top5_preds.npy`.

### Step 5: Natural Distribution Shifts & Masked OOD Evaluation
```bash
# 5a. Masked 200-class evaluation on ImageNet-A and ImageNet-R
python analysis/run_masked_ood_fig6.py \
    --baseline-root <LOGITS_ROOT> \
    --output-dir analysis/revision_out

# 5b. Benchmark universality baselines (V2, A, R)
python analysis/revision_clean_other_sets.py \
    --baseline-root <LOGITS_ROOT> \
    --output-dir analysis/revision_out
```
- **Outputs:** `masked_ood_fig6_data.csv`, `masked_ood_universality_summary.csv`, `other_test_sets_universality.csv`.

### Step 6: Calibration & Uncertainty Dynamics
```bash
python analysis/run_clean_calibration.py \
    --baseline-root <LOGITS_ROOT> \
    --output-dir analysis/revision_out

python analysis/todo_verify.py
```
- **Outputs:** `clean_calibration_summary.csv`, `clean_calibration_corrected.csv`, `calibration_report.md`.

### Step 7: SWAG Pretraining vs Preprocessing Analysis
```bash
python analysis/revision_swag_analysis.py \
    --data-c-dir data/revision_c \
    --output-dir analysis/revision_out
```
- **Outputs:** `swag_analysis.csv`, `swag_summary.md`.

### Step 8: Subset Statistics & Dissociation Analysis
```bash
python analysis/todo_subset_stats.py \
    --matrix-v2 data/correctness_matrix_v2.npy \
    --clean-subsets analysis/revision_out/clean_subset_kappa_vs_u.csv \
    --sampled-subsets data/model_count_sensitivity_all_subsets.csv \
    --out-dir analysis/revision_out \
    --target-size 6 \
    --b-boot 2000 \
    --seed 42
```
- **Measured Runtime:** ~32 seconds.
- **Outputs:** `todo_dissociation_table.csv`, `todo_dissociation_table.tex`.

### Step 9: Extended Robustness Modules
```bash
# 9a. Smoothing, Gini concentration nulls, tiebreaks, bootstrap enrichment CI
python analysis/rev_null_robustness.py

# 9b. Model-count error dominance controls
python analysis/rev_subset_controls.py

# 9c. Natural distribution shift baselines
python analysis/rev_natural_shift_baselines.py \
    --baseline-root <LOGITS_ROOT>

# 9d. Temperature scaling and confidence gap vs wrongness
python analysis/rev_calibration_extras.py \
    --baseline-root <LOGITS_ROOT>

# 9e. SWAG Honeycomb attractor analysis
python analysis/rev_honeycomb_head.py \
    --imagenet-val-dir /path/to/val_images \
    --imagenet-c-root /path/to/imagenet-c/extracted

# 9f. Audit controls
python analysis/rev_audit_controls.py
```
- **Outputs:** `rev_null_smoothing_clean.csv`, `rev_null_smoothing_c.csv`, `rev_gini_control_c.csv`, `rev_bottom_k_tiebreaks.csv`, `rev_clean_enrichment_bootstrap.csv`, `subset_controls_summary.csv`, `subset_fit_by_size.csv`, `natural_shift_baselines.csv`, `rev_calibration_extras_summary.csv`, `rev_confidence_vs_wrongness.csv`, `rev_honeycomb_head_stats.csv`, `rev_honeycomb_condition_eval.csv`, `rev_honeycomb_feature_similarity.csv`, `rev_audit_controls_summary.csv`.

### Step 10: Master Publication Figures & Reference Numbers

#### 10a. Regenerate Publication Figures (Figs 1–14)
```bash
python analysis/make_paper_figures.py --out-dir figs_new
```
- **Measured Runtime:** ~43 seconds.
- **Outputs:** All 14 figures in `figs_new/*.pdf` and `figs_new/*.png`, plus `figs_new/README.md`.

#### 10b. Regenerate Unified Paper Numbers Reference Document
```bash
python analysis/make_paper_numbers.py
```
- **Measured Runtime:** ~5 seconds.
- **Outputs:** `analysis/revision_out/paper_numbers.md`.

#### 10c. Regenerate Extended Robustness Synthesis Report
```bash
python analysis/make_robustness_summary.py --out-dir analysis/revision_out
```
- **Measured Runtime:** ~17 seconds.
- **Outputs:** `analysis/revision_out/robustness_summary.md`.
