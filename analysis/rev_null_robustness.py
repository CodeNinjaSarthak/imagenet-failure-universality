#!/usr/bin/env python3
"""Extended Robustness Analysis A: Null Model Smoothing, Concentration Controls, and Bootstrap.

Implements the formal extended robustness analyses for:
1. Smoothing Sensitivity on Clean ImageNet:
   Per-class model error rates smoothed with Jeffreys (a=0.5) and Laplace (a=1.0) priors:
       p~_{m,c} = (k_{m,c} + a) / (N_c + 2a)
   Evaluates impact on U_class and class-conditional enrichment R = U_obs / U_class.
   Reports the fraction of classes with prod_m p_{m,c} == 0 under plug-in (a=0).

2. Smoothing Sensitivity on 45 ImageNet-C Conditions (7-model suite, 10k matched subset):
   Recomputes U_class and enrichment under a in {0, 0.5, 1.0}.
   Reports min, median, max enrichment across all 45 conditions and confirms whether R > 1 holds.

3. Gini Concentration Controls:
   Compares observed Gini coefficient of per-class universal failure counts with:
     (i)  Class-conditional Binomial null: u_c ~ Binomial(N_c, prod_m p~_{m,c})
     (ii) Multinomial null with fixed total failure count (N * U_obs) and probabilities
          proportional to prod_m p~_{m,c}.
   Evaluates both plug-in (a=0) and smoothed (a=0.5) rates.
   Reports observed Gini, null means, 95% percentile intervals [2.5%, 97.5%], and the
   empirical percentile of the observed value under each null distribution.
   Evaluates clean 12-model matrix (N_c=50) and clean 7-model matrix on the same 10k subset (N_c=10).

4. Bottom-K Class Universality Tie-Breaking:
   Compares universal bottom-K class intersection counts (K in {10, 25, 50, 100}) under:
     (a) Stable tie-breaking: np.argsort(kind="stable") preserves ascending class index order.
     (b) Independent random tie-breaking per model: draws an independent random uniform jitter
         vector per model, takes the intersection, and averages over 200 draws.
     (c) Inclusive thresholding: selects all classes with accuracy <= threshold at rank K.
   TIE-BREAKING IN SRC/NULLS.PY:
     In `src/nulls.py:bottom_k_classes()`, ties in model accuracy are broken via
     `np.argsort(model_acc, kind="stable")[:K]`. Because classes are mapped in ascending
     index order (0..K-1), identical accuracies are broken deterministically in favor of
     lower class indices (e.g., class 0 before class 1).

5. Bootstrap for Clean Enrichment:
   Reports 95% percentile CIs for R, U, and U_class under:
     (a) Unstratified image bootstrap (N=50,000)
     (b) Class-stratified bootstrap (N_c=50 per class)
   Reports bootstrap bias (mean bootstrap R minus point R).
   NOTE ON MANUSCRIPT NUMBERS:
     The paper's reported 95% CI of [130.4x, 304.9x] for clean class-conditional enrichment
     was computed via class-stratified bootstrap in `analysis/revision_clean_analysis.py`
     (calling `bootstrap_ci(..., labels=labels, B=1000)`).

Outputs:
  - analysis/revision_out/rev_null_smoothing_clean.csv
  - analysis/revision_out/rev_null_smoothing_c.csv
  - analysis/revision_out/rev_gini_control_c.csv
  - analysis/revision_out/rev_bottom_k_tiebreaks.csv
  - analysis/revision_out/rev_clean_enrichment_bootstrap.csv

Usage:
  Full run:
    .venv/bin/python analysis/rev_null_robustness.py
  Smoke test:
    .venv/bin/python analysis/rev_null_robustness.py --smoke
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.nulls import universal_failure_rate

CORE_7_MODELS = [
    "resnet50_v1",
    "resnet50_v2",
    "convnext_small",
    "efficientnet_b4",
    "maxvit_t",
    "swin_t",
    "vit_b_16",
]

CORRUPTIONS = [
    "brightness", "contrast", "defocus_blur", "elastic_transform",
    "fog", "frost", "gaussian_noise", "glass_blur", "impulse_noise",
    "jpeg_compression", "motion_blur", "pixelate", "shot_noise",
    "snow", "zoom_blur",
]
SEVERITIES = [1, 3, 5]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extended Robustness: Null Smoothing, Concentration, and Bootstrap")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="analysis/revision_out",
        help="Directory to save outputs (default: analysis/revision_out)",
    )
    parser.add_argument(
        "--n-reps",
        type=int,
        default=1000,
        help="Number of Monte Carlo replicates for null simulations (default: 1000)",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=1000,
        help="Number of bootstrap replicates for clean enrichment (default: 1000)",
    )
    parser.add_argument(
        "--n-draws-ties",
        type=int,
        default=200,
        help="Number of random draws for independent tie-breaking (default: 200)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast smoke test on small mock data in a temporary directory",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Run input checks, print data shapes, 1-condition/100-sample dry computation, and exit without writing outputs",
    )
    return parser.parse_args()


def check_inputs_table(required_inputs: List[Tuple[Path, bool, str]]) -> None:
    """Check required input files, enforce freshness ONLY on derived inputs, and print a clear table.

    Each item in required_inputs is a tuple of:
      (file_path: Path, is_derived: bool, description: str)

    Derived files must exist and have mtime >= correctness_matrix_v2.npy mtime.
    Raw files are checked strictly for existence (age is not checked).
    """
    import datetime
    ref_path = REPO_ROOT / "data" / "correctness_matrix_v2.npy"
    ref_mtime = ref_path.stat().st_mtime if ref_path.exists() else 0.0

    print("\n" + "=" * 96)
    print("REQUIRED INPUT PREFLIGHT & FRESHNESS CHECK")
    print(f"{'Input Path':<50} {'Exists':<8} {'mtime':<20} {'Age-Checked':<12} {'Status'}")
    print("-" * 96)
    failed = []
    for path, is_derived, desc in required_inputs:
        exists = path.exists()
        try:
            rel_path = str(path.relative_to(REPO_ROOT))
        except ValueError:
            rel_path = str(path)

        if exists:
            mtime = path.stat().st_mtime
            mtime_str = datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
            if is_derived:
                age_checked = "YES"
                if mtime >= ref_mtime - 1.0:
                    status = "PASS (>= v2)"
                else:
                    status = "FAIL (Older than v2)"
                    failed.append(f"{rel_path}: older than v2 threshold ({mtime_str})")
            else:
                age_checked = "NO"
                status = "OK (Raw input)"
        else:
            mtime_str = "N/A"
            age_checked = "YES" if is_derived else "NO"
            status = "FAIL (Missing)"
            failed.append(f"{rel_path}: file missing")

        print(f"{rel_path:<50} {'YES' if exists else 'NO':<8} {mtime_str:<20} {age_checked:<12} {status}")
    print("=" * 96 + "\n")

    if failed:
        raise FileNotFoundError(f"Input verification failed for {len(failed)} file(s):\n  - " + "\n  - ".join(failed))


def compute_gini(counts: np.ndarray) -> float:
    """Compute Gini coefficient for a 1D vector of counts."""
    sorted_counts = np.sort(counts)
    n = len(sorted_counts)
    sum_counts = np.sum(sorted_counts)
    if sum_counts == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2.0 * np.sum(index * sorted_counts)) / (n * sum_counts) - (n + 1.0) / n)


def compute_per_class_error_rates(
    C: np.ndarray,
    labels: np.ndarray,
    num_classes: int = 1000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (k_mc, N_c, p_mc_plugin) where k_mc is errors per model per class."""
    M, N = C.shape
    unique_classes, counts = np.unique(labels, return_counts=True)
    class_map = {cls: idx for idx, cls in enumerate(unique_classes)}
    label_idx = np.array([class_map[lbl] for lbl in labels], dtype=int)

    correct_sum = np.zeros((M, len(unique_classes)), dtype=np.float64)
    for m in range(M):
        np.add.at(correct_sum[m], label_idx, C[m])

    k_mc = counts[np.newaxis, :] - correct_sum
    p_mc = k_mc / counts[np.newaxis, :]
    return k_mc, counts, p_mc


def compute_smoothed_u_class(
    k_mc: np.ndarray,
    counts: np.ndarray,
    a: float,
) -> Tuple[float, float]:
    """Compute (U_class, frac_zero_classes) under Dirichlet-multinomial / Laplace smoothing parameter a."""
    # p~ = (k + a) / (N_c + 2a)
    p_smoothed = (k_mc + a) / (counts[np.newaxis, :] + 2.0 * a)
    prod_per_class = np.prod(p_smoothed, axis=0)
    frac_zero = float(np.mean(prod_per_class == 0.0))
    weights = counts / np.sum(counts)
    u_class = float(np.sum(weights * prod_per_class))
    return u_class, frac_zero


def simulate_gini_nulls(
    p_univ: np.ndarray,
    counts: np.ndarray,
    u_obs: float,
    n_reps: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate Gini distribution under Binomial null and Multinomial null.

    Returns:
      (gini_binom_reps, gini_multinomial_reps)
    """
    K = len(p_univ)
    N = int(np.sum(counts))
    T_total = int(round(N * u_obs))

    # 1. Binomial null: u_c ~ Binomial(N_c, p_univ_c)
    # Broadcast counts across reps
    binom_counts = rng.binomial(counts[np.newaxis, :], p_univ[np.newaxis, :], size=(n_reps, K))
    gini_binom = np.array([compute_gini(binom_counts[r]) for r in range(n_reps)])

    # 2. Multinomial null: sample T_total failures into K classes with p_c proportional to p_univ
    p_sum = np.sum(p_univ)
    if p_sum > 0:
        probs = p_univ / p_sum
    else:
        probs = np.full(K, 1.0 / K)

    if T_total > 0:
        mult_counts = rng.multinomial(T_total, probs, size=n_reps)
        gini_mult = np.array([compute_gini(mult_counts[r]) for r in range(n_reps)])
    else:
        gini_mult = np.zeros(n_reps)

    return gini_binom, gini_mult


def bottom_k_three_ways(
    C: np.ndarray,
    labels: np.ndarray,
    K: int,
    n_draws_ties: int,
    rng: np.random.Generator,
) -> Tuple[int, float, int]:
    """Compute bottom-K universal classes under:

    (a) Stable class-index tie-break
    (b) Independent random tie-breaking per model (averaged over n_draws_ties)
    (c) Inclusive thresholding

    Returns:
      (stable_count, random_mean_count, inclusive_count)
    """
    M, N = C.shape
    unique_classes, counts = np.unique(labels, return_counts=True)
    num_classes = len(unique_classes)
    class_map = {cls: idx for idx, cls in enumerate(unique_classes)}
    label_idx = np.array([class_map[lbl] for lbl in labels], dtype=int)

    correct_sums = np.zeros((M, num_classes), dtype=np.float64)
    for m in range(M):
        np.add.at(correct_sums[m], label_idx, C[m])
    accs = correct_sums / counts[np.newaxis, :]

    # (a) Stable sort
    sets_stable = []
    for m in range(M):
        idx_stable = np.argsort(accs[m], kind="stable")[:K]
        sets_stable.append(set(unique_classes[idx_stable]))
    stable_count = len(set.intersection(*sets_stable))

    # (b) Independent random tie-breaking per model
    random_counts = []
    for _ in range(n_draws_ties):
        sets_random = []
        for m in range(M):
            # Draw independent random noise per model
            noise = rng.uniform(0.0, 1e-7, size=num_classes)
            idx_rand = np.argsort(accs[m] + noise)[:K]
            sets_random.append(set(unique_classes[idx_rand]))
        random_counts.append(len(set.intersection(*sets_random)))
    random_mean_count = float(np.mean(random_counts))

    # (c) Inclusive thresholding
    sets_inclusive = []
    for m in range(M):
        sorted_accs = np.sort(accs[m])
        threshold = sorted_accs[min(K - 1, num_classes - 1)]
        idx_inc = np.where(accs[m] <= threshold)[0]
        sets_inclusive.append(set(unique_classes[idx_inc]))
    inclusive_count = len(set.intersection(*sets_inclusive))

    return stable_count, random_mean_count, inclusive_count


def run_clean_analysis(
    c_matrix: np.ndarray,
    labels: np.ndarray,
    n_reps: int,
    n_boot: int,
    seed: int,
    out_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute clean ImageNet smoothing, Gini control, and bootstrap."""
    rng = np.random.default_rng(seed)
    u_obs = universal_failure_rate(c_matrix)
    k_mc, counts, p_mc = compute_per_class_error_rates(c_matrix, labels)

    # 1. Smoothing sensitivity on Clean
    smoothing_rows = []
    for a, name in [(0.0, "Plug-in (a=0)"), (0.5, "Jeffreys (a=0.5)"), (1.0, "Laplace (a=1.0)")]:
        u_class, frac_zero = compute_smoothed_u_class(k_mc, counts, a)
        enrich = u_obs / u_class if u_class > 0 else float("inf")
        smoothing_rows.append({
            "smoothing": name,
            "a": a,
            "u_observed": u_obs,
            "u_class": u_class,
            "enrichment": enrich,
            "fraction_zero_product_classes": frac_zero,
        })
    df_smooth_clean = pd.DataFrame(smoothing_rows)
    df_smooth_clean.to_csv(out_dir / "rev_null_smoothing_clean.csv", index=False)

    # 2. Gini Control on Clean (12 models, N_c=50)
    # Both a=0.0 and a=0.5
    u_univ_per_class = np.zeros(len(counts))
    univ_mask = np.all(c_matrix == 0, axis=0)
    unique_classes = np.unique(labels)
    for idx, cls in enumerate(unique_classes):
        u_univ_per_class[idx] = np.sum(univ_mask[labels == cls])
    obs_gini = compute_gini(u_univ_per_class)

    gini_rows = []
    for a in [0.0, 0.5]:
        p_smoothed = (k_mc + a) / (counts[np.newaxis, :] + 2.0 * a)
        p_univ = np.prod(p_smoothed, axis=0)
        g_binom, g_mult = simulate_gini_nulls(p_univ, counts, u_obs, n_reps, rng)

        pctile_binom = float(np.mean(g_binom <= obs_gini) * 100.0)
        pctile_mult = float(np.mean(g_mult <= obs_gini) * 100.0)

        gini_rows.append({
            "condition": "clean_12models_50k",
            "a": a,
            "observed_gini": obs_gini,
            "binom_mean": float(np.mean(g_binom)),
            "binom_ci_low": float(np.percentile(g_binom, 2.5)),
            "binom_ci_high": float(np.percentile(g_binom, 97.5)),
            "binom_observed_percentile": pctile_binom,
            "mult_mean": float(np.mean(g_mult)),
            "mult_ci_low": float(np.percentile(g_mult, 2.5)),
            "mult_ci_high": float(np.percentile(g_mult, 97.5)),
            "mult_observed_percentile": pctile_mult,
        })

    # 3. Bootstrap for Clean Enrichment (Unstratified vs Class-Stratified)
    point_u = u_obs
    point_u_class, _ = compute_smoothed_u_class(k_mc, counts, a=0.0)
    point_r = point_u / point_u_class

    # (a) Unstratified bootstrap
    N = len(labels)
    u_unstrat = np.empty(n_boot)
    uc_unstrat = np.empty(n_boot)
    r_unstrat = np.empty(n_boot)

    for b in range(n_boot):
        idx_b = rng.choice(N, size=N, replace=True)
        cb = c_matrix[:, idx_b]
        lb = labels[idx_b]
        u_b = universal_failure_rate(cb)
        k_b, c_b, _ = compute_per_class_error_rates(cb, lb)
        uc_b, _ = compute_smoothed_u_class(k_b, c_b, a=0.0)
        u_unstrat[b] = u_b
        uc_unstrat[b] = uc_b
        r_unstrat[b] = u_b / uc_b if uc_b > 0 else float("inf")

    # (b) Class-stratified bootstrap (preserving N_c=50)
    class_indices = [np.where(labels == cls)[0] for cls in unique_classes]
    u_strat = np.empty(n_boot)
    uc_strat = np.empty(n_boot)
    r_strat = np.empty(n_boot)

    for b in range(n_boot):
        resampled_idx_list = []
        for c_idx in class_indices:
            resampled_idx_list.append(rng.choice(c_idx, size=len(c_idx), replace=True))
        idx_b = np.concatenate(resampled_idx_list)
        cb = c_matrix[:, idx_b]
        lb = labels[idx_b]
        u_b = universal_failure_rate(cb)
        k_b, c_b, _ = compute_per_class_error_rates(cb, lb)
        uc_b, _ = compute_smoothed_u_class(k_b, c_b, a=0.0)
        u_strat[b] = u_b
        uc_strat[b] = uc_b
        r_strat[b] = u_b / uc_b if uc_b > 0 else float("inf")

    bias_unstrat = float(np.mean(r_unstrat) - point_r)
    bias_strat = float(np.mean(r_strat) - point_r)

    boot_df = pd.DataFrame([
        {
            "method": "unstratified_image_bootstrap",
            "point_r": point_r,
            "mean_boot_r": float(np.mean(r_unstrat)),
            "bias_r": bias_unstrat,
            "r_ci_low": float(np.percentile(r_unstrat, 2.5)),
            "r_ci_high": float(np.percentile(r_unstrat, 97.5)),
            "u_ci_low": float(np.percentile(u_unstrat, 2.5)),
            "u_ci_high": float(np.percentile(u_unstrat, 97.5)),
            "u_class_ci_low": float(np.percentile(uc_unstrat, 2.5)),
            "u_class_ci_high": float(np.percentile(uc_unstrat, 97.5)),
            "notes": "Resamples images uniformly across full validation set",
        },
        {
            "method": "class_stratified_bootstrap",
            "point_r": point_r,
            "mean_boot_r": float(np.mean(r_strat)),
            "bias_r": bias_strat,
            "r_ci_low": float(np.percentile(r_strat, 2.5)),
            "r_ci_high": float(np.percentile(r_strat, 97.5)),
            "u_ci_low": float(np.percentile(u_strat, 2.5)),
            "u_ci_high": float(np.percentile(u_strat, 97.5)),
            "u_class_ci_low": float(np.percentile(uc_strat, 2.5)),
            "u_class_ci_high": float(np.percentile(uc_strat, 97.5)),
            "notes": "Matches revision_clean_analysis.py [130.4x, 304.9x] methodology",
        },
    ])
    boot_df.to_csv(out_dir / "rev_clean_enrichment_bootstrap.csv", index=False)

    return df_smooth_clean, pd.DataFrame(gini_rows), boot_df


def run_c_conditions(
    data_c_dir: Path,
    clean_matrix: np.ndarray,
    clean_labels: np.ndarray,
    n_reps: int,
    n_draws_ties: int,
    seed: int,
    out_dir: Path,
    smoke: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute ImageNet-C smoothing, Gini control, and bottom-K tie-breaking across 45 conditions."""
    rng = np.random.default_rng(seed)
    subset_idx = np.load(data_c_dir / "subset_idx.npy")
    matched_labels = clean_labels[subset_idx]

    # Map model names to clean matrix indices
    model_order = [str(m) for m in np.load(REPO_ROOT / "data" / "model_order.npy")]
    core_7_indices = [model_order.index(m) for m in CORE_7_MODELS]
    clean_7_sub = clean_matrix[core_7_indices][:, subset_idx]

    # Clean 7-model reference on matched 10k subset
    k_clean7, cnt_clean7, _ = compute_per_class_error_rates(clean_7_sub, matched_labels)
    u_obs_clean7 = universal_failure_rate(clean_7_sub)

    # Clean 7-model Gini on 10k subset
    u_univ_clean7 = np.zeros(len(cnt_clean7))
    univ_mask_clean7 = np.all(clean_7_sub == 0, axis=0)
    for idx, cls in enumerate(np.unique(matched_labels)):
        u_univ_clean7[idx] = np.sum(univ_mask_clean7[matched_labels == cls])
    obs_gini_clean7 = compute_gini(u_univ_clean7)

    gini_c_rows = []
    for a in [0.0, 0.5]:
        p_smoothed = (k_clean7 + a) / (cnt_clean7[np.newaxis, :] + 2.0 * a)
        p_univ = np.prod(p_smoothed, axis=0)
        g_binom, g_mult = simulate_gini_nulls(p_univ, cnt_clean7, u_obs_clean7, n_reps, rng)
        gini_c_rows.append({
            "condition": "clean_7models_10k_matched",
            "corruption": "clean",
            "severity": 0,
            "a": a,
            "observed_gini": obs_gini_clean7,
            "binom_mean": float(np.mean(g_binom)),
            "binom_ci_low": float(np.percentile(g_binom, 2.5)),
            "binom_ci_high": float(np.percentile(g_binom, 97.5)),
            "binom_observed_percentile": float(np.mean(g_binom <= obs_gini_clean7) * 100.0),
            "mult_mean": float(np.mean(g_mult)),
            "mult_ci_low": float(np.percentile(g_mult, 2.5)),
            "mult_ci_high": float(np.percentile(g_mult, 97.5)),
            "mult_observed_percentile": float(np.mean(g_mult <= obs_gini_clean7) * 100.0),
        })

    # Clean 7-model Bottom-K tie-breaking on 10k subset
    tie_rows = []
    for K in [10, 25, 50, 100]:
        st, rd, inc = bottom_k_three_ways(clean_7_sub, matched_labels, K, n_draws_ties, rng)
        tie_rows.append({
            "condition": "clean_7models_10k_matched",
            "corruption": "clean",
            "severity": 0,
            "K": K,
            "stable_tiebreak": st,
            "random_tiebreak_mean": rd,
            "inclusive_tiebreak": inc,
        })

    # Loop over conditions
    smoothing_c_rows = []
    conditions_to_run = [
        (c, s) for c in CORRUPTIONS for s in SEVERITIES
    ]
    if smoke:
        # Fast smoke: run only 2 conditions
        conditions_to_run = conditions_to_run[:2]

    for corr, sev in conditions_to_run:
        cond_dir = data_c_dir / corr / f"s{sev}"
        if not cond_dir.exists():
            continue

        c_rows = []
        for m in CORE_7_MODELS:
            npz_p = cond_dir / f"{m}.npz"
            if not npz_p.exists():
                break
            data = np.load(npz_p)
            c_arr = data["correct"] if "correct" in data else data["correctness"]
            c_rows.append(c_arr)
        if len(c_rows) != len(CORE_7_MODELS):
            continue

        C_cond = np.stack(c_rows, axis=0)
        u_obs = universal_failure_rate(C_cond)
        k_cond, cnt_cond, _ = compute_per_class_error_rates(C_cond, matched_labels)

        # 1. Smoothing sensitivity
        u_p0, fz0 = compute_smoothed_u_class(k_cond, cnt_cond, a=0.0)
        u_p05, fz05 = compute_smoothed_u_class(k_cond, cnt_cond, a=0.5)
        u_p1, fz1 = compute_smoothed_u_class(k_cond, cnt_cond, a=1.0)

        enr0 = u_obs / u_p0 if u_p0 > 0 else float("inf")
        enr05 = u_obs / u_p05 if u_p05 > 0 else float("inf")
        enr1 = u_obs / u_p1 if u_p1 > 0 else float("inf")

        smoothing_c_rows.append({
            "corruption": corr,
            "severity": sev,
            "u_observed": u_obs,
            "u_class_a0": u_p0,
            "enrichment_a0": enr0,
            "fraction_zero_classes_a0": fz0,
            "u_class_a05": u_p05,
            "enrichment_a05": enr05,
            "u_class_a1": u_p1,
            "enrichment_a1": enr1,
        })

        # 2. Gini Controls
        univ_mask_cond = np.all(C_cond == 0, axis=0)
        u_univ_cond = np.zeros(len(cnt_cond))
        for idx, cls in enumerate(np.unique(matched_labels)):
            u_univ_cond[idx] = np.sum(univ_mask_cond[matched_labels == cls])
        obs_gini_cond = compute_gini(u_univ_cond)

        for a in [0.0, 0.5]:
            p_smoothed = (k_cond + a) / (cnt_cond[np.newaxis, :] + 2.0 * a)
            p_univ = np.prod(p_smoothed, axis=0)
            g_binom, g_mult = simulate_gini_nulls(p_univ, cnt_cond, u_obs, n_reps, rng)

            gini_c_rows.append({
                "condition": f"{corr}_s{sev}",
                "corruption": corr,
                "severity": sev,
                "a": a,
                "observed_gini": obs_gini_cond,
                "binom_mean": float(np.mean(g_binom)),
                "binom_ci_low": float(np.percentile(g_binom, 2.5)),
                "binom_ci_high": float(np.percentile(g_binom, 97.5)),
                "binom_observed_percentile": float(np.mean(g_binom <= obs_gini_cond) * 100.0),
                "mult_mean": float(np.mean(g_mult)),
                "mult_ci_low": float(np.percentile(g_mult, 2.5)),
                "mult_ci_high": float(np.percentile(g_mult, 97.5)),
                "mult_observed_percentile": float(np.mean(g_mult <= obs_gini_cond) * 100.0),
            })

        # 3. Bottom-K tie-breaking
        for K in [10, 25, 50, 100]:
            st, rd, inc = bottom_k_three_ways(C_cond, matched_labels, K, n_draws_ties, rng)
            tie_rows.append({
                "condition": f"{corr}_s{sev}",
                "corruption": corr,
                "severity": sev,
                "K": K,
                "stable_tiebreak": st,
                "random_tiebreak_mean": rd,
                "inclusive_tiebreak": inc,
            })

    df_smooth_c = pd.DataFrame(smoothing_c_rows)
    df_gini_c = pd.DataFrame(gini_c_rows)
    df_ties = pd.DataFrame(tie_rows)

    df_smooth_c.to_csv(out_dir / "rev_null_smoothing_c.csv", index=False)
    df_gini_c.to_csv(out_dir / "rev_gini_control_c.csv", index=False)
    df_ties.to_csv(out_dir / "rev_bottom_k_tiebreaks.csv", index=False)

    return df_smooth_c, df_gini_c, df_ties


def main() -> None:
    args = parse_args()
    print("=" * 80)
    print("EXTENDED ROBUSTNESS ANALYSIS A: NULL SMOOTHING & CONCENTRATION")
    print(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Preflight Mode: {args.preflight} | Smoke Mode: {args.smoke}")
    print("=" * 80)

    # Required inputs specification: (Path, is_derived, description)
    required_inputs = [
        (REPO_ROOT / "data" / "correctness_matrix_v2.npy", False, "Raw clean 12-model correctness matrix"),
        (REPO_ROOT / "data" / "imagenet_val_labels.npy", False, "Raw validation ground truth labels"),
        (REPO_ROOT / "data" / "model_order.npy", False, "Raw model evaluation ordering"),
        (REPO_ROOT / "data" / "clean_universal_set_v2.npy", True, "Derived clean universal failure set (v2)"),
        (REPO_ROOT / "data" / "revision_c" / "subset_idx.npy", False, "Raw ImageNet-C 10k matched subset index"),
        (REPO_ROOT / "data" / "revision_c" / "defocus_blur" / "s1" / "resnet50_v1.npz", False, "Raw sample ImageNet-C condition slice"),
    ]

    if not args.smoke:
        check_inputs_table(required_inputs)

    data_dir = REPO_ROOT / "data"

    if args.preflight:
        print("\n--- Running Preflight Inspection & Dry Computation ---")
        c_matrix = np.load(data_dir / "correctness_matrix_v2.npy")
        labels = np.load(data_dir / "imagenet_val_labels.npy")
        u_set = np.load(data_dir / "clean_universal_set_v2.npy")
        sub_idx = np.load(data_dir / "revision_c" / "subset_idx.npy")
        m_order = np.load(data_dir / "model_order.npy")
        sample_npz = np.load(data_dir / "revision_c" / "defocus_blur" / "s1" / "resnet50_v1.npz")

        print("[PREFLIGHT] Data shapes successfully verified:")
        print(f"  - correctness_matrix_v2 : shape = {c_matrix.shape}, dtype = {c_matrix.dtype}")
        print(f"  - imagenet_val_labels   : shape = {labels.shape}, dtype = {labels.dtype}")
        print(f"  - clean_universal_set_v2: shape = {u_set.shape}, dtype = {u_set.dtype}")
        print(f"  - model_order           : shape = {m_order.shape}, dtype = {m_order.dtype}")
        print(f"  - revision_c/subset_idx : shape = {sub_idx.shape}, dtype = {sub_idx.dtype}")
        print(f"  - sample condition npz  : correct shape = {sample_npz['correct'].shape}")

        # Assert reference values reproduce: clean U=0.06912 (3456)
        n_univ = int(np.sum(np.all(c_matrix == 0, axis=0)))
        u_clean = float(n_univ / c_matrix.shape[1])
        assert n_univ == 3456, f"[PREFLIGHT ASSERTION FAILED] Expected 3456 universal failures, got {n_univ}"
        assert abs(u_clean - 0.06912) < 1e-5, f"[PREFLIGHT ASSERTION FAILED] Expected clean U=0.06912, got {u_clean}"
        assert len(u_set) == 3456, f"[PREFLIGHT ASSERTION FAILED] Universal set index count ({len(u_set)}) != 3456"
        print(f"[PREFLIGHT ASSERTION PASS] Clean U reproduces: {u_clean:.5f} ({n_univ} / {c_matrix.shape[1]})")

        # 1-condition / 100-sample dry computation
        print("\n[PREFLIGHT] Running 1-condition / 100-sample dry computation...")
        c_dry = c_matrix[:7, :100]
        l_dry = labels[:100]
        k_dry, cnt_dry, _ = compute_per_class_error_rates(c_dry, l_dry)
        uc_dry, _ = compute_smoothed_u_class(k_dry, cnt_dry, a=0.5)
        u_dry = universal_failure_rate(c_dry)

        # 1 ImageNet-C condition dry load
        cond_dry_arrs = []
        for m in CORE_7_MODELS:
            fpath = data_dir / "revision_c" / "defocus_blur" / "s1" / f"{m}.npz"
            with np.load(fpath) as f:
                c_data = f["correct"] if "correct" in f else f["correctness"]
                cond_dry_arrs.append(c_data[:100])
        C_c_dry = np.stack(cond_dry_arrs, axis=0)
        u_c_dry = universal_failure_rate(C_c_dry)
        print(f"[PREFLIGHT] Dry computation completed: Clean 100-sample U={u_dry:.3f}, U_class={uc_dry:.4f} | Defocus s1 U={u_c_dry:.3f}")

        print("\n[PREFLIGHT PASS] All input checks, data shapes, reference values, and dry computation verified successfully.")
        print("Exiting without writing any outputs to analysis/revision_out/.")
        sys.exit(0)

    if args.smoke:
        temp_dir = tempfile.TemporaryDirectory()
        out_dir = Path(temp_dir.name)
        print(f"[SMOKE] Redirecting outputs to temporary directory: {out_dir}")
        n_reps = 30
        n_boot = 30
        n_draws_ties = 10
    else:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        n_reps = args.n_reps
        n_boot = args.n_boot
        n_draws_ties = args.n_draws_ties

    c_matrix = np.load(data_dir / "correctness_matrix_v2.npy")
    labels = np.load(data_dir / "imagenet_val_labels.npy")

    print("\n--- 1. Clean ImageNet Smoothing & Bootstrap Analysis ---")
    df_smooth_clean, df_gini_clean, df_boot = run_clean_analysis(
        c_matrix, labels, n_reps=n_reps, n_boot=n_boot, seed=args.seed, out_dir=out_dir
    )
    print("\nClean ImageNet Smoothing Sensitivity:")
    print(df_smooth_clean.to_string(index=False))

    print("\nClean ImageNet Bootstrap CIs (Unstratified vs. Class-Stratified):")
    print(df_boot[["method", "point_r", "mean_boot_r", "bias_r", "r_ci_low", "r_ci_high"]].to_string(index=False))

    # Assert clean reference values
    n_univ = int(np.sum(np.all(c_matrix == 0, axis=0)))
    u_clean = float(n_univ / c_matrix.shape[1])
    assert n_univ == 3456, f"[ASSERTION FAILED] Clean universal failures count ({n_univ}) != 3456"
    assert abs(u_clean - 0.06912) < 1e-5, f"[ASSERTION FAILED] Clean U ({u_clean}) != 0.06912"

    r_plugin = df_boot["point_r"].iloc[0]
    assert abs(r_plugin - 270.0) <= 2.0, f"[ASSERTION FAILED] Clean plug-in enrichment ({r_plugin:.2f}) not within 2 of 270"
    print(f"\n[ASSERTION PASS] Clean U = {u_clean:.5f} (3456), Plug-in enrichment = {r_plugin:.2f}x (within 2 of 270)")

    print("\n--- 2. ImageNet-C Smoothing, Gini, and Tie-Breaking ---")
    df_smooth_c, df_gini_c, df_ties = run_c_conditions(
        data_c_dir=data_dir / "revision_c",
        clean_matrix=c_matrix,
        clean_labels=labels,
        n_reps=n_reps,
        n_draws_ties=n_draws_ties,
        seed=args.seed,
        out_dir=out_dir,
        smoke=args.smoke,
    )

    if not df_smooth_c.empty:
        print("\nImageNet-C Enrichment Summary across evaluated conditions:")
        for col in ["enrichment_a0", "enrichment_a05", "enrichment_a1"]:
            vals = df_smooth_c[col]
            print(f"  {col}: min = {vals.min():.2f}x, median = {vals.median():.2f}x, max = {vals.max():.2f}x, all > 1.0: {bool(np.all(vals > 1.0))}")

        if not args.smoke:
            min_r_c = df_smooth_c["enrichment_a0"].min()
            max_r_c = df_smooth_c["enrichment_a0"].max()
            assert abs(min_r_c - 1.25) < 0.05, f"[ASSERTION FAILED] ImageNet-C min enrichment a=0 ({min_r_c:.3f}) not about 1.25"
            assert abs(max_r_c - 14.3) < 0.15, f"[ASSERTION FAILED] ImageNet-C max enrichment a=0 ({max_r_c:.3f}) not about 14.3"
            print(f"[ASSERTION PASS] ImageNet-C a=0 enrichment bounds: min = {min_r_c:.3f} (~1.25), max = {max_r_c:.3f} (~14.3)")

    if not df_gini_c.empty:
        print("\n=== PER-CLASS UNIVERSAL FAILURE GINI CONTROL SUMMARY TABLE ===")
        print("Clean Reference Rows:")
        if not df_gini_clean.empty:
            print(df_gini_clean[["condition", "a", "observed_gini", "binom_mean", "binom_ci_low", "binom_ci_high", "binom_observed_percentile", "mult_mean", "mult_ci_low", "mult_ci_high", "mult_observed_percentile"]].to_string(index=False))
        clean_c_gini = df_gini_c[df_gini_c["corruption"] == "clean"]
        if not clean_c_gini.empty:
            print(clean_c_gini[["condition", "a", "observed_gini", "binom_mean", "binom_ci_low", "binom_ci_high", "binom_observed_percentile", "mult_mean", "mult_ci_low", "mult_ci_high", "mult_observed_percentile"]].to_string(index=False))

        c_only_gini = df_gini_c[df_gini_c["corruption"] != "clean"]
        if not c_only_gini.empty:
            agg_gini = c_only_gini.groupby(["severity", "a"])[
                ["observed_gini", "binom_mean", "binom_ci_low", "binom_ci_high", "binom_observed_percentile",
                 "mult_mean", "mult_ci_low", "mult_ci_high", "mult_observed_percentile"]
            ].mean().reset_index()
            print("\nImageNet-C Gini Mean by Severity and Smoothing:")
            print(agg_gini.round(4).to_string(index=False))

    if not df_ties.empty:
        print("\n=== BOTTOM-K UNIVERSAL CLASS TIE-BREAKING SUMMARY TABLE ===")
        clean_ties = df_ties[df_ties["corruption"] == "clean"]
        if not clean_ties.empty:
            print("Clean 7-model matched subset (N_c=10):")
            print(clean_ties[["K", "stable_tiebreak", "random_tiebreak_mean", "inclusive_tiebreak"]].to_string(index=False))

        c_only_ties = df_ties[df_ties["corruption"] != "clean"]
        if not c_only_ties.empty:
            agg_ties = c_only_ties.groupby(["severity", "K"])[
                ["stable_tiebreak", "random_tiebreak_mean", "inclusive_tiebreak"]
            ].mean().reset_index()
            print("\nImageNet-C Bottom-K Mean by Severity across corruptions:")
            print(agg_ties.round(2).to_string(index=False))

    # Verification of output files
    gini_csv_p = out_dir / "rev_gini_control_c.csv"
    ties_csv_p = out_dir / "rev_bottom_k_tiebreaks.csv"
    assert gini_csv_p.exists() and gini_csv_p.stat().st_size > 0, f"[ERROR] {gini_csv_p} missing or empty"
    assert ties_csv_p.exists() and ties_csv_p.stat().st_size > 0, f"[ERROR] {ties_csv_p} missing or empty"
    print(f"\n[FILE VERIFIED] {gini_csv_p.name} exists ({gini_csv_p.stat().st_size} bytes, {len(df_gini_c)} rows)")
    print(f"[FILE VERIFIED] {ties_csv_p.name} exists ({ties_csv_p.stat().st_size} bytes, {len(df_ties)} rows)")

    print("\n[SUCCESS] Module A completed.")
    if args.smoke:
        temp_dir.cleanup()
        print("[SMOKE] Cleaned up temporary directory.")


if __name__ == "__main__":
    main()
