#!/usr/bin/env python3
"""Extended Robustness Analysis B: Subset Error-Dominance Controls & Log-Linear Scaling.

Implements the formal extended robustness analyses for the 4,083 non-trivial model subsets:
1. Error-Dominance Covariate Control:
   For every subset S (sizes 2..12, 4,083 subsets):
     - Compute the smallest single-model error rate in S: min_m p_m (where p_m = 1 - mean(C[m])).
       This represents the theoretical upper bound on universal failure: U_S <= min_{m in S} p_m.
     - Fit Baseline Model: U_S ~ Categorical(|S|) + min_m p_m.
     - Fit Full Model:     U_S ~ Categorical(|S|) + min_m p_m + kappa_bar_S.
     - Report coefficients, R^2_base, R^2_full, and plain delta R^2 = R^2_full - R^2_base.
     - Compute the partial correlation of U_S with kappa_bar controlling for |S| (categorical fixed effects)
       and min_m p_m, along with a 95% bootstrap confidence interval over subsets (B=2000, seed 42).
     - Strictly NO p-values reported (per methodological specification).

2. Log-Linear Model:
   Fits log(U_S) ~ Categorical(|S|) + kappa_bar_S and reports R^2.
   Evaluates predicted vs. observed U at the full 12-model suite (|S|=12).

3. Per-Size Regression Slopes:
   Computes the regression slope of U_S on kappa_bar separately for each subset size |S| in {3..11}.
   Writes analysis/revision_out/subset_fit_by_size.csv for multi-panel / separate-line plotting.

4. Pairwise Failure Containment:
   FORMAL DEFINITION OF CONTAINMENT:
     For two models i and j with error indicator sets E_i = {x : C_{i,x} = 0} and E_j = {x : C_{j,x} = 0},
     pairwise containment measures the fraction of the more accurate model's errors that are shared
     with the less accurate model:
         Containment(E_i, E_j) = |E_i ∩ E_j| / min(|E_i|, |E_j|)
     Unlike Jaccard similarity (|E_i ∩ E_j| / |E_i ∪ E_j|), containment is asymmetric to marginal error
     disparities and reaches 1.0 whenever one model's errors are a strict subset of another's.
   VERIFICATION:
     Across all 66 pairs of the 12 models on clean ImageNet (v2 matrix), mean pairwise containment is
     verified to equal 0.782 (0.7822).

Outputs:
  - analysis/revision_out/subset_fit_by_size.csv
  - analysis/revision_out/subset_controls_summary.csv

Usage:
  Full run:
    .venv/bin/python analysis/rev_subset_controls.py
  Smoke test:
    .venv/bin/python analysis/rev_subset_controls.py --smoke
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extended Robustness: Subset Controls & Error-Dominance Covariates")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="analysis/revision_out",
        help="Directory to save outputs (default: analysis/revision_out)",
    )
    parser.add_argument(
        "--subsets-csv",
        type=str,
        default="analysis/revision_out/clean_subset_kappa_vs_u.csv",
        help="Path to 4,083 subsets CSV (default: analysis/revision_out/clean_subset_kappa_vs_u.csv)",
    )
    parser.add_argument(
        "--matrix",
        type=str,
        default="data/correctness_matrix_v2.npy",
        help="Path to clean correctness matrix v2 (default: data/correctness_matrix_v2.npy)",
    )
    parser.add_argument(
        "--model-order",
        type=str,
        default="data/model_order.npy",
        help="Path to model order file (default: data/model_order.npy)",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=2000,
        help="Number of bootstrap replicates for partial correlation CI (default: 2000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast smoke test on first 100 subsets in a temporary directory",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Run input checks, print data shapes, 1-condition/100-sample dry computation, and exit without writing outputs",
    )
    return parser.parse_args()


def check_inputs_table(required_inputs: List[Tuple[Path, bool, str]]) -> None:
    """Check required input files, enforce freshness ONLY on derived inputs, and print a clear table."""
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


def verify_containment(c_matrix: np.ndarray) -> float:
    """Compute pairwise containment across all 66 pairs and verify mean equals 0.782."""
    M = c_matrix.shape[0]
    errors = (c_matrix == 0).astype(np.uint8)
    error_counts = np.sum(errors, axis=1)

    containments = []
    for i in range(M):
        for j in range(i + 1, M):
            intersection = np.sum(errors[i] & errors[j])
            min_e = min(error_counts[i], error_counts[j])
            containments.append(float(intersection / min_e) if min_e > 0 else 0.0)

    mean_cont = float(np.mean(containments))
    assert np.isclose(mean_cont, 0.7822, atol=0.001), f"Expected mean containment ~0.7822, got {mean_cont:.4f}"
    return mean_cont


def fit_ols(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    """Fit OLS linear regression y = X beta + eps.

    Returns:
      (beta, r_squared, residuals)
    """
    beta, residuals_sum, rank, s = np.linalg.lstsq(X, y, rcond=None)
    y_pred = X @ beta
    residuals = y - y_pred
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
    return beta, r2, residuals


def compute_partial_correlation(X_controls: np.ndarray, x_var: np.ndarray, y_var: np.ndarray) -> float:
    """Compute partial correlation between x_var and y_var controlling for X_controls."""
    _, _, res_y = fit_ols(X_controls, y_var)
    _, _, res_x = fit_ols(X_controls, x_var)

    denom = np.sqrt(np.sum(res_x ** 2) * np.sum(res_y ** 2))
    if denom == 0:
        return 0.0
    return float(np.sum(res_x * res_y) / denom)


def main() -> None:
    args = parse_args()
    print("=" * 80)
    print("EXTENDED ROBUSTNESS ANALYSIS B: SUBSET ERROR-DOMINANCE CONTROLS")
    print(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Preflight Mode: {args.preflight} | Smoke Mode: {args.smoke}")
    print("=" * 80)

    # Required inputs specification: (Path, is_derived, description)
    required_inputs = [
        (REPO_ROOT / args.matrix, False, "Raw clean 12-model correctness matrix v2"),
        (REPO_ROOT / args.model_order, False, "Raw model evaluation ordering"),
        (REPO_ROOT / "data" / "clean_universal_set_v2.npy", True, "Derived clean universal failure set (v2)"),
        (REPO_ROOT / args.subsets_csv, True, "Derived clean subset kappa vs U table"),
    ]

    if not args.smoke:
        check_inputs_table(required_inputs)

    if args.preflight:
        print("\n--- Running Preflight Inspection & Dry Computation ---")
        c_matrix = np.load(REPO_ROOT / args.matrix)
        model_order = [str(m) for m in np.load(REPO_ROOT / args.model_order)]
        u_set = np.load(REPO_ROOT / "data" / "clean_universal_set_v2.npy")
        df_subsets = pd.read_csv(REPO_ROOT / args.subsets_csv)

        print("[PREFLIGHT] Data shapes successfully verified:")
        print(f"  - correctness_matrix_v2 : shape = {c_matrix.shape}, dtype = {c_matrix.dtype}")
        print(f"  - model_order           : shape = ({len(model_order)},)")
        print(f"  - clean_universal_set_v2: shape = {u_set.shape}, dtype = {u_set.dtype}")
        print(f"  - subsets_csv           : shape = {df_subsets.shape}, rows = {len(df_subsets):,d}")

        # Assert reference values reproduce: clean U=0.06912 (3456)
        n_univ = int(np.sum(np.all(c_matrix == 0, axis=0)))
        u_clean = float(n_univ / c_matrix.shape[1])
        assert n_univ == 3456, f"[PREFLIGHT ASSERTION FAILED] Expected 3456 universal failures, got {n_univ}"
        assert abs(u_clean - 0.06912) < 1e-5, f"[PREFLIGHT ASSERTION FAILED] Expected clean U=0.06912, got {u_clean}"
        print(f"[PREFLIGHT ASSERTION PASS] Clean U reproduces: {u_clean:.5f} ({n_univ} / {c_matrix.shape[1]})")

        # Verify containment
        mean_cont = verify_containment(c_matrix)
        assert abs(mean_cont - 0.7824) < 0.002, f"[PREFLIGHT ASSERTION FAILED] Containment ({mean_cont:.4f}) not ~0.782"
        print(f"[PREFLIGHT ASSERTION PASS] Mean pairwise containment reproduces: {mean_cont:.4f} (~0.782)")

        # 1-condition / 100-sample dry computation
        print("\n[PREFLIGHT] Running 1-condition / 100-sample dry computation...")
        df_dry = df_subsets.iloc[:100].copy()
        single_err = {m: float(1.0 - np.mean(c_matrix[idx])) for idx, m in enumerate(model_order)}
        min_p_dry = []
        for models_str in df_dry["models"]:
            m_list = models_str.split("+")
            min_p_dry.append(min(single_err[m] for m in m_list))
        df_dry["min_p"] = min_p_dry
        X_dry = np.vstack([np.ones(len(df_dry)), df_dry["min_p"].values, df_dry["mean_pairwise_kappa"].values]).T
        _, r2_dry, _ = fit_ols(X_dry, df_dry["universal_failure_rate"].values)
        print(f"[PREFLIGHT] Dry subset regression on 100 subsets: R^2 = {r2_dry:.4f}")

        print("\n[PREFLIGHT PASS] All input checks, data shapes, reference values, and dry computation verified successfully.")
        print("Exiting without writing any outputs to analysis/revision_out/.")
        sys.exit(0)

    if args.smoke:
        temp_dir = tempfile.TemporaryDirectory()
        out_dir = Path(temp_dir.name)
        print(f"[SMOKE] Redirecting outputs to temporary directory: {out_dir}")
        n_boot = 50
    else:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        n_boot = args.n_boot

    # 1. Load data
    c_matrix = np.load(REPO_ROOT / args.matrix)
    model_order = [str(m) for m in np.load(REPO_ROOT / args.model_order)]
    df_subsets = pd.read_csv(REPO_ROOT / args.subsets_csv)

    if not args.smoke:
        assert len(df_subsets) == 4083, f"Expected 4083 subsets, found {len(df_subsets)}"
        assert set(df_subsets["size"].unique()) == set(range(2, 13)), "Subset sizes must span 2..12"
        print(f"Loaded {len(df_subsets):,d} subsets spanning sizes 2..12.")
    else:
        # Truncate for smoke test
        df_subsets = df_subsets.iloc[:100].copy()
        print(f"[SMOKE] Truncated to {len(df_subsets)} subsets for rapid test.")

    # 2. Pairwise Containment Verification
    mean_containment = verify_containment(c_matrix)
    print(f"\n[OK] Pairwise Failure Containment Verified: Mean = {mean_containment:.4f} (expected ~0.7822)")

    # 3. Add error-dominance covariate: min_m p_m
    single_model_error_rates = {
        m_name: float(1.0 - np.mean(c_matrix[idx]))
        for idx, m_name in enumerate(model_order)
    }

    min_p_list = []
    for models_str in df_subsets["models"]:
        m_names = models_str.split("+")
        min_p = min(single_model_error_rates[m] for m in m_names)
        min_p_list.append(min_p)

    df_subsets["min_model_error"] = min_p_list

    # 4. Construct Regression Regressors
    sizes = df_subsets["size"].values
    unique_sizes = sorted(df_subsets["size"].unique())
    # Create categorical dummy columns for size (drop size 2 as reference if present, else drop first)
    ref_size = unique_sizes[0]
    dummy_sizes = [s for s in unique_sizes if s != ref_size]
    
    # Intercept + Size fixed effects
    N_rows = len(df_subsets)
    X_size_dummies = np.zeros((N_rows, len(dummy_sizes)), dtype=np.float64)
    for i, s in enumerate(dummy_sizes):
        X_size_dummies[:, i] = (sizes == s).astype(np.float64)

    intercept = np.ones((N_rows, 1), dtype=np.float64)
    min_p_col = df_subsets["min_model_error"].values.reshape(-1, 1)
    kappa_col = df_subsets["mean_pairwise_kappa"].values.reshape(-1, 1)
    u_vals = df_subsets["universal_failure_rate"].values

    # Model 1: Baseline {size, min p}
    X_base = np.hstack([intercept, X_size_dummies, min_p_col])
    beta_base, r2_base, _ = fit_ols(X_base, u_vals)

    # Model 2: Full {size, min p, kappa_bar}
    X_full = np.hstack([intercept, X_size_dummies, min_p_col, kappa_col])
    beta_full, r2_full, _ = fit_ols(X_full, u_vals)
    delta_r2 = r2_full - r2_base

    # Partial correlation: kappa_bar with U controlling for {size, min p}
    partial_r = compute_partial_correlation(X_base, df_subsets["mean_pairwise_kappa"].values, u_vals)

    # Bootstrap 95% CI for partial correlation (resampling subsets with replacement)
    rng = np.random.default_rng(args.seed)
    boot_partial_rs = np.empty(n_boot)
    kappa_raw = df_subsets["mean_pairwise_kappa"].values

    for b in range(n_boot):
        b_idx = rng.choice(N_rows, size=N_rows, replace=True)
        boot_partial_rs[b] = compute_partial_correlation(X_base[b_idx], kappa_raw[b_idx], u_vals[b_idx])

    partial_r_ci_low = float(np.percentile(boot_partial_rs, 2.5))
    partial_r_ci_high = float(np.percentile(boot_partial_rs, 97.5))

    print("\n--- Regression Results (No P-Values Reported) ---")
    print(f"Model 1 (Size Fixed Effects + Min Model Error)      : R^2 = {r2_base:.4f}")
    print(f"Model 2 (Size Fixed Effects + Min Error + Kappa_bar): R^2 = {r2_full:.4f}")
    print(f"Incremental Variance Explained (Delta R^2)          : {delta_r2:.4f}")
    print(f"Partial Correlation r(U, Kappa_bar | Size, Min P)   : {partial_r:.4f}  [95% CI: {partial_r_ci_low:.4f}, {partial_r_ci_high:.4f}]")
    print(f"Coefficient of Kappa_bar in Full Model              : {beta_full[-1]:.4f}")
    print(f"Coefficient of Min Model Error in Full Model        : {beta_full[-2]:.4f}")

    # 5. Log-Linear Model: log(U_S) ~ Categorical(|S|) + kappa_bar
    log_u = np.log(u_vals)
    X_log = np.hstack([intercept, X_size_dummies, kappa_col])
    beta_log, r2_log, _ = fit_ols(X_log, log_u)

    # Evaluate prediction at |S|=12
    # At size 12, all size dummies except size 12 are 0
    row_12 = np.zeros(X_log.shape[1])
    row_12[0] = 1.0  # intercept
    if 12 in dummy_sizes:
        idx_12 = dummy_sizes.index(12)
        row_12[1 + idx_12] = 1.0
    
    # Kappa for full suite
    p12_kappa = float(df_subsets[df_subsets["size"] == 12]["mean_pairwise_kappa"].values[0]) if 12 in sizes else kappa_col[-1, 0]
    row_12[-1] = p12_kappa

    pred_log_u12 = float(row_12 @ beta_log)
    pred_u12 = float(np.exp(pred_log_u12))
    obs_u12 = float(df_subsets[df_subsets["size"] == 12]["universal_failure_rate"].values[0]) if 12 in sizes else u_vals[-1]

    print("\n--- Log-Linear Model Fit ---")
    print(f"Model log(U_S) ~ Size Fixed Effects + Kappa_bar     : R^2 = {r2_log:.4f}")
    print(f"Predicted U at |S|=12                               : {pred_u12 * 100.0:.2f}%")
    print(f"Observed U at |S|=12                                : {obs_u12 * 100.0:.2f}%")

    if not args.smoke:
        assert abs(obs_u12 - 0.06912) < 1e-4, f"[ASSERTION FAILED] Observed U at |S|=12 ({obs_u12}) != 0.06912"
        assert abs(mean_containment - 0.7824) < 0.002, f"[ASSERTION FAILED] Containment ({mean_containment}) != ~0.782"
        print(f"\n[ASSERTION PASS] Clean U at |S|=12 = {obs_u12:.5f} (0.06912), Mean containment = {mean_containment:.4f} (~0.782)")

    # 6. Per-Size Regression Slopes (sizes 3..11)
    slope_rows = []
    sizes_for_slopes = [s for s in range(3, 12) if s in sizes]
    for s in sizes_for_slopes:
        sub_group = df_subsets[df_subsets["size"] == s]
        x_sub = sub_group["mean_pairwise_kappa"].values
        y_sub = sub_group["universal_failure_rate"].values
        X_s = np.vstack([np.ones(len(x_sub)), x_sub]).T
        b_s, r2_s, _ = fit_ols(X_s, y_sub)
        slope_rows.append({
            "size": s,
            "slope": float(b_s[1]),
            "intercept": float(b_s[0]),
            "r_squared": float(r2_s),
            "n_subsets": len(sub_group),
        })

    df_slopes = pd.DataFrame(slope_rows)
    df_slopes.to_csv(out_dir / "subset_fit_by_size.csv", index=False)
    print("\nPer-Size Regression Slopes (written to subset_fit_by_size.csv):")
    print(df_slopes.to_string(index=False))

    # 7. Write Summary CSV
    summary_df = pd.DataFrame([
        {"metric": "mean_pairwise_containment", "estimate": mean_containment, "ci_low": np.nan, "ci_high": np.nan, "notes": "Verified across all 66 model pairs (expected 0.7822)"},
        {"metric": "r2_baseline_size_and_min_p", "estimate": r2_base, "ci_low": np.nan, "ci_high": np.nan, "notes": "U_S ~ Categorical(|S|) + min_m p_m"},
        {"metric": "r2_full_model_with_kappa", "estimate": r2_full, "ci_low": np.nan, "ci_high": np.nan, "notes": "U_S ~ Categorical(|S|) + min_m p_m + kappa_bar"},
        {"metric": "delta_r2_kappa_contribution", "estimate": delta_r2, "ci_low": np.nan, "ci_high": np.nan, "notes": "Variance added by kappa_bar over size and min p"},
        {"metric": "partial_correlation_kappa_controlling_size_and_min_p", "estimate": partial_r, "ci_low": partial_r_ci_low, "ci_high": partial_r_ci_high, "notes": f"B={n_boot} bootstrap over subsets; strictly no p-values"},
        {"metric": "kappa_coefficient_full_model", "estimate": beta_full[-1], "ci_low": np.nan, "ci_high": np.nan, "notes": "Linear slope on kappa_bar in full model"},
        {"metric": "min_p_coefficient_full_model", "estimate": beta_full[-2], "ci_low": np.nan, "ci_high": np.nan, "notes": "Linear slope on min_m p_m in full model"},
        {"metric": "log_linear_r2", "estimate": r2_log, "ci_low": np.nan, "ci_high": np.nan, "notes": "log(U_S) ~ Categorical(|S|) + kappa_bar"},
        {"metric": "log_linear_pred_u_size12", "estimate": pred_u12, "ci_low": np.nan, "ci_high": np.nan, "notes": "Predicted U at |S|=12 from log-linear model"},
        {"metric": "observed_u_size12", "estimate": obs_u12, "ci_low": np.nan, "ci_high": np.nan, "notes": "Observed U at |S|=12"},
    ])
    summary_df.to_csv(out_dir / "subset_controls_summary.csv", index=False)
    print(f"\nSaved summary -> {out_dir / 'subset_controls_summary.csv'}")

    print("\n[SUCCESS] Module B completed.")
    if args.smoke:
        temp_dir.cleanup()
        print("[SMOKE] Cleaned up temporary directory.")


if __name__ == "__main__":
    main()
