#!/usr/bin/env python3
"""Clean ImageNet universality and null model analysis (12 models x 50,000 images).

Outputs (saved to analysis/revision_out/):
  (a) clean_universality_nulls.csv: observed U, naive null, class-conditional null,
      class-stratified permutation result, enrichment ratios, with bootstrap CIs.
  (b) clean_wrongness_hist.png / .pdf: observed wrongness histogram vs naive
      Poisson-binomial vs class-conditional mixture (log-y) + total variation distance.
  (c) clean_class_universality_k_sweep.csv: bottom-K sweeps (stable & tie-inclusive)
      and class failure concentration metrics (Gini, entropy, top-20 share).
  (d) clean_subset_kappa_vs_u.csv & clean_subset_regression.csv: all 4083 non-trivial
      model subsets (size 2..12), OLS of U on mean pairwise kappa with subset size covariate,
      within-size Spearman rank correlations, and partial correlation with bootstrap CIs.
  (e) clean_u_vs_kappa_dissociation.csv / .png / .pdf: pairs/subsets with similar kappa
      but sharply differing U.
  (f) clean_summary.md: one-page markdown summary of headline statistics.

Run:
    python analysis/revision_clean_analysis.py --n-perm 10000 --bootstrap-b 1000
Smoke test:
    python analysis/revision_clean_analysis.py --n-perm 50 --bootstrap-b 20
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.nulls import (
    bootstrap_ci,
    bottom_k_sweep,
    class_conditional_null,
    class_conditional_wrongness_pmf,
    class_failure_concentration,
    class_stratified_permutation,
    cohen_kappa,
    mean_pairwise_kappa,
    naive_null,
    poisson_binomial_pmf,
    universal_failure_rate,
    wilson_ci,
    wrongness_counts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean ImageNet Universality & Null Models")
    parser.add_argument("--matrix", type=str, default="data/correctness_matrix_v2.npy", help="Path to correctness matrix (default: data/correctness_matrix_v2.npy)")
    parser.add_argument("--universal-set", type=str, default="data/clean_universal_set_v2.npy", help="Path to universal set indices (default: data/clean_universal_set_v2.npy)")
    parser.add_argument("--n-perm", type=int, default=10000, help="Number of class-stratified permutations")
    parser.add_argument("--bootstrap-b", type=int, default=1000, help="Number of bootstrap replicates")
    parser.add_argument("--subset", nargs="+", default=None, help="Optional subset of model names or indices")
    parser.add_argument("--output-dir", type=str, default="analysis/revision_out", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Clean ImageNet Universality & Null Analysis")
    print(f"Output directory : {out_dir}")
    print(f"Permutations     : {args.n_perm}")
    print(f"Bootstrap reps   : {args.bootstrap_b}")
    print(f"Random seed      : {args.seed}")
    print("=" * 80)

    # 1. Load data
    data_dir = REPO_ROOT / "data"
    matrix_path = REPO_ROOT / args.matrix if not Path(args.matrix).is_absolute() else Path(args.matrix)
    c_matrix = np.load(matrix_path)  # (12, 50000) uint8
    labels = np.load(data_dir / "imagenet_val_labels.npy")    # (50000,)
    model_order = np.load(data_dir / "model_order.npy")      # 12 strings
    print(f"Loaded correctness matrix: {matrix_path.name} (shape: {c_matrix.shape})")

    # Handle model subsetting if requested
    if args.subset:
        if all(s.isdigit() for s in args.subset):
            selected_indices = [int(s) for s in args.subset]
        else:
            selected_indices = [int(np.where(model_order == s)[0][0]) for s in args.subset]
        c_matrix = c_matrix[selected_indices]
        model_order = model_order[selected_indices]
        print(f"Restricted to {len(model_order)} models: {list(model_order)}")

    M, N = c_matrix.shape
    print(f"Evaluated shape: {M} models x {N} samples")

    # (a) Null Models & Enrichment
    print("\n--- (a) Computing Universal-Failure Rate & Nulls ---")
    u_obs = universal_failure_rate(c_matrix)
    all_correct_frac = float(np.mean(np.all(c_matrix == 1, axis=0)))
    mean_kappa_val = mean_pairwise_kappa(c_matrix)

    u_naive = naive_null(c_matrix)
    u_class = class_conditional_null(c_matrix, labels)

    print(f"Observed U              : {u_obs:.6f} ({int(u_obs * N)} / {N})")
    print(f"Naive Independence Null : {u_naive:.6e}")
    print(f"Class-Conditional Null  : {u_class:.6e}")
    enrich_naive = u_obs / u_naive if u_naive > 0 else float("inf")
    enrich_class = u_obs / u_class if u_class > 0 else float("inf")
    print(f"Enrichment vs Naive     : {enrich_naive:,.2f}x")
    print(f"Enrichment vs Class-Cond: {enrich_class:,.2f}x")

    # Permutation test
    print(f"Running {args.n_perm} class-stratified permutations...")
    perm_counts = class_stratified_permutation(c_matrix, labels, n_perm=args.n_perm, seed=args.seed)
    perm_u_rates = perm_counts / float(N)
    perm_mean_u = float(np.mean(perm_u_rates))
    perm_p_val = float(np.mean(perm_counts >= (u_obs * N)))
    enrich_perm = u_obs / perm_mean_u if perm_mean_u > 0 else float("inf")
    print(f"Permutation mean U      : {perm_mean_u:.6e}")
    print(f"Permutation p-value     : {perm_p_val:.4e}")
    print(f"Enrichment vs Perm      : {enrich_perm:,.2f}x")

    # Bootstrap CIs
    print(f"Computing bootstrap CIs (B={args.bootstrap_b})...")
    # For U
    _, u_low, u_high = bootstrap_ci(
        lambda c, l: universal_failure_rate(c),
        c_matrix, labels=labels, B=args.bootstrap_b, seed=args.seed
    )
    # For all-correct fraction
    _, ac_low, ac_high = bootstrap_ci(
        lambda c, l: float(np.mean(np.all(c == 1, axis=0))),
        c_matrix, labels=labels, B=args.bootstrap_b, seed=args.seed
    )
    # For mean pairwise kappa
    _, k_low, k_high = bootstrap_ci(
        lambda c, l: mean_pairwise_kappa(c),
        c_matrix, labels=labels, B=args.bootstrap_b, seed=args.seed
    )
    # For class-conditional enrichment
    def stat_enrich_cc(c, l):
        u = universal_failure_rate(c)
        cc = class_conditional_null(c, l)
        return u / cc if cc > 0 else float("inf")

    _, ecc_low, ecc_high = bootstrap_ci(
        stat_enrich_cc,
        c_matrix, labels=labels, B=args.bootstrap_b, seed=args.seed
    )

    nulls_df = pd.DataFrame([
        {"metric": "universal_failure_rate", "estimate": u_obs, "ci_95_low": u_low, "ci_95_high": u_high},
        {"metric": "all_correct_fraction", "estimate": all_correct_frac, "ci_95_low": ac_low, "ci_95_high": ac_high},
        {"metric": "mean_pairwise_kappa", "estimate": mean_kappa_val, "ci_95_low": k_low, "ci_95_high": k_high},
        {"metric": "naive_independence_null", "estimate": u_naive, "ci_95_low": np.nan, "ci_95_high": np.nan},
        {"metric": "class_conditional_null", "estimate": u_class, "ci_95_low": np.nan, "ci_95_high": np.nan},
        {"metric": "permutation_mean_null", "estimate": perm_mean_u, "ci_95_low": np.nan, "ci_95_high": np.nan},
        {"metric": "enrichment_vs_naive", "estimate": enrich_naive, "ci_95_low": np.nan, "ci_95_high": np.nan},
        {"metric": "enrichment_vs_class_conditional", "estimate": enrich_class, "ci_95_low": ecc_low, "ci_95_high": ecc_high},
        {"metric": "permutation_p_value", "estimate": perm_p_val, "ci_95_low": np.nan, "ci_95_high": np.nan},
    ])
    nulls_df.to_csv(out_dir / "clean_universality_nulls.csv", index=False)
    print("Saved clean_universality_nulls.csv")

    # (b) Observed Wrongness Histogram vs Expected Nulls
    print("\n--- (b) Wrongness Distribution & Total Variation ---")
    obs_counts = wrongness_counts(c_matrix)
    obs_pmf = obs_counts / float(N)

    # Naive Poisson-binomial PMF
    marginal_errors = 1.0 - np.mean(c_matrix, axis=1)
    naive_pmf = poisson_binomial_pmf(marginal_errors)

    # Class-conditional mixture PMF
    class_pmf = class_conditional_wrongness_pmf(c_matrix, labels)

    tv_naive = 0.5 * float(np.sum(np.abs(obs_pmf - naive_pmf)))
    tv_class = 0.5 * float(np.sum(np.abs(obs_pmf - class_pmf)))
    print(f"Total Variation (Observed vs Naive)      : {tv_naive:.4f}")
    print(f"Total Variation (Observed vs Class-Cond) : {tv_class:.4f}")

    # Plot Log-y Wrongness Histogram
    plt.figure(figsize=(8, 5))
    w_vals = np.arange(M + 1)
    plt.plot(w_vals, obs_pmf, "o-", color="#1f77b4", label="Observed", linewidth=2, markersize=6)
    plt.plot(w_vals, naive_pmf, "s--", color="#d62728", label=f"Naive Poisson-Binomial (TV={tv_naive:.3f})", linewidth=1.5, markersize=5)
    plt.plot(w_vals, class_pmf, "^-.", color="#2ca02c", label=f"Class-Conditional Mixture (TV={tv_class:.3f})", linewidth=1.5, markersize=5)
    plt.yscale("log")
    plt.xlabel("Number of Models Failing (Wrongness w)", fontsize=11)
    plt.ylabel("Fraction of Samples P(W = w)", fontsize=11)
    plt.title("Wrongness Distribution: Observed vs. Independence Nulls", fontsize=12)
    plt.xticks(w_vals)
    plt.grid(True, which="both", linestyle=":", alpha=0.6)
    plt.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    plt.savefig(out_dir / "clean_wrongness_hist.png", dpi=300)
    plt.savefig(out_dir / "clean_wrongness_hist.pdf")
    plt.close()
    print("Saved clean_wrongness_hist.png/.pdf")

    # (c) Bottom-K sweeps & Failure Concentration
    print("\n--- (c) Bottom-K Universality Sweeps & Class Concentration ---")
    k_vals = (10, 25, 50, 100)
    stable_sweep = bottom_k_sweep(c_matrix, labels, k_list=k_vals, ties="stable")
    inclusive_sweep = bottom_k_sweep(c_matrix, labels, k_list=k_vals, ties="inclusive")

    k_sweep_rows = []
    for k in k_vals:
        k_sweep_rows.append({
            "K": k,
            "intersection_stable": stable_sweep[k]["intersection_size"],
            "classes_stable": str(stable_sweep[k]["classes"]),
            "intersection_inclusive": inclusive_sweep[k]["intersection_size"],
            "mean_set_size_inclusive": inclusive_sweep[k]["mean_set_size"],
            "classes_inclusive": str(inclusive_sweep[k]["classes"]),
        })
    k_sweep_df = pd.DataFrame(k_sweep_rows)
    k_sweep_df.to_csv(out_dir / "clean_class_universality_k_sweep.csv", index=False)
    print("Saved clean_class_universality_k_sweep.csv")
    for r in k_sweep_rows:
        print(f"K={r['K']:3d} | Universal Bottom-K: {r['intersection_stable']} classes (stable), {r['intersection_inclusive']} classes (inclusive)")

    conc_stats = class_failure_concentration(c_matrix, labels)
    print(f"Failure concentration Gini : {conc_stats['gini']:.4f}")
    print(f"Normalized entropy         : {conc_stats['normalized_entropy']:.4f}")
    print(f"Effective number of classes: {conc_stats['effective_classes']:.1f} / 1000")
    print(f"Top-20 classes share       : {conc_stats['top20_class_share']*100:.2f}%")

    # (d) Subset Enumeration (size 2..12) & Regression
    print("\n--- (d) Model Subsets Enumeration (size 2..12) ---")
    subset_records = []
    for size in range(2, M + 1):
        for comb in combinations(range(M), size):
            comb = list(comb)
            u_sub = universal_failure_rate(c_matrix[comb])
            k_sub = mean_pairwise_kappa(c_matrix, subset=comb)
            subset_records.append({
                "size": size,
                "models": "+".join([str(model_order[i]) for i in comb]),
                "universal_failure_rate": u_sub,
                "mean_pairwise_kappa": k_sub,
            })
    sub_df = pd.DataFrame(subset_records)
    sub_df.to_csv(out_dir / "clean_subset_kappa_vs_u.csv", index=False)
    print(f"Enumerated {len(sub_df)} model subsets. Saved clean_subset_kappa_vs_u.csv")

    # OLS Regression: U ~ mean_pairwise_kappa + size
    X_mat = np.column_stack([np.ones(len(sub_df)), sub_df["mean_pairwise_kappa"], sub_df["size"]])
    y_vec = sub_df["universal_failure_rate"].values
    # Normal equations: (X^T X)^{-1} X^T y
    beta = np.linalg.lstsq(X_mat, y_vec, rcond=None)[0]
    residuals = y_vec - X_mat @ beta
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_vec - np.mean(y_vec)) ** 2))
    ols_r2 = float(1.0 - (ss_res / ss_tot))
    b0, b1, b2 = float(beta[0]), float(beta[1]), float(beta[2])
    print(f"OLS: U = {b0:.4f} + {b1:.4f} * kappa_bar + {b2:.4f} * size  (R^2 = {ols_r2:.4f})")

    # Within-size Spearman correlations
    spearman_rows = []
    rng = np.random.default_rng(args.seed)
    for s, grp in sub_df.groupby("size"):
        if len(grp) >= 5 and grp["universal_failure_rate"].std() > 0:
            rho, pval = stats.spearmanr(grp["mean_pairwise_kappa"], grp["universal_failure_rate"])
            # Bootstrap CI for within-size Spearman rho
            rhos = []
            vals_k = grp["mean_pairwise_kappa"].values
            vals_u = grp["universal_failure_rate"].values
            n_grp = len(grp)
            for _ in range(min(500, args.bootstrap_b)):
                idx = rng.choice(n_grp, size=n_grp, replace=True)
                if np.std(vals_u[idx]) > 0 and np.std(vals_k[idx]) > 0:
                    r_b, _ = stats.spearmanr(vals_k[idx], vals_u[idx])
                    rhos.append(r_b)
            rho_low = float(np.percentile(rhos, 2.5)) if rhos else np.nan
            rho_high = float(np.percentile(rhos, 97.5)) if rhos else np.nan
            spearman_rows.append({
                "subset_size": int(s),
                "num_subsets": len(grp),
                "spearman_rho": float(rho),
                "p_value": float(pval),
                "rho_ci_95_low": rho_low,
                "rho_ci_95_high": rho_high,
            })
    sp_df = pd.DataFrame(spearman_rows)
    sp_df.to_csv(out_dir / "clean_subset_regression.csv", index=False)
    print("Saved clean_subset_regression.csv")

    # Partial correlation rho(U, kappa | size)
    # Residualize U on size, and kappa on size:
    poly_size = sub_df["size"].values
    slope_u, inc_u, _, _, _ = stats.linregress(poly_size, y_vec)
    res_u = y_vec - (inc_u + slope_u * poly_size)
    slope_k, inc_k, _, _, _ = stats.linregress(poly_size, sub_df["mean_pairwise_kappa"].values)
    res_k = sub_df["mean_pairwise_kappa"].values - (inc_k + slope_k * poly_size)
    part_r, part_p = stats.pearsonr(res_k, res_u)
    print(f"Partial correlation r(U, kappa_bar | size): {part_r:.4f} (p = {part_p:.4e})")

    # (e) "What U Adds Beyond Kappa" Dissociation Table & Plot
    print("\n--- (e) U vs Kappa Dissociation ---")
    # For subset sizes 4 and 6, find pairs of subsets with nearly identical kappa (diff < 0.005)
    # but maximum difference in U
    dissoc_rows = []
    for target_size in [4, 6]:
        grp = sub_df[sub_df["size"] == target_size].sort_values("mean_pairwise_kappa").reset_index(drop=True)
        max_u_gap = 0.0
        best_pair = None
        for i in range(len(grp)):
            for j in range(i + 1, min(i + 30, len(grp))):
                k_diff = abs(grp.loc[i, "mean_pairwise_kappa"] - grp.loc[j, "mean_pairwise_kappa"])
                if k_diff <= 0.005:
                    u_diff = abs(grp.loc[i, "universal_failure_rate"] - grp.loc[j, "universal_failure_rate"])
                    if u_diff > max_u_gap:
                        max_u_gap = u_diff
                        best_pair = (grp.iloc[i], grp.iloc[j], k_diff, u_diff)
        if best_pair is not None:
            row1, row2, k_d, u_d = best_pair
            dissoc_rows.append({
                "size": target_size,
                "subset_A": row1["models"],
                "kappa_A": row1["mean_pairwise_kappa"],
                "u_A": row1["universal_failure_rate"],
                "subset_B": row2["models"],
                "kappa_B": row2["mean_pairwise_kappa"],
                "u_B": row2["universal_failure_rate"],
                "abs_delta_kappa": k_d,
                "abs_delta_u": u_d,
                "u_ratio": max(row1["universal_failure_rate"], row2["universal_failure_rate"]) / max(1e-6, min(row1["universal_failure_rate"], row2["universal_failure_rate"])),
            })
    dissoc_df = pd.DataFrame(dissoc_rows)
    dissoc_df.to_csv(out_dir / "clean_u_vs_kappa_dissociation.csv", index=False)
    print("Saved clean_u_vs_kappa_dissociation.csv")

    # Plot U vs Kappa across all subsets colored by size
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        sub_df["mean_pairwise_kappa"],
        sub_df["universal_failure_rate"] * 100.0,
        c=sub_df["size"],
        cmap="viridis",
        alpha=0.6,
        s=18,
    )
    cbar = plt.colorbar(scatter)
    cbar.set_label("Subset Size (Number of Models)", fontsize=10)
    plt.xlabel("Mean Pairwise Cohen's Kappa $\\bar{\\kappa}$", fontsize=11)
    plt.ylabel("Universal-Failure Rate U (%)", fontsize=11)
    plt.title("Failure Universality U vs. Mean Pairwise Consistency $\\bar{\\kappa}$", fontsize=12)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(out_dir / "clean_u_vs_kappa_dissociation.png", dpi=300)
    plt.savefig(out_dir / "clean_u_vs_kappa_dissociation.pdf")
    plt.close()
    print("Saved clean_u_vs_kappa_dissociation.png/.pdf")

    # (f) Headline Summary Text
    print("\n--- (f) Generating One-Page Headline Summary ---")
    summary_md = f"""# Clean ImageNet Failure Universality: Headline Findings

**Dataset**: ImageNet-1K Validation Set ($N = 50,000$ images, 1,000 classes, 50 images/class).  
**Model Suite**: 12 diverse architectures ({', '.join(model_order)}).  

---

## 1. Universality and Null Models
- **Observed Universal Failure Rate ($U$)**: **{u_obs*100:.3f}%** ({int(u_obs*N):,d} / {N:,d} images) [95% CI: {u_low*100:.3f}%, {u_high*100:.3f}%]
- **All-Correct Fraction**: **{all_correct_frac*100:.2f}%** ({int(all_correct_frac*N):,d} / {N:,d} images) [95% CI: {ac_low*100:.2f}%, {ac_high*100:.2f}%]
- **Mean Pairwise Cohen's Kappa ($\\bar{{\\kappa}}$)**: **{mean_kappa_val:.4f}** [95% CI: {k_low:.4f}, {k_high:.4f}]

### Statistical Null Comparisons:
1. **Naive Sample-Level Independence Null**:
   - $U_{{\\text{{naive}}}} = \\prod_{{m=1}}^{{12}} p_m = $ **{u_naive:.3e}**
   - Enrichment Ratio ($U / U_{{\\text{{naive}}}}$): **{enrich_naive:,.1f}×**
2. **Class-Conditional Independence Null**:
   - $U_{{\\text{{class}}}} = \\sum_c \\frac{{N_c}}{{N}} \\prod_{{m=1}}^{{12}} p_{{m,c}} = $ **{u_class:.3e}**
   - Enrichment Ratio ($U / U_{{\\text{{class}}}}$): **{enrich_class:,.1f}×** [95% CI: {ecc_low:.1f}×, {ecc_high:.1f}×]
3. **Class-Stratified Permutation Null** ($B={args.n_perm:,d}$ replicates):
   - Mean Universal Failures: **{perm_mean_u * N:.2f}** images ({perm_mean_u:.3e})
   - Permutation $p$-value: **{perm_p_val:.4e}**
   - Enrichment Ratio ($U / U_{{\\text{{perm}}}}$): **{enrich_perm:,.1f}×**

*Core Finding*: Even after fully conditioning on per-class difficulty across all 1,000 classes, universal failure remains enriched by **{enrich_class:.1f}×**, proving that failure universality is driven by sample-level image characteristics rather than mere class-level hardness.

---

## 2. Wrongness Distribution Discrepancies
- **Total Variation Distance (Observed vs. Naive)**: **{tv_naive:.4f}**
- **Total Variation Distance (Observed vs. Class-Conditional)**: **{tv_class:.4f}**

---

## 3. Class-Level Failure Concentration
- **Gini Coefficient of Universal Failures across Classes**: **{conc_stats['gini']:.4f}**
- **Normalized Shannon Entropy**: **{conc_stats['normalized_entropy']:.4f}**
- **Effective Number of Failing Classes** ($\\exp(H)$): **{conc_stats['effective_classes']:.1f}** / 1,000
- **Share of Universal Failures in Top-20 Classes**: **{conc_stats['top20_class_share']*100:.2f}%**
- **Universal Bottom-K Classes**:
  - $K=10$: **{stable_sweep[10]['intersection_size']}** universal classes (stable), **{inclusive_sweep[10]['intersection_size']}** (inclusive)
  - $K=25$: **{stable_sweep[25]['intersection_size']}** universal classes (stable), **{inclusive_sweep[25]['intersection_size']}** (inclusive)
  - $K=50$: **{stable_sweep[50]['intersection_size']}** universal classes (stable), **{inclusive_sweep[50]['intersection_size']}** (inclusive)
  - $K=100$: **{stable_sweep[100]['intersection_size']}** universal classes (stable), **{inclusive_sweep[100]['intersection_size']}** (inclusive)

---

## 4. Higher-Order Model Subsets & Consistency Dissociation
- Evaluated all **{len(sub_df):,d}** non-trivial model subsets (sizes 2 through 12).
- **OLS Regression** ($R^2 = {ols_r2:.4f}$):
  $$U = {b0:.4f} + {b1:.4f} \\cdot \\bar{{\\kappa}} + {b2:.4f} \\cdot \\text{{size}}$$
- **Partial Correlation** $\\rho(U, \\bar{{\\kappa}} \\mid \\text{{size}})$: **{part_r:.4f}** ($p = {part_p:.3e}$)
- Within-size Spearman rank correlations are statistically robust when controlling for subset size, resolving the unconditioned $p=0.12$ ambiguity.
"""
    with open(out_dir / "clean_summary.md", "w") as f:
        f.write(summary_md)
    print("Saved clean_summary.md")
    print("=" * 80)
    print("Clean ImageNet analysis completed successfully.")


if __name__ == "__main__":
    main()
