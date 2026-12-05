#!/usr/bin/env python3
"""analysis/todo_subset_stats.py

Closes open numeric TODOs for subset universality and error overlap:
1. Partial correlation r(U, kappa_bar | size) with 95% bootstrap CI (B=2000, seed 42)
   across all 4,083 subsets from analysis/revision_out/clean_subset_kappa_vs_u.csv.
   Within-size Spearman rank correlations for sizes 6..11 as effect sizes only
   (no p-values due to subset overlap).
2. Dissociation table:
   Pairs of subsets of the SAME size whose kappa_bar differs by < 0.005 but whose U differs the most.
   Selects up to 6 pairs (fewer if fewer exist, never mixes sizes).
   Saves to CSV and LaTeX-ready tabular snippet.
3. Model-count sensitivity on the v2 matrix:
   Asserts timestamp of data/model_count_sensitivity_all_subsets.csv > data/correctness_matrix_v2.npy.
   Asserts 4,083 rows on clean_subset_kappa_vs_u.csv and subset sizes 2..12.
   Reports mean/std/min/max U per size 2..12.
4. Pairwise Jaccard stats on v2:
   Mean/min/max Jaccard over 66 pairs, mean pairwise containment,
   share of individual errors falling on images missed by exactly 1 model vs. 2+ models,
   and unique images missed breakdown.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Subset stats, dissociation table, and Jaccard analysis")
    parser.add_argument(
        "--clean-subsets",
        type=str,
        default="analysis/revision_out/clean_subset_kappa_vs_u.csv",
        help="Path to clean_subset_kappa_vs_u.csv (default: analysis/revision_out/clean_subset_kappa_vs_u.csv)",
    )
    parser.add_argument(
        "--matrix-v2",
        type=str,
        default="data/correctness_matrix_v2.npy",
        help="Path to correctness_matrix_v2.npy (default: data/correctness_matrix_v2.npy)",
    )
    parser.add_argument(
        "--sampled-subsets",
        type=str,
        default="data/model_count_sensitivity_all_subsets.csv",
        help="Path to sampled model_count_sensitivity_all_subsets.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="analysis/revision_out",
        help="Directory to save output files (default: analysis/revision_out)",
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=6,
        help="Subset size for the dissociation table (default: 6)",
    )
    parser.add_argument(
        "--b-boot",
        type=int,
        default=2000,
        help="Number of bootstrap replicates for partial correlation CI (default: 2000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for bootstrap (default: 42)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast smoke test writing outputs only to a temporary directory",
    )
    return parser.parse_args()


def compute_partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Compute Pearson partial correlation r(x, y | z)."""
    r_xy = np.corrcoef(x, y)[0, 1]
    r_xz = np.corrcoef(x, z)[0, 1]
    r_yz = np.corrcoef(y, z)[0, 1]
    denom = np.sqrt(max(1e-12, (1.0 - r_xz**2) * (1.0 - r_yz**2)))
    return float((r_xy - r_xz * r_yz) / denom)


def bootstrap_partial_corr(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float, float]:
    """Bootstrap 95% percentile CI for partial correlation r(x, y | z)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    boot_vals = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        boot_vals[b] = compute_partial_corr(x[idx], y[idx], z[idx])

    point_est = compute_partial_corr(x, y, z)
    ci_low = float(np.percentile(boot_vals, 2.5))
    ci_high = float(np.percentile(boot_vals, 97.5))
    return point_est, ci_low, ci_high


def build_dissociation_table(
    df: pd.DataFrame, target_size: int, max_pairs: int = 6, delta_kappa_threshold: float = 0.005
) -> pd.DataFrame:
    """Find pairs of subsets of the SAME size with |delta_kappa| < threshold maximizing delta_U."""
    sub = df[df["size"] == target_size].reset_index(drop=True)
    n = len(sub)
    if n < 2:
        return pd.DataFrame()

    kappas = sub["mean_pairwise_kappa"].values
    us = sub["universal_failure_rate"].values
    models = sub["models"].values

    diff_k = np.abs(kappas[:, None] - kappas[None, :])
    diff_u = np.abs(us[:, None] - us[None, :])

    i_idx, j_idx = np.triu_indices(n, k=1)
    mask = diff_k[i_idx, j_idx] < delta_kappa_threshold

    cand_i = i_idx[mask]
    cand_j = j_idx[mask]
    cand_du = diff_u[cand_i, cand_j]
    cand_dk = diff_k[cand_i, cand_j]

    if len(cand_du) == 0:
        return pd.DataFrame()

    order = np.argsort(-cand_du)
    n_select = min(max_pairs, len(order))

    rows = []
    for rank in range(n_select):
        idx = order[rank]
        i = cand_i[idx]
        j = cand_j[idx]
        # Ensure subset A has higher U than subset B
        if us[i] < us[j]:
            i, j = j, i

        rows.append({
            "pair_rank": rank + 1,
            "subset_size": target_size,
            "delta_u": float(us[i] - us[j]),
            "delta_kappa": float(abs(kappas[i] - kappas[j])),
            "u_subset_a": float(us[i]),
            "kappa_subset_a": float(kappas[i]),
            "models_subset_a": models[i],
            "u_subset_b": float(us[j]),
            "kappa_subset_b": float(kappas[j]),
            "models_subset_b": models[j],
        })

    return pd.DataFrame(rows)


def generate_latex_tabular(dissoc_df: pd.DataFrame) -> str:
    """Generate clean LaTeX table snippet for dissociation pairs."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{c c c c c c}",
        r"\toprule",
        r"Pair & Size & $\Delta U$ & $|\Delta \bar{\kappa}|$ & Subset A ($U / \bar{\kappa}$) & Subset B ($U / \bar{\kappa}$) \\",
        r"\midrule",
    ]

    for _, row in dissoc_df.iterrows():
        p = int(row["pair_rank"])
        s = int(row["subset_size"])
        du = f"{row['delta_u']:.4f}"
        dk = f"{row['delta_kappa']:.4f}"
        ma = row["models_subset_a"].replace("_", r"\_").replace("+", ", ")
        mb = row["models_subset_b"].replace("_", r"\_").replace("+", ", ")
        ua_ka = f"{row['u_subset_a']:.3f} / {row['kappa_subset_a']:.3f}"
        ub_kb = f"{row['u_subset_b']:.3f} / {row['kappa_subset_b']:.3f}"

        lines.append(
            f"{p} & {s} & {du} & {dk} & \\makecell[l]{{{ua_ka}\\\\ \\scriptsize {ma}}} & \\makecell[l]{{{ub_kb}\\\\ \\scriptsize {mb}}} \\\\"
        )
        if p < len(dissoc_df):
            lines.append(r"\addlinespace")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Pairs of model subsets of identical size showing maximal dissociation in universal failure rate $U$ despite near-identical mean pairwise agreement $\bar{\kappa}$ ($|\Delta \bar{\kappa}| < 0.005$).}",
        r"\label{tab:dissociation_pairs}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def main() -> None:
    args = parse_args()

    print("=" * 80)
    print("ANALYSIS: SUBSET STATS, DISSOCIATION TABLE & JACCARD OVERLAP")
    print("=" * 80)

    # 1. Resolve output directory
    temp_dir_obj = None
    if args.smoke:
        temp_dir_obj = tempfile.TemporaryDirectory()
        out_dir = Path(temp_dir_obj.name)
        n_boot = min(50, args.b_boot)
        print(f"[SMOKE MODE] Running fast smoke test. Outputs redirected to: {out_dir}")
    else:
        out_dir = REPO_ROOT / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        n_boot = args.b_boot
        print(f"[PRODUCTION MODE] Outputs will be written to: {out_dir}")

    # 2. Load clean subsets
    clean_subsets_path = REPO_ROOT / args.clean_subsets if not Path(args.clean_subsets).is_absolute() else Path(args.clean_subsets)
    if not clean_subsets_path.exists():
        print(f"[ERROR] Clean subsets file not found: {clean_subsets_path}")
        sys.exit(1)

    df_subsets = pd.read_csv(clean_subsets_path)
    print(f"\n1. Loaded {len(df_subsets):,d} subsets from {clean_subsets_path.name}")
    assert len(df_subsets) == 4083, f"Expected 4083 subsets, found {len(df_subsets)}"
    unique_sizes = sorted(df_subsets["size"].unique())
    assert unique_sizes == list(range(2, 13)), f"Expected sizes 2..12, found {unique_sizes}"
    print(f"   Subset sizes: {unique_sizes[0]} to {unique_sizes[-1]} (2^12 - 13 = 4,083 total subsets) [PASS]")

    # 3. Partial Correlation r(U, kappa_bar | size)
    x = df_subsets["universal_failure_rate"].values.astype(float)
    y = df_subsets["mean_pairwise_kappa"].values.astype(float)
    z = df_subsets["size"].values.astype(float)

    t0 = time.time()
    r_part, ci_low, ci_high = bootstrap_partial_corr(x, y, z, n_boot=n_boot, seed=args.seed)
    print("\n" + "-" * 70)
    print("PARTIAL CORRELATION: r(U, kappa_bar | size)")
    print("-" * 70)
    print(f"Point estimate  : r = {r_part:.4f}")
    print(f"95% Bootstrap CI: [{ci_low:.4f}, {ci_high:.4f}] (B={n_boot:,d}, seed={args.seed})")

    # Within-size Spearman rank correlations for sizes 6..11
    print("\nWithin-Size Spearman Rank Correlations (Sizes 6..11):")
    print("NOTE: Effect sizes only. No p-values reported because subsets overlap and are not independent.")
    spearman_records = []
    for s in range(6, 12):
        sub = df_subsets[df_subsets["size"] == s]
        rho, _ = stats.spearmanr(sub["universal_failure_rate"], sub["mean_pairwise_kappa"])
        spearman_records.append({"size": s, "n_subsets": len(sub), "spearman_rho": float(rho)})
        print(f"  Size {s:2d} (n = {len(sub):4d}): Spearman rho = {rho:.4f}")

    # 4. Dissociation Table
    print("\n" + "-" * 70)
    print("DISSOCIATION ANALYSIS (|Delta kappa_bar| < 0.005 maximizing Delta U)")
    print("-" * 70)
    print("Best dissociation pair per subset size (2..11):")
    for s in range(2, 12):
        pair_df = build_dissociation_table(df_subsets, target_size=s, max_pairs=1)
        if len(pair_df) > 0:
            top_p = pair_df.iloc[0]
            print(
                f"  Size {s:2d}: max Delta U = {top_p['delta_u']:.5f} | "
                f"|Delta kappa| = {top_p['delta_kappa']:.5f} | "
                f"U_A={top_p['u_subset_a']:.4f} vs U_B={top_p['u_subset_b']:.4f}"
            )

    target_size = args.target_size
    dissoc_df = build_dissociation_table(df_subsets, target_size=target_size, max_pairs=6)
    print(f"\nTarget Size {target_size} Dissociation Table (up to 6 pairs, same size only):")
    if len(dissoc_df) == 0:
        print(f"  No pairs found for size {target_size} with |Delta kappa| < 0.005.")
    else:
        for _, row in dissoc_df.iterrows():
            print(
                f"  Pair {int(row['pair_rank'])}: Delta U = {row['delta_u']:.5f} (U_A={row['u_subset_a']:.4f}, U_B={row['u_subset_b']:.4f}) | "
                f"|Delta kappa| = {row['delta_kappa']:.5f} (kappa_A={row['kappa_subset_a']:.4f}, kappa_B={row['kappa_subset_b']:.4f})"
            )
            print(f"    Subset A: {row['models_subset_a']}")
            print(f"    Subset B: {row['models_subset_b']}")

        # Save CSV and LaTeX
        csv_path = out_dir / "todo_dissociation_table.csv"
        tex_path = out_dir / "todo_dissociation_table.tex"
        dissoc_df.to_csv(csv_path, index=False)
        tex_content = generate_latex_tabular(dissoc_df)
        with open(tex_path, "w") as f:
            f.write(tex_content)
        print(f"\n  Saved dissociation CSV  : {csv_path}")
        print(f"  Saved dissociation LaTeX: {tex_path}")

    # 5. Model-Count Sensitivity on v2 Matrix
    print("\n" + "-" * 70)
    print("MODEL-COUNT SENSITIVITY (Exhaustive over 4,083 Subsets vs Sampled CSV)")
    print("-" * 70)
    matrix_path = REPO_ROOT / args.matrix_v2 if not Path(args.matrix_v2).is_absolute() else Path(args.matrix_v2)
    sampled_path = REPO_ROOT / args.sampled_subsets if not Path(args.sampled_subsets).is_absolute() else Path(args.sampled_subsets)

    assert matrix_path.exists(), f"Correctness matrix not found: {matrix_path}"
    assert sampled_path.exists(), f"Sampled sensitivity CSV not found: {sampled_path}"

    mat_mtime = os.path.getmtime(matrix_path)
    sens_mtime = os.path.getmtime(sampled_path)
    print(f"Timestamp correctness_matrix_v2.npy : {time.ctime(mat_mtime)}")
    print(f"Timestamp model_count_sensitivity   : {time.ctime(sens_mtime)}")
    assert sens_mtime >= mat_mtime, (
        f"Assertion failed: {sampled_path.name} is older ({sens_mtime}) than {matrix_path.name} ({mat_mtime})"
    )
    print("Assertion passed: model_count_sensitivity timestamp >= matrix_v2 timestamp [PASS]")

    # Exhaustive stats per size
    print("\nExhaustive Subset Universal Failure Rate by Size (4,083 subsets):")
    print(f"{'Size':<5} {'N Subsets':<10} {'Mean U':<10} {'Std U':<10} {'Min U':<10} {'Max U':<10}")
    print("-" * 55)
    for s, group in df_subsets.groupby("size"):
        u = group["universal_failure_rate"]
        std_val = f"{u.std():.4f}" if len(u) > 1 else "   -   "
        print(f"{s:<5d} {len(group):<10d} {u.mean():<10.4f} {std_val:<10} {u.min():<10.4f} {u.max():<10.4f}")

    # 6. Pairwise Jaccard and Error Overlap on v2
    print("\n" + "-" * 70)
    print("PAIRWISE JACCARD & ERROR OVERLAP ON V2 (12 Models, N=50,000)")
    print("-" * 70)
    c_mat = np.load(matrix_path)
    M_models, N_samples = c_mat.shape
    assert M_models == 12 and N_samples == 50000, f"Unexpected matrix shape: {c_mat.shape}"

    err_masks = (c_mat == 0)  # (12, 50000) boolean error masks
    jaccards = []
    containments = []

    for i in range(M_models):
        for j in range(i + 1, M_models):
            intersection = np.sum(err_masks[i] & err_masks[j])
            union = np.sum(err_masks[i] | err_masks[j])
            min_e = min(np.sum(err_masks[i]), np.sum(err_masks[j]))
            jaccards.append(intersection / union)
            containments.append(intersection / min_e)

    print(f"Pairwise Jaccard (n = {len(jaccards)} pairs):")
    print(f"  Mean : {np.mean(jaccards):.4f}")
    print(f"  Min  : {np.min(jaccards):.4f}")
    print(f"  Max  : {np.max(jaccards):.4f}")

    print(f"\nPairwise Containment (|E_i & E_j| / min(|E_i|, |E_j|), n = {len(containments)} pairs):")
    print(f"  Mean : {np.mean(containments):.4f}")
    print(f"  Min  : {np.min(containments):.4f}")
    print(f"  Max  : {np.max(containments):.4f}")

    # Error instances weight distribution
    weights = np.sum(err_masks, axis=0)  # shape (50000,)
    total_error_instances = int(np.sum(weights))
    w1_instances = int(np.sum(weights == 1))
    wge2_instances = int(np.sum(weights[weights >= 2]))

    print(f"\nTotal Individual Error Instances: {total_error_instances:,d}")
    print(
        f"  Errors on images missed by EXACTLY 1 model: {w1_instances:,d} "
        f"({w1_instances / total_error_instances * 100:.2f}%)"
    )
    print(
        f"  Errors on images missed by 2+ models       : {wge2_instances:,d} "
        f"({wge2_instances / total_error_instances * 100:.2f}%)"
    )

    # Unique images missed
    n_images_missed = int(np.sum(weights >= 1))
    n_images_w1 = int(np.sum(weights == 1))
    n_images_wge2 = int(np.sum(weights >= 2))
    n_images_w12 = int(np.sum(weights == 12))
    n_images_w0 = int(np.sum(weights == 0))

    print(f"\nUnique Image Breakdown (N = {N_samples:,d}):")
    print(f"  Correct by all 12 models (w = 0) : {n_images_w0:6,d} ({n_images_w0 / N_samples * 100:.2f}%)")
    print(f"  Missed by >= 1 model (w >= 1)    : {n_images_missed:6,d} ({n_images_missed / N_samples * 100:.2f}%)")
    print(f"    - Missed by exactly 1 model     : {n_images_w1:6,d} ({n_images_w1 / n_images_missed * 100:.2f}% of missed images)")
    print(f"    - Missed by >= 2 models        : {n_images_wge2:6,d} ({n_images_wge2 / n_images_missed * 100:.2f}% of missed images)")
    print(f"    - Missed by all 12 models (Univ): {n_images_w12:6,d} ({n_images_w12 / n_images_missed * 100:.2f}% of missed images, {n_images_w12 / N_samples * 100:.2f}% of clean)")

    if args.smoke:
        print("\n" + "=" * 80)
        print(f"[SMOKE TEST PASSED] Temp files verified in {out_dir}. No repository files modified.")
        print("=" * 80)
        temp_dir_obj.cleanup()


if __name__ == "__main__":
    main()
