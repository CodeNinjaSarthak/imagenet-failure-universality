#!/usr/bin/env python3
"""ImageNet-C Class Failure Concentration Control and K-Sweep Analysis.

CRITICAL DOCUMENTATION ON `bottom50_acc_matched_classes`:
---------------------------------------------------------
In earlier revision code (e.g. `analysis/revision_c_analysis.py`), the function
`accuracy_matched_clean_control` generated an accuracy-matched baseline by taking
clean validation predictions and randomly flipping correct predictions to errors
uniformly at random across all 50,000 images until the model error rate reached
the corrupted condition's error rate.

Why `accuracy_matched_clean_control` is flawed:
1. Uniform Error Flipping: Under corruption, models do not fail uniformly across
   all visual domains; errors concentrate in specific vulnerable classes (e.g., fine textures,
   low-contrast objects, camouflage). Uniformly flipping correct predictions across
   all classes artificially suppresses class-level error variance.
2. Flattened Concentration: Because uniform random flipping treats all classes identically,
   the resulting synthetic matrix has an unnaturally low Gini coefficient and high entropy,
   making it an invalid control for class-specific vulnerability.
3. Spurious Class Overlaps: Bottom-K classes selected from uniformly corrupted predictions
   reflect sample-size noise rather than shared perceptual difficulty.

Principled Replacement: Class-Conditional / Permutation Null:
Instead of arbitrary random flipping, the principled statistical null conditions directly
on each model's empirical class error rates:
- Class-Conditional Null: Generates errors independently for each model from
  Bernoulli(p_{m, c}), preserving exact empirical class difficulty while enforcing
  inter-model independence.
- Class-Stratified Permutation Null: Permutes observed error indicators within each class
  across the 10 images of that class independently per model, preserving both total class
  error counts and marginal error rates.

This script implements:
1. Simulation of null concentration metrics (1,000 reps) per condition:
   - Null Gini coefficient
   - Null normalized entropy
   - Null bottom-50 universal classes count (both stable tie-breaking and inclusive thresholding)
2. Bootstrap 95% confidence intervals for observed Gini and bottom-50 counts (B=500, stratified within class).
3. Full K-sweep (K = 10, 25, 50, 100) on clean-matched baseline and all 45 conditions,
   aggregated per corruption severity.

Run:
    python analysis/c_concentration_null_control.py
Smoke test:
    python analysis/c_concentration_null_control.py --smoke
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.nulls import (
    bottom_k_classes,
    bottom_k_sweep,
    class_failure_concentration,
    universal_failure_rate,
)

CORE_MODELS = [
    "resnet50_v1",
    "resnet50_v2",
    "convnext_small",
    "efficientnet_b4",
    "maxvit_t",
    "swin_t",
    "vit_b_16",
]

CORRUPTION_FAMILIES = {
    "blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"],
    "weather": ["frost", "snow", "fog", "brightness"],
    "noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ImageNet-C Concentration Control & K-Sweep")
    parser.add_argument(
        "--data-c-dir",
        type=str,
        default="data/revision_c",
        help="Path to revision_c directory (default: data/revision_c)",
    )
    parser.add_argument(
        "--matrix",
        type=str,
        default="data/correctness_matrix_v2.npy",
        help="Clean correctness matrix (default: data/correctness_matrix_v2.npy)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="analysis/revision_out",
        help="Output directory (default: analysis/revision_out)",
    )
    parser.add_argument(
        "--n-reps",
        type=int,
        default=1000,
        help="Number of null simulation replicates (default: 1000)",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=500,
        help="Number of bootstrap replicates for observed CI (default: 500)",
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
        help="Fast smoke test mode on 2 conditions with small replicates",
    )
    return parser.parse_args()


def compute_gini(counts: np.ndarray) -> float:
    """Compute Gini coefficient for a 1D vector of counts."""
    sorted_counts = np.sort(counts)
    n = len(sorted_counts)
    sum_counts = np.sum(sorted_counts)
    if sum_counts == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2.0 * np.sum(index * sorted_counts)) / (n * sum_counts) - (n + 1.0) / n)


def compute_norm_entropy(counts: np.ndarray) -> float:
    """Compute normalized Shannon entropy in [0, 1]."""
    sum_counts = np.sum(counts)
    num_classes = len(counts)
    if sum_counts == 0:
        return 1.0
    shares = counts / sum_counts
    pos_shares = shares[shares > 0]
    raw_entropy = -np.sum(pos_shares * np.log(pos_shares))
    max_entropy = np.log(num_classes)
    return float(raw_entropy / max_entropy) if max_entropy > 0 else 1.0


def simulate_class_conditional_null(
    p_mc: np.ndarray,
    N_c: int = 10,
    n_reps: int = 1000,
    rng: np.random.Generator | None = None,
) -> Dict[str, np.ndarray]:
    """Simulate independent class-conditional failure distributions across n_reps.

    Args:
        p_mc: (M, K) array of model error rates per class.
        N_c: Number of images per class (default: 10).
        n_reps: Number of Monte Carlo draws.
        rng: Numpy generator.

    Returns:
        Dict of null metric arrays across n_reps:
        - 'u_rate': (n_reps,)
        - 'gini': (n_reps,)
        - 'norm_entropy': (n_reps,)
        - 'bottom50_stable': (n_reps,)
        - 'bottom50_inclusive': (n_reps,)
    """
    if rng is None:
        rng = np.random.default_rng(42)

    M, K = p_mc.shape
    total_samples = K * N_c

    # 1. Universal failure per image has probability prod_{m=1}^M p_{m, c}
    p_univ_c = np.prod(p_mc, axis=0)  # (K,)
    # Counts of universal failures per class across replicates: shape (n_reps, K)
    u_class_sim = rng.binomial(N_c, p_univ_c, size=(n_reps, K))

    # Gini and normalized entropy across reps
    sorted_u = np.sort(u_class_sim, axis=1)
    index = np.arange(1, K + 1)
    sum_u = np.sum(sorted_u, axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        gini_arr = (2.0 * np.sum(index * sorted_u, axis=1)) / (K * sum_u) - (K + 1.0) / K
        gini_arr = np.nan_to_num(gini_arr, nan=0.0)

    norm_ent_arr = np.zeros(n_reps, dtype=np.float64)
    max_entropy = np.log(K)
    for r in range(n_reps):
        counts = u_class_sim[r]
        s = sum_u[r]
        if s > 0:
            p = counts[counts > 0] / float(s)
            norm_ent_arr[r] = -np.sum(p * np.log(p)) / max_entropy
        else:
            norm_ent_arr[r] = 1.0

    u_rate_arr = sum_u / float(total_samples)

    # 2. Bottom-50 classes under class-conditional independence
    # Simulate correct predictions per model: shape (n_reps, M, K)
    correct_sim = rng.binomial(N_c, 1.0 - p_mc, size=(n_reps, M, K))
    acc_sim = correct_sim / float(N_c)

    # Stable tie breaking (first 50 by argsort)
    stable_idx = np.argsort(acc_sim, axis=2, kind="stable")[:, :, :50]
    bottom50_stable = np.zeros(n_reps, dtype=np.int32)
    for r in range(n_reps):
        model_sets = [set(stable_idx[r, m]) for m in range(M)]
        bottom50_stable[r] = len(set.intersection(*model_sets))

    # Inclusive thresholding (all classes <= accuracy at rank 50)
    thresh = np.partition(acc_sim, 49, axis=2)[:, :, 49:50]  # (n_reps, M, 1)
    in_bottom50 = (acc_sim <= thresh)
    univ_inclusive = np.all(in_bottom50, axis=1)  # (n_reps, K)
    bottom50_inclusive = np.sum(univ_inclusive, axis=1)

    return {
        "u_rate": u_rate_arr,
        "gini": gini_arr,
        "norm_entropy": norm_ent_arr,
        "bottom50_stable": bottom50_stable,
        "bottom50_inclusive": bottom50_inclusive,
    }


def bootstrap_observed_concentration(
    C: np.ndarray,
    labels: np.ndarray,
    n_boot: int = 500,
    rng: np.random.Generator | None = None,
) -> Dict[str, Tuple[float, float]]:
    """Compute bootstrap 95% CIs for observed Gini and Bottom-50 counts by resampling images within class."""
    if rng is None:
        rng = np.random.default_rng(42)

    M, N = C.shape
    unique_classes = np.unique(labels)
    K = len(unique_classes)
    N_c = N // K

    # Pre-index images per class: shape (K, N_c)
    # Assumes contiguous or sorted class layout
    class_indices = [np.where(labels == cls)[0] for cls in unique_classes]

    boot_gini = np.zeros(n_boot, dtype=np.float64)
    boot_b50_stable = np.zeros(n_boot, dtype=np.int32)
    boot_b50_incl = np.zeros(n_boot, dtype=np.int32)

    for b in range(n_boot):
        # Sample with replacement within each class
        sampled_idx_list = []
        for idxs in class_indices:
            picks = rng.choice(idxs, size=len(idxs), replace=True)
            sampled_idx_list.append(picks)
        b_idx = np.concatenate(sampled_idx_list)

        C_b = C[:, b_idx]
        l_b = labels[b_idx]

        # Gini of universal failures
        conc = class_failure_concentration(C_b, l_b)
        boot_gini[b] = conc["gini"]

        # Bottom-50 counts
        _, s_stable = bottom_k_classes(C_b, l_b, K=50, ties="stable")
        _, s_incl = bottom_k_classes(C_b, l_b, K=50, ties="inclusive")
        boot_b50_stable[b] = len(s_stable)
        boot_b50_incl[b] = len(s_incl)

    def ci(arr: np.ndarray) -> Tuple[float, float]:
        return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

    return {
        "gini_ci": ci(boot_gini),
        "bottom50_stable_ci": ci(boot_b50_stable),
        "bottom50_inclusive_ci": ci(boot_b50_incl),
    }


def main() -> None:
    args = parse_args()
    data_c_dir = REPO_ROOT / args.data_c_dir if not Path(args.data_c_dir).is_absolute() else Path(args.data_c_dir)
    out_dir = REPO_ROOT / args.output_dir if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("ImageNet-C Class Failure Concentration Control & K-Sweep")
    print(f"Data directory : {data_c_dir}")
    print(f"Output dir     : {out_dir}")
    print(f"Null reps      : {args.n_reps if not args.smoke else 10}")
    print(f"Bootstrap reps : {args.n_boot if not args.smoke else 10}")
    print(f"Smoke test     : {args.smoke}")
    print("=" * 80)

    # 1. Load clean data and subset indices
    data_dir = REPO_ROOT / "data"
    matrix_path = REPO_ROOT / args.matrix if not Path(args.matrix).is_absolute() else Path(args.matrix)
    clean_matrix = np.load(matrix_path)
    val_labels = np.load(data_dir / "imagenet_val_labels.npy")
    model_order = np.load(data_dir / "model_order.npy")

    subset_path = data_c_dir / "subset_idx.npy"
    if not subset_path.exists():
        print(f"[ERROR] subset_idx.npy not found in {data_c_dir}")
        sys.exit(1)
    subset_indices = np.load(subset_path)
    labels = val_labels[subset_indices]
    N = len(labels)
    unique_classes = np.unique(labels)
    K_classes = len(unique_classes)
    N_c = N // K_classes

    # Clean matched baseline on the 7 core models
    model_row_map = {name: int(np.where(model_order == name)[0][0]) for name in CORE_MODELS if name in model_order}
    clean_core_rows = [model_row_map[m] for m in CORE_MODELS]
    C_clean_sub = clean_matrix[clean_core_rows][:, subset_indices]

    clean_u = universal_failure_rate(C_clean_sub)
    clean_conc = class_failure_concentration(C_clean_sub, labels)
    _, clean_b50_stable = bottom_k_classes(C_clean_sub, labels, K=50, ties="stable")
    _, clean_b50_incl = bottom_k_classes(C_clean_sub, labels, K=50, ties="inclusive")
    clean_k_sweep = bottom_k_sweep(C_clean_sub, labels, k_list=(10, 25, 50, 100), ties="stable")

    print(f"\nClean Matched Baseline (7 models, N={N:,d}):")
    print(f"  Clean U: {clean_u*100:.3f}% | Gini: {clean_conc['gini']:.4f} | Norm Entropy: {clean_conc['normalized_entropy']:.4f}")
    print(f"  Bottom-50 Intersection (Stable): {len(clean_b50_stable)} classes | (Inclusive): {len(clean_b50_incl)} classes")
    print(f"  Clean K-Sweep (10/25/50/100): {[clean_k_sweep[k]['intersection_size'] for k in (10, 25, 50, 100)]}")

    rng = np.random.default_rng(args.seed)
    n_reps = 10 if args.smoke else args.n_reps
    n_boot = 10 if args.smoke else args.n_boot

    # Collect condition records and K-sweep records
    condition_records = []
    k_sweep_records = []

    severities = [1, 3, 5]
    total_processed = 0

    for fam, corrs in CORRUPTION_FAMILIES.items():
        for corr in corrs:
            for s in severities:
                if args.smoke and total_processed >= 2:
                    break

                cond_path = data_c_dir / corr / f"s{s}"
                if not cond_path.exists():
                    continue

                # Verify all core models are present
                model_npz = [cond_path / f"{m}.npz" for m in CORE_MODELS]
                if not all(p.exists() for p in model_npz):
                    continue

                total_processed += 1
                t0 = time.time()
                print(f"[{total_processed:2d}/45] Evaluating {fam:<7} {corr:<18} s{s}...", end=" ", flush=True)

                # Load condition matrix C_cond: shape (7, 10000)
                c_rows = []
                for p in model_npz:
                    with np.load(p) as f:
                        c_rows.append(f["correct"])
                C_cond = np.stack(c_rows, axis=0)

                # 1. Observed metrics
                u_obs = universal_failure_rate(C_cond)
                conc_obs = class_failure_concentration(C_cond, labels)
                gini_obs = conc_obs["gini"]
                ent_obs = conc_obs["normalized_entropy"]

                _, b50_s_obs = bottom_k_classes(C_cond, labels, K=50, ties="stable")
                _, b50_i_obs = bottom_k_classes(C_cond, labels, K=50, ties="inclusive")
                b50_s_count = len(b50_s_obs)
                b50_i_count = len(b50_i_obs)

                # Observed K-sweep
                ks_obs = bottom_k_sweep(C_cond, labels, k_list=(10, 25, 50, 100), ties="stable")
                for k in (10, 25, 50, 100):
                    k_sweep_records.append({
                        "family": fam,
                        "corruption": corr,
                        "severity": s,
                        "K": k,
                        "intersection_size": ks_obs[k]["intersection_size"],
                    })

                # 2. Bootstrap CIs for observed metrics
                boot_res = bootstrap_observed_concentration(C_cond, labels, n_boot=n_boot, rng=rng)

                # 3. Compute per-class model error rates p_mc: shape (7, 1000)
                class_map = {cls: idx for idx, cls in enumerate(unique_classes)}
                label_idx = np.array([class_map[lbl] for lbl in labels], dtype=int)
                counts_per_class = np.bincount(label_idx, minlength=K_classes)

                correct_per_class = np.zeros((len(CORE_MODELS), K_classes), dtype=np.float64)
                for m in range(len(CORE_MODELS)):
                    np.add.at(correct_per_class[m], label_idx, C_cond[m])
                p_mc = 1.0 - (correct_per_class / counts_per_class[np.newaxis, :])

                # 4. Simulate Class-Conditional Null (1000 reps)
                null_res = simulate_class_conditional_null(p_mc, N_c=N_c, n_reps=n_reps, rng=rng)

                def null_stats(obs_val: float, null_arr: np.ndarray) -> Dict[str, float]:
                    n_mean = float(np.mean(null_arr))
                    n_std = float(np.std(null_arr))
                    q_low = float(np.percentile(null_arr, 2.5))
                    q_high = float(np.percentile(null_arr, 97.5))
                    z = float((obs_val - n_mean) / n_std) if n_std > 1e-8 else 0.0
                    p_pct = float(np.mean(null_arr >= obs_val) * 100.0)
                    return {
                        "null_mean": n_mean,
                        "null_ci_low": q_low,
                        "null_ci_high": q_high,
                        "z_score": z,
                        "null_percentile": p_pct,
                    }

                stat_gini = null_stats(gini_obs, null_res["gini"])
                stat_ent = null_stats(ent_obs, null_res["norm_entropy"])
                stat_b50_s = null_stats(float(b50_s_count), null_res["bottom50_stable"])
                stat_b50_i = null_stats(float(b50_i_count), null_res["bottom50_inclusive"])

                elapsed = time.time() - t0
                print(f"U={u_obs*100:5.2f}% | Gini: Obs={gini_obs:.3f} vs Null={stat_gini['null_mean']:.3f} (z={stat_gini['z_score']:+.1f}) | B50: Obs={b50_s_count} vs Null={stat_b50_s['null_mean']:.1f} ({elapsed:.1f}s)")

                condition_records.append({
                    "family": fam,
                    "corruption": corr,
                    "severity": s,
                    "u_observed": u_obs,
                    "u_null_mean": float(np.mean(null_res["u_rate"])),
                    "gini_observed": gini_obs,
                    "gini_boot_low": boot_res["gini_ci"][0],
                    "gini_boot_high": boot_res["gini_ci"][1],
                    "gini_null_mean": stat_gini["null_mean"],
                    "gini_null_low": stat_gini["null_ci_low"],
                    "gini_null_high": stat_gini["null_ci_high"],
                    "gini_z_score": stat_gini["z_score"],
                    "entropy_observed": ent_obs,
                    "entropy_null_mean": stat_ent["null_mean"],
                    "entropy_null_low": stat_ent["null_ci_low"],
                    "entropy_null_high": stat_ent["null_ci_high"],
                    "entropy_z_score": stat_ent["z_score"],
                    "bottom50_stable_observed": b50_s_count,
                    "bottom50_stable_boot_low": boot_res["bottom50_stable_ci"][0],
                    "bottom50_stable_boot_high": boot_res["bottom50_stable_ci"][1],
                    "bottom50_stable_null_mean": stat_b50_s["null_mean"],
                    "bottom50_stable_null_low": stat_b50_s["null_ci_low"],
                    "bottom50_stable_null_high": stat_b50_s["null_ci_high"],
                    "bottom50_stable_z": stat_b50_s["z_score"],
                    "bottom50_inclusive_observed": b50_i_count,
                    "bottom50_inclusive_boot_low": boot_res["bottom50_inclusive_ci"][0],
                    "bottom50_inclusive_boot_high": boot_res["bottom50_inclusive_ci"][1],
                    "bottom50_inclusive_null_mean": stat_b50_i["null_mean"],
                    "bottom50_inclusive_null_low": stat_b50_i["null_ci_low"],
                    "bottom50_inclusive_null_high": stat_b50_i["null_ci_high"],
                    "bottom50_inclusive_z": stat_b50_i["z_score"],
                })

            if args.smoke and total_processed >= 2:
                break
        if args.smoke and total_processed >= 2:
            break

    # Save detailed condition results
    df_cond = pd.DataFrame(condition_records)
    out_csv = out_dir / "c_concentration_null_results.csv"
    df_cond.to_csv(out_csv, index=False)
    print(f"\nSaved concentration null results -> {out_csv} ({len(df_cond)} conditions)")

    # Aggregate K-sweep summary
    df_ks = pd.DataFrame(k_sweep_records)
    k_agg = df_ks.groupby(["severity", "K"])["intersection_size"].agg(["mean", "std", "min", "max"]).reset_index()

    # Add clean baseline row
    clean_k_rows = []
    for k in (10, 25, 50, 100):
        clean_k_rows.append({
            "severity": "clean",
            "K": k,
            "mean": clean_k_sweep[k]["intersection_size"],
            "std": 0.0,
            "min": clean_k_sweep[k]["intersection_size"],
            "max": clean_k_sweep[k]["intersection_size"],
        })
    df_clean_k = pd.DataFrame(clean_k_rows)
    df_k_summary = pd.concat([df_clean_k, k_agg], ignore_index=True)

    out_k_csv = out_dir / "c_k_sweep_summary.csv"
    df_k_summary.to_csv(out_k_csv, index=False)
    print(f"Saved K-sweep summary -> {out_k_csv}")

    print("\n" + "=" * 80)
    print("K-SWEEP SUMMARY AGGREGATED PER SEVERITY (7-Model Suite):")
    print("=" * 80)
    print(df_k_summary.to_string(index=False))
    print("=" * 80)


if __name__ == "__main__":
    main()
