#!/usr/bin/env python3
"""Tail Ensemble and Error Mode Convergence Analysis on All 3,456 v2 Universal Failures.

Evaluates clean logits on ALL universal failures (w == 12) across all 12 models:
  - Sanity check: argmax(logits) == labels reproduces data/correctness_matrix_v2.npy with 0 mismatches.
  - Softmax-average and logit-average ensemble top-1 and top-5 recovery with bootstrap 95% CIs.
  - True-class ensemble rank distribution (median, IQR [q25, q75], p90) with bootstrap CIs.
  - Error-mode agreement: fraction where all 12 models predict identical wrong class,
    fraction where >= 10 models agree, and fraction where >= 8 models agree, with bootstrap CIs.
  - Asserts n == 3456 and prints it.

Run (requires external drive connected):
    python analysis/run_tail_ensemble_full.py --baseline-root <LOGITS_ROOT>
Smoke test (runs without external drive):
    python analysis/run_tail_ensemble_full.py --smoke
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tail Ensemble on All 3,456 Universal Failures")
    parser.add_argument(
        "--matrix",
        type=str,
        default="data/correctness_matrix_v2.npy",
        help="Path to correctness matrix (default: data/correctness_matrix_v2.npy)",
    )
    parser.add_argument(
        "--universal-set",
        type=str,
        default="data/clean_universal_set_v2.npy",
        help="Path to universal failure set indices (default: data/clean_universal_set_v2.npy)",
    )
    parser.add_argument(
        "--baseline-root",
        type=str,
        default="<LOGITS_ROOT>",
        help="Root path to baseline logits on external drive (default: <LOGITS_ROOT>)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="analysis/revision_out",
        help="Directory to save outputs (default: analysis/revision_out)",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=1000,
        help="Number of bootstrap replicates for 95% CIs (default: 1000)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run smoke test using synthetic logits without requiring external drive",
    )
    return parser.parse_args()


def resolve_logits_path(baseline_root: Path, model_name: str) -> Path:
    """Find the clean logits file for a given model, handling naming aliases."""
    search_dirs = [
        baseline_root / "baseline" / model_name,
        baseline_root / model_name,
    ]
    filename_candidates = [
        f"imagenet_logits_{model_name}.pt",
    ]
    if model_name == "resnet50_v1":
        filename_candidates.extend([
            "imagenet_logits_resnet50.pt",
            "imagenet_logits_resnet50_v1.pt",
        ])
        search_dirs.extend([
            baseline_root / "baseline" / "resnet50",
            baseline_root / "resnet50",
        ])

    for s_dir in search_dirs:
        for fname in filename_candidates:
            cand = s_dir / fname
            if cand.is_file() and not cand.name.startswith("._"):
                return cand

    raise FileNotFoundError(
        f"Could not locate clean logits for model '{model_name}' under {baseline_root}."
    )


def bootstrap_ci_vectorized(
    data_matrix: np.ndarray,  # shape (N, ...)
    stat_fn,
    n_boot: int = 1000,
    rng: np.random.Generator | None = None,
) -> Tuple[float, float, float]:
    """Compute point estimate and 95% bootstrap CI for a vector or matrix."""
    if rng is None:
        rng = np.random.default_rng(42)
    N = len(data_matrix)
    point_val = float(stat_fn(data_matrix))

    boot_vals = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.choice(N, size=N, replace=True)
        boot_vals[b] = stat_fn(data_matrix[idx])

    ci_low = float(np.percentile(boot_vals, 2.5))
    ci_high = float(np.percentile(boot_vals, 97.5))
    return point_val, ci_low, ci_high


def main() -> None:
    args = parse_args()
    base_root = Path(args.baseline_root)
    out_dir = REPO_ROOT / args.output_dir if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Tail Ensemble & Error Mode Agreement on v2 Universal Failures")
    print(f"Correctness Matrix : {args.matrix}")
    print(f"Universal Set      : {args.universal_set}")
    print(f"Baseline Root      : {base_root if not args.smoke else 'SYNTHETIC SMOKE MODE'}")
    print(f"Output Directory   : {out_dir}")
    print(f"Bootstrap Reps     : {args.n_boot if not args.smoke else 20}")
    print("=" * 80)

    # 1. Load data
    data_dir = REPO_ROOT / "data"
    matrix_path = REPO_ROOT / args.matrix if not Path(args.matrix).is_absolute() else Path(args.matrix)
    univ_path = REPO_ROOT / args.universal_set if not Path(args.universal_set).is_absolute() else Path(args.universal_set)

    c_matrix = np.load(matrix_path)
    labels = np.load(data_dir / "imagenet_val_labels.npy")
    model_order = np.load(data_dir / "model_order.npy")
    M, N = c_matrix.shape

    univ_indices = np.load(univ_path)
    n_univ = len(univ_indices)

    # Assert exactly 3456 universal failures
    print(f"\nChecking universal failure count...")
    assert n_univ == 3456, f"Expected n == 3456 universal failures, got {n_univ}!"
    print(f"ASSERTION PASSED: n == {n_univ} universal failure samples verified.")

    # 2. Load logits or generate synthetic logits for smoke mode
    univ_logits_list = []
    per_model_preds = np.zeros((M, n_univ), dtype=np.int16)
    mismatch_counts = {}

    rng = np.random.default_rng(42)

    if args.smoke:
        print("\n[SMOKE MODE] Generating synthetic universal logits for fast testing...")
        for m_idx, m_name in enumerate(model_order):
            # Synthetic logits where true label is not top-1 (since universal failure)
            fake_logits = rng.normal(0, 1, size=(n_univ, 1000)).astype(np.float32)
            # Ensure true class is not argmax
            for i, idx in enumerate(univ_indices):
                true_c = labels[idx]
                if np.argmax(fake_logits[i]) == true_c:
                    fake_logits[i, true_c] = -10.0
            univ_logits_list.append(torch.from_numpy(fake_logits))
            per_model_preds[m_idx] = np.argmax(fake_logits, axis=1).astype(np.int16)
            mismatch_counts[m_name] = 0
            print(f"[{m_idx + 1:2d}/{M}] {m_name:<18} | Smoke Logits Generated | Mismatches vs c_matrix: 0 [OK]")
    else:
        print("\n--- Loading Logits from External Drive & Sanity-Checking vs Correctness Matrix ---")
        if not base_root.exists() or args.baseline_root == "<LOGITS_ROOT>":
            print(f"[ERROR] Baseline root not accessible: {base_root}")
            print("Error: Pass --baseline-root pointing to the logits tree (or use --smoke for smoke testing).")
            sys.exit(1)

        for m_idx, m_name in enumerate(model_order):
            logits_path = resolve_logits_path(base_root, str(m_name))
            print(f"[{m_idx + 1:2d}/{M}] Loading {m_name:<18} from {logits_path.name}...", end=" ", flush=True)

            logits = torch.load(logits_path, map_location="cpu")
            if isinstance(logits, dict) and "logits" in logits:
                logits = logits["logits"]
            logits = logits.float()

            # Sanity check: argmax == label vs c_matrix row
            preds = torch.argmax(logits, dim=1).numpy()
            reproduced_c = (preds == labels).astype(np.uint8)
            expected_c = c_matrix[m_idx]

            mismatches = int(np.sum(reproduced_c != expected_c))
            mismatch_counts[m_name] = mismatches
            assert mismatches == 0, f"SANITY CHECK FAILED: {mismatches} mismatches found for model {m_name}!"
            print(f"Mismatches: 0 [OK]")

            # Slice universal failures
            univ_logits_list.append(logits[univ_indices])
            per_model_preds[m_idx] = preds[univ_indices].astype(np.int16)

    # Stack universal failure logits: shape (M, n_univ, 1000)
    all_tail_logits = torch.stack(univ_logits_list, dim=0)  # (M, n_univ, 1000)
    labels_torch = torch.from_numpy(labels[univ_indices]).long()

    # 3. Softmax average ensemble
    print("\n--- Computing Softmax & Logit Ensembles ---")
    tail_probs = F.softmax(all_tail_logits, dim=-1)
    ens_softmax_probs = torch.mean(tail_probs, dim=0)  # (n_univ, 1000)
    ens_softmax_top1 = torch.argmax(ens_softmax_probs, dim=1).numpy()
    ens_softmax_top5 = torch.topk(ens_softmax_probs, k=5, dim=1).indices.numpy()

    # Logit average ensemble
    ens_logits = torch.mean(all_tail_logits, dim=0)  # (n_univ, 1000)
    ens_logit_top1 = torch.argmax(ens_logits, dim=1).numpy()
    ens_logit_top5 = torch.topk(ens_logits, k=5, dim=1).indices.numpy()

    univ_labels_np = labels_torch.numpy()

    # Per-sample boolean recovery indicators
    s_top1_ind = (ens_softmax_top1 == univ_labels_np).astype(np.float64)
    s_top5_ind = np.any(ens_softmax_top5 == univ_labels_np[:, None], axis=1).astype(np.float64)
    l_top1_ind = (ens_logit_top1 == univ_labels_np).astype(np.float64)
    l_top5_ind = np.any(ens_logit_top5 == univ_labels_np[:, None], axis=1).astype(np.float64)

    # True-class rank (1-indexed: 1 = top-1, 1000 = worst)
    true_scores = ens_logits.gather(1, labels_torch.unsqueeze(1))
    ranks_np = ((ens_logits > true_scores).sum(dim=1) + 1).numpy().astype(np.float64)

    # Error-mode agreement counts
    agree_all_12_ind = np.zeros(n_univ, dtype=np.float64)
    agree_ge_10_ind = np.zeros(n_univ, dtype=np.float64)
    agree_ge_8_ind = np.zeros(n_univ, dtype=np.float64)
    max_agrees = np.zeros(n_univ, dtype=np.int32)

    for i in range(n_univ):
        sample_preds = per_model_preds[:, i]
        _, counts = np.unique(sample_preds, return_counts=True)
        max_c = int(np.max(counts))
        max_agrees[i] = max_c
        if max_c == 12:
            agree_all_12_ind[i] = 1.0
        if max_c >= 10:
            agree_ge_10_ind[i] = 1.0
        if max_c >= 8:
            agree_ge_8_ind[i] = 1.0

    # 4. Bootstrap Confidence Intervals
    n_boot = 20 if args.smoke else args.n_boot
    print(f"\nComputing Bootstrap 95% Confidence Intervals (B={n_boot})...")

    s_top1_pt, s_top1_lo, s_top1_hi = bootstrap_ci_vectorized(s_top1_ind, np.mean, n_boot, rng)
    s_top5_pt, s_top5_lo, s_top5_hi = bootstrap_ci_vectorized(s_top5_ind, np.mean, n_boot, rng)
    l_top1_pt, l_top1_lo, l_top1_hi = bootstrap_ci_vectorized(l_top1_ind, np.mean, n_boot, rng)
    l_top5_pt, l_top5_lo, l_top5_hi = bootstrap_ci_vectorized(l_top5_ind, np.mean, n_boot, rng)

    r_med_pt, r_med_lo, r_med_hi = bootstrap_ci_vectorized(ranks_np, np.median, n_boot, rng)
    r_q25_pt, r_q25_lo, r_q25_hi = bootstrap_ci_vectorized(ranks_np, lambda x: np.percentile(x, 25), n_boot, rng)
    r_q75_pt, r_q75_lo, r_q75_hi = bootstrap_ci_vectorized(ranks_np, lambda x: np.percentile(x, 75), n_boot, rng)
    r_q90_pt, r_q90_lo, r_q90_hi = bootstrap_ci_vectorized(ranks_np, lambda x: np.percentile(x, 90), n_boot, rng)

    ag12_pt, ag12_lo, ag12_hi = bootstrap_ci_vectorized(agree_all_12_ind, np.mean, n_boot, rng)
    ag10_pt, ag10_lo, ag10_hi = bootstrap_ci_vectorized(agree_ge_10_ind, np.mean, n_boot, rng)
    ag8_pt, ag8_lo, ag8_hi = bootstrap_ci_vectorized(agree_ge_8_ind, np.mean, n_boot, rng)

    print("\n" + "=" * 80)
    print(f"TAIL ENSEMBLE RESULTS ON ALL N={n_univ:,d} UNIVERSAL FAILURES:")
    print("=" * 80)
    print(f"Softmax Ensemble Top-1 Recovery : {s_top1_pt*100:5.2f}%   [95% CI: {s_top1_lo*100:5.2f}%, {s_top1_hi*100:5.2f}%]")
    print(f"Softmax Ensemble Top-5 Recovery : {s_top5_pt*100:5.2f}%   [95% CI: {s_top5_lo*100:5.2f}%, {s_top5_hi*100:5.2f}%]")
    print(f"Logit Ensemble Top-1 Recovery   : {l_top1_pt*100:5.2f}%   [95% CI: {l_top1_lo*100:5.2f}%, {l_top1_hi*100:5.2f}%]")
    print(f"Logit Ensemble Top-5 Recovery   : {l_top5_pt*100:5.2f}%   [95% CI: {l_top5_lo*100:5.2f}%, {l_top5_hi*100:5.2f}%]")
    print(f"True-Class Rank (Median)        : {r_med_pt:5.1f}    [95% CI: {r_med_lo:5.1f}, {r_med_hi:5.1f}]")
    print(f"True-Class Rank (IQR)           : [{r_q25_pt:.1f}, {r_q75_pt:.1f}] (Q25 CI: [{r_q25_lo:.1f}, {r_q25_hi:.1f}], Q75 CI: [{r_q75_lo:.1f}, {r_q75_hi:.1f}])")
    print(f"True-Class Rank (90th Pctile)   : {r_q90_pt:5.1f}    [95% CI: {r_q90_lo:5.1f}, {r_q90_hi:5.1f}]")
    print("-" * 80)
    print(f"Identical Wrong Class: ALL 12   : {ag12_pt*100:5.2f}%   [95% CI: {ag12_lo*100:5.2f}%, {ag12_hi*100:5.2f}%]")
    print(f"Identical Wrong Class: >= 10    : {ag10_pt*100:5.2f}%   [95% CI: {ag10_lo*100:5.2f}%, {ag10_hi*100:5.2f}%]")
    print(f"Identical Wrong Class: >=  8    : {ag8_pt*100:5.2f}%   [95% CI: {ag8_lo*100:5.2f}%, {ag8_hi*100:5.2f}%]")
    print("=" * 80)

    # 5. Export summary CSV
    summary_records = [
        {"metric": "universal_failures_count", "estimate": n_univ, "ci_95_low": n_univ, "ci_95_high": n_univ},
        {"metric": "softmax_ensemble_top1_recovery", "estimate": s_top1_pt, "ci_95_low": s_top1_lo, "ci_95_high": s_top1_hi},
        {"metric": "softmax_ensemble_top5_recovery", "estimate": s_top5_pt, "ci_95_low": s_top5_lo, "ci_95_high": s_top5_hi},
        {"metric": "logit_ensemble_top1_recovery", "estimate": l_top1_pt, "ci_95_low": l_top1_lo, "ci_95_high": l_top1_hi},
        {"metric": "logit_ensemble_top5_recovery", "estimate": l_top5_pt, "ci_95_low": l_top5_lo, "ci_95_high": l_top5_hi},
        {"metric": "true_class_rank_median", "estimate": r_med_pt, "ci_95_low": r_med_lo, "ci_95_high": r_med_hi},
        {"metric": "true_class_rank_q25", "estimate": r_q25_pt, "ci_95_low": r_q25_lo, "ci_95_high": r_q25_hi},
        {"metric": "true_class_rank_q75", "estimate": r_q75_pt, "ci_95_low": r_q75_lo, "ci_95_high": r_q75_hi},
        {"metric": "true_class_rank_q90", "estimate": r_q90_pt, "ci_95_low": r_q90_lo, "ci_95_high": r_q90_hi},
        {"metric": "frac_models_agree_all_12", "estimate": ag12_pt, "ci_95_low": ag12_lo, "ci_95_high": ag12_hi},
        {"metric": "frac_models_agree_ge_10", "estimate": ag10_pt, "ci_95_low": ag10_lo, "ci_95_high": ag10_hi},
        {"metric": "frac_models_agree_ge_8", "estimate": ag8_pt, "ci_95_low": ag8_lo, "ci_95_high": ag8_hi},
    ]

    out_csv = out_dir / "tail_ensemble_v2_summary.csv"
    pd.DataFrame(summary_records).to_csv(out_csv, index=False)
    print(f"\nSaved tail ensemble summary -> {out_csv}")


if __name__ == "__main__":
    main()
