#!/usr/bin/env python3
"""Cross-model failure universality analysis on out-of-distribution benchmarks.

Evaluates ImageNet-V2, ImageNet-A, and ImageNet-R using stored per-sample correctness arrays:
  - ImageNet-V2 (10,000 samples)
  - ImageNet-A (7,500 natural adversarial samples, evaluated with and without ResNet-50 V1)
  - ImageNet-R (30,000 rendition samples)

Computes:
  - Observed universal failure rate U
  - Naive independence null and enrichment ratio
  - Poisson-binomial failure count PMF
  - Mean pairwise Cohen's kappa

Run:
    python analysis/revision_clean_other_sets.py --baseline-root <LOGITS_ROOT>
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.nulls import (
    bootstrap_ci,
    cohen_kappa,
    mean_pairwise_kappa,
    naive_null,
    poisson_binomial_pmf,
    universal_failure_rate,
    wrongness_counts,
)

BENCHMARKS = {
    "imagenetv2": {"dir": "imagenetv2", "prefix": "v2_per_sample_correctness_"},
    "imagenet_a": {"dir": "imagenet_a", "prefix": "a_per_sample_correctness_"},
    "imagenet_r": {"dir": "imagenet_r", "prefix": "r_per_sample_correctness_"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Universality on Other Test Sets")
    parser.add_argument(
        "--baseline-root",
        type=str,
        default="<LOGITS_ROOT>",
        help="Root path containing imagenetv2, imagenet_a, imagenet_r (default: <LOGITS_ROOT>)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="analysis/revision_out",
        help="Output directory",
    )
    return parser.parse_args()


def load_dataset_matrix(base_root: Path, ds_key: str, exclude_models: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    """Load and stack per-sample correctness vectors for a benchmark."""
    cfg = BENCHMARKS[ds_key]
    ds_dir = base_root / cfg["dir"]
    if not ds_dir.exists():
        raise FileNotFoundError(f"Benchmark directory not found: {ds_dir}")

    exclude_set = set(exclude_models or [])
    model_dirs = sorted([d for d in ds_dir.iterdir() if d.is_dir() and not d.name.startswith(".")])

    c_rows = []
    loaded_models = []

    for m_dir in model_dirs:
        m_name = m_dir.name
        if m_name in exclude_set:
            continue
        corr_file = m_dir / f"{cfg['prefix']}{m_name}.npy"
        if corr_file.exists():
            arr = np.load(corr_file).astype(np.uint8)
            c_rows.append(arr)
            loaded_models.append(m_name)

    if not c_rows:
        raise ValueError(f"No correctness arrays loaded for {ds_key} from {ds_dir}")

    C = np.stack(c_rows, axis=0)
    return C, loaded_models


def analyze_dataset(C: np.ndarray, model_names: list[str], ds_name: str, notes: str = "") -> dict[str, Any]:
    M, N = C.shape
    u_obs = universal_failure_rate(C)
    u_naive = naive_null(C)
    k_bar = mean_pairwise_kappa(C)
    enrich = u_obs / u_naive if u_naive > 0 else float("inf")

    # Poisson-binomial PMF
    err_rates = 1.0 - np.mean(C, axis=1)
    pmf = poisson_binomial_pmf(err_rates)
    obs_pmf = wrongness_counts(C) / float(N)
    tv = 0.5 * float(np.sum(np.abs(obs_pmf - pmf)))

    # Bootstrap CI for U
    _, u_low, u_high = bootstrap_ci(
        lambda c, _: universal_failure_rate(c),
        C, labels=None, B=500, seed=42
    )

    print(f"\nBenchmark: {ds_name} ({notes})")
    print(f"  Shape              : {M} models x {N:,d} samples")
    print(f"  Models             : {model_names}")
    print(f"  Universal Failure U: {u_obs*100:.3f}% ({int(u_obs*N):,d}/{N:,d}) [95% CI: {u_low*100:.3f}%, {u_high*100:.3f}%]")
    print(f"  Naive Null         : {u_naive:.4e}")
    print(f"  Enrichment vs Naive: {enrich:,.1f}x")
    print(f"  Mean Pairwise Kappa: {k_bar:.4f}")
    print(f"  Total Variation vs PB: {tv:.4f}")

    return {
        "dataset": ds_name,
        "notes": notes,
        "num_models": M,
        "num_samples": N,
        "u_observed": u_obs,
        "u_ci_low": u_low,
        "u_ci_high": u_high,
        "u_naive_null": u_naive,
        "enrichment_ratio": enrich,
        "mean_pairwise_kappa": k_bar,
        "total_variation_pb": tv,
    }


def main() -> None:
    args = parse_args()
    base_root = Path(args.baseline_root)
    if not base_root.exists() or args.baseline_root == "<LOGITS_ROOT>":
        sys.exit("Error: Pass --baseline-root pointing to the logits tree.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Out-of-Distribution Benchmarks Failure Universality")
    print(f"Baseline root: {base_root}")
    print(f"Output dir   : {out_dir}")
    print("=" * 80)

    results = []

    # 1. ImageNet-V2
    try:
        C_v2, m_v2 = load_dataset_matrix(base_root, "imagenetv2")
        res_v2 = analyze_dataset(C_v2, m_v2, "ImageNet-V2", "10k matched frequency images")
        results.append(res_v2)
    except Exception as e:
        print(f"[SKIP] ImageNet-V2: {e}")

    # 2. ImageNet-R
    try:
        C_r, m_r = load_dataset_matrix(base_root, "imagenet_r")
        res_r = analyze_dataset(C_r, m_r, "ImageNet-R", "30k art/rendition samples across 200 classes")
        results.append(res_r)
    except Exception as e:
        print(f"[SKIP] ImageNet-R: {e}")

    # 3. ImageNet-A: full suite (with ResNet-50)
    try:
        C_a_all, m_a_all = load_dataset_matrix(base_root, "imagenet_a")
        res_a_all = analyze_dataset(C_a_all, m_a_all, "ImageNet-A", "Full suite (including ResNet-50 filter)")
        results.append(res_a_all)

        # 4. ImageNet-A: without ResNet-50 (mitigate adversarial construction bias)
        C_a_no_r50, m_a_no_r50 = load_dataset_matrix(base_root, "imagenet_a", exclude_models=["resnet50"])
        res_a_no_r50 = analyze_dataset(C_a_no_r50, m_a_no_r50, "ImageNet-A", "Excluding ResNet-50 (construction bias control)")
        results.append(res_a_no_r50)
    except Exception as e:
        print(f"[SKIP] ImageNet-A: {e}")

    if results:
        df_out = pd.DataFrame(results)
        df_out.to_csv(out_dir / "other_test_sets_universality.csv", index=False)
        print(f"\nSaved summary -> {out_dir / 'other_test_sets_universality.csv'}")

    print("=" * 80)
    print("OOD benchmark evaluations complete.")


if __name__ == "__main__":
    main()
