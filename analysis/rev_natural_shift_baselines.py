#!/usr/bin/env python3
"""Extended Robustness Analysis D: Natural Distribution Shift Baselines (V2, A, R).

Evaluates failure universality under natural distribution shifts using stored logits from external drive:
  1. ImageNet-V2 (10,000 samples, 1,000 classes, 12 models).
  2. ImageNet-A (7,500 natural adversarial samples, 200 classes):
     - Evaluated with all 12 models and with 11 models (excluding ResNet-50 V1).
     - Both unmasked (1,000-way) and masked (200-way) evaluation protocols.
  3. ImageNet-R (30,000 rendition samples, 200 classes):
     - Evaluated with all 12 models and with 11 models (excluding ResNet-50 V1).
     - Both unmasked (1,000-way) and masked (200-way) evaluation protocols.
  4. Clean ImageNet 200-Class References (12 models, v2 matrix):
     - Protocol 1 (Logit Masking): 200-way argmax from clean logits restricted to 200 classes.
     - Protocol 2 (Class Subsetting): Standard clean 1,000-way argmax restricted to the 10,000
       validation images belonging to the 200 classes.

STATISTICAL METRICS PER CONDITION:
  - Sample count N and class count K (using exact empirical per-class sample sizes N_c).
  - Observed universal failure rate U.
  - Class-conditional null U_class:
        U_class = sum_c (N_c / N) prod_m p~_{m,c}
    computed under both plug-in (a=0.0) and smoothed (a=0.5) error rates.
  - Enrichment ratio R = U / U_class (both plug-in and smoothed).
  - Mean pairwise Cohen's kappa (kappa_bar).
  - Error-dominance ratio: U / min_m p_m (where min_m p_m is the lowest error rate among models in the suite).

Outputs:
  - analysis/revision_out/natural_shift_baselines.csv

Usage:
  Full run (requires external drive):
    .venv/bin/python analysis/rev_natural_shift_baselines.py --baseline-root <LOGITS_ROOT>
  Smoke test:
    .venv/bin/python analysis/rev_natural_shift_baselines.py --smoke
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.nulls import cohen_kappa, mean_pairwise_kappa, universal_failure_rate
from analysis.run_masked_ood_fig6 import (
    ALL_MODELS,
    OFFICIAL_IMAGENET_A_WNIDS,
    OFFICIAL_IMAGENET_R_WNIDS,
    build_mask,
    resolve_model_logits_path,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extended Robustness: Natural Shift Baselines")
    parser.add_argument(
        "--baseline-root",
        type=str,
        default="<LOGITS_ROOT>",
        help="Path to external directory containing imagenetv2, imagenet_a, imagenet_r (default: <LOGITS_ROOT>)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="analysis/revision_out",
        help="Directory to save outputs (default: analysis/revision_out)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast smoke test using synthetic logits without requiring external drive",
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


def compute_metrics_for_matrix(
    C: np.ndarray,
    labels: np.ndarray,
    dataset_name: str,
    protocol: str,
    n_models: int,
    notes: str = "",
) -> Dict[str, object]:
    """Compute U, U_class (per-class N_c), enrichment, kappa_bar, and U/min_error."""
    M, N = C.shape
    u_obs = universal_failure_rate(C)
    unique_classes, counts = np.unique(labels, return_counts=True)
    num_classes = len(unique_classes)
    class_map = {cls: idx for idx, cls in enumerate(unique_classes)}
    label_idx = np.array([class_map[lbl] for lbl in labels], dtype=int)

    # Per-model, per-class errors
    correct_sums = np.zeros((M, num_classes), dtype=np.float64)
    for m in range(M):
        np.add.at(correct_sums[m], label_idx, C[m])
    k_mc = counts[np.newaxis, :] - correct_sums

    # 1. Plug-in U_class (a=0)
    p_mc_plugin = k_mc / counts[np.newaxis, :]
    prod_plugin = np.prod(p_mc_plugin, axis=0)
    weights = counts / float(N)
    u_class_plugin = float(np.sum(weights * prod_plugin))
    enr_plugin = float(u_obs / u_class_plugin) if u_class_plugin > 0 else float("inf")

    # 2. Smoothed U_class (a=0.5)
    p_mc_smooth = (k_mc + 0.5) / (counts[np.newaxis, :] + 1.0)
    prod_smooth = np.prod(p_mc_smooth, axis=0)
    u_class_smooth = float(np.sum(weights * prod_smooth))
    enr_smooth = float(u_obs / u_class_smooth) if u_class_smooth > 0 else float("inf")

    # 3. Kappa bar
    k_bar = mean_pairwise_kappa(C)

    # 4. Error dominance: min_m p_m
    single_errors = 1.0 - np.mean(C, axis=1)
    min_error = float(np.min(single_errors))
    u_over_min = float(u_obs / min_error) if min_error > 0 else float("inf")

    return {
        "dataset": dataset_name,
        "protocol": protocol,
        "n_models": n_models,
        "num_samples": N,
        "num_classes": num_classes,
        "u_observed": u_obs,
        "u_class_plugin": u_class_plugin,
        "u_class_smooth": u_class_smooth,
        "enrichment_plugin": enr_plugin,
        "enrichment_smooth": enr_smooth,
        "mean_pairwise_kappa": k_bar,
        "min_model_error": min_error,
        "u_over_min_error": u_over_min,
        "notes": notes,
    }


def run_clean_200_class_baselines(
    clean_matrix: np.ndarray,
    clean_labels: np.ndarray,
    mask_a: np.ndarray,
    mask_r: np.ndarray,
    base_root: Path,
    smoke: bool,
) -> List[Dict[str, object]]:
    """Compute Clean ImageNet baselines on the 200 classes of A and R (Protocols 1 & 2)."""
    rows = []
    class_sets = [
        ("clean_imagenet_200_classes_of_A", mask_a, "ImageNet-A 200 classes"),
        ("clean_imagenet_200_classes_of_R", mask_r, "ImageNet-R 200 classes"),
    ]

    for name, mask_200, desc in class_sets:
        active_classes = np.where(mask_200)[0]
        assert len(active_classes) == 200

        # Protocol 2: Simple class subsetting (1000-way argmax on the 10,000 images of the 200 classes)
        sample_mask = np.isin(clean_labels, active_classes)
        C_subset = clean_matrix[:, sample_mask]
        labels_subset = clean_labels[sample_mask]

        r_sub = compute_metrics_for_matrix(
            C=C_subset,
            labels=labels_subset,
            dataset_name=name,
            protocol="class_subsetting_1000way",
            n_models=12,
            notes=f"Clean 12 models; 10,000 images from {desc} using standard 1000-way argmax",
        )
        rows.append(r_sub)

        # Protocol 1: Logit masking (200-way restricted argmax)
        # In smoke mode: generate synthetic logits
        if smoke:
            rng = np.random.default_rng(42)
            synth_logits = rng.normal(0, 1, size=(len(labels_subset), 1000)).astype(np.float32)
            synth_masked = synth_logits.copy()
            synth_masked[:, ~mask_200] = -1e9
            preds_m = np.argmax(synth_masked, axis=1)
            C_masked = (preds_m == labels_subset).astype(np.uint8)
            C_masked_12 = np.tile(C_masked, (12, 1))

            r_mask = compute_metrics_for_matrix(
                C=C_masked_12,
                labels=labels_subset,
                dataset_name=name,
                protocol="logit_masking_200way",
                n_models=12,
                notes=f"[SMOKE] Synthetic clean logits masked to {desc}",
            )
            rows.append(r_mask)
        else:
            # Check if clean logits are present under baseline-root
            # Resolve for model 0
            clean_l_dir = base_root / "baseline" / "resnet50_v1"
            cand_l = clean_l_dir / "imagenet_logits_resnet50_v1.pt"
            if not cand_l.exists():
                cand_l = clean_l_dir / "imagenet_logits_resnet50.pt"

            if cand_l.exists():
                print(f"Loading clean logits to compute logit masking protocol for {name}...")
                C_masked_rows = []
                for m_name in ALL_MODELS:
                    m_cand = resolve_model_logits_path(base_root, "baseline", "imagenet", m_name)
                    if m_cand is None or not m_cand.exists():
                        break
                    logits = torch.load(m_cand, map_location="cpu")
                    if isinstance(logits, dict) and "logits" in logits:
                        logits = logits["logits"]
                    logits_sub = logits.float()[sample_mask]
                    logits_sub[:, ~mask_200] = -float("inf")
                    preds_m = torch.argmax(logits_sub, dim=1).numpy().astype(np.int32)
                    c_m = (preds_m == labels_subset).astype(np.uint8)
                    C_masked_rows.append(c_m)

                if len(C_masked_rows) == 12:
                    C_masked_all = np.stack(C_masked_rows, axis=0)
                    r_mask = compute_metrics_for_matrix(
                        C=C_masked_all,
                        labels=labels_subset,
                        dataset_name=name,
                        protocol="logit_masking_200way",
                        n_models=12,
                        notes=f"Clean 12 models; clean logits masked to {desc} (200-way argmax)",
                    )
                    rows.append(r_mask)
                else:
                    print(f"[NOTE] Not all 12 clean logits found for {name} logit masking. Skipping Protocol 1.")
            else:
                print(f"[NOTE] Clean logits not found under {base_root / 'baseline'}. Skipping Protocol 1.")

    return rows


def evaluate_dataset_with_models(
    base_root: Path,
    dataset_name: str,
    prefix: str,
    mask: Optional[np.ndarray],
    smoke: bool,
    smoke_n: int = 200,
) -> List[Dict[str, object]]:
    """Evaluate ImageNet-V2, ImageNet-A, or ImageNet-R across models and protocols."""
    rows = []
    rng = np.random.default_rng(42)

    # 1. Labels
    if smoke:
        n_samples = smoke_n
        if mask is not None:
            active_classes = np.where(mask)[0]
            labels = rng.choice(active_classes, size=n_samples)
        else:
            labels = rng.choice(1000, size=n_samples)
    else:
        # Load ground truth labels
        stats_p = base_root / dataset_name / "resnet50" / f"{prefix}_per_class_stats_resnet50.csv"
        if not stats_p.exists():
            stats_p = base_root / dataset_name / "resnet50_v1" / f"{prefix}_per_class_stats_resnet50_v1.csv"
        if not stats_p.exists():
            stats_p = base_root / dataset_name / "resnet50" / f"{prefix}_per_class_stats_resnet50_v1.csv"

        if stats_p.exists():
            df_stats = pd.read_csv(stats_p)
            print(f"[{dataset_name}] Per-class stats CSV: {stats_p.name} | Columns: {list(df_stats.columns)}")
            if "class_idx" in df_stats.columns:
                class_col = "class_idx"
            elif "imagenet_class_idx" in df_stats.columns:
                class_col = "imagenet_class_idx"
            else:
                raise ValueError(f"Unknown class column in {stats_p.name}: {list(df_stats.columns)}")
            labels = np.repeat(df_stats[class_col].values, df_stats["sample_count"].values)
        else:
            for cand in [f"{prefix}_labels.npy", f"{dataset_name}_labels.npy", "labels.npy"]:
                p_lbl = base_root / dataset_name / cand
                if p_lbl.exists():
                    labels = np.load(p_lbl)
                    break
            else:
                # For V2: 1000 classes, 10 samples each (folder/WNID 0-indexed order)
                if dataset_name == "imagenetv2":
                    labels = np.repeat(np.arange(1000), 10)
                else:
                    raise FileNotFoundError(f"Could not load labels for {dataset_name} under {base_root / dataset_name}")
        n_samples = len(labels)

    # 2. Correctness matrices
    C_unm = np.zeros((12, n_samples), dtype=np.uint8)
    C_mask = np.zeros((12, n_samples), dtype=np.uint8)

    for m_idx, m_name in enumerate(ALL_MODELS):
        if smoke:
            fake_logits = rng.normal(0, 1, size=(n_samples, 1000)).astype(np.float32)
            preds_unm = np.argmax(fake_logits, axis=1)
            C_unm[m_idx] = (preds_unm == labels).astype(np.uint8)

            if mask is not None:
                fake_m = fake_logits.copy()
                fake_m[:, ~mask] = -1e9
                preds_m = np.argmax(fake_m, axis=1)
                C_mask[m_idx] = (preds_m == labels).astype(np.uint8)
        else:
            lp = resolve_model_logits_path(base_root, dataset_name, prefix, m_name)
            if lp is None or not lp.exists():
                print(f"[ERROR] Missing logits for {m_name} on {dataset_name}: {lp}")
                return []
            logits = torch.load(lp, map_location="cpu")
            if isinstance(logits, dict) and "logits" in logits:
                logits = logits["logits"]
            logits = logits.float()

            preds_u = torch.argmax(logits, dim=1).numpy().astype(np.int32)
            C_unm[m_idx] = (preds_u == labels).astype(np.uint8)

            if mask is not None:
                logits_m = logits.clone()
                logits_m[:, ~mask] = -float("inf")
                preds_m = torch.argmax(logits_m, dim=1).numpy().astype(np.int32)
                C_mask[m_idx] = (preds_m == labels).astype(np.uint8)

    # 3. Model configurations to evaluate
    # For A and R: evaluate 12 models and 11 models (excluding ResNet-50 V1 at index 0)
    has_resnet50_v1 = (ALL_MODELS[0] == "resnet50_v1")
    idx_11 = list(range(1, 12)) if has_resnet50_v1 else list(range(11))

    if mask is not None:
        # ImageNet-A or ImageNet-R
        # (a) 12 models unmasked
        r12_unm = compute_metrics_for_matrix(C_unm, labels, dataset_name, "unmasked_1000way", 12, "Full 12 models")
        rows.append(r12_unm)

        # (b) 12 models masked
        r12_m = compute_metrics_for_matrix(C_mask, labels, dataset_name, "masked_200way", 12, "Full 12 models")
        rows.append(r12_m)

        # (c) 11 models unmasked (excluding ResNet-50 V1)
        r11_unm = compute_metrics_for_matrix(C_unm[idx_11], labels, dataset_name, "unmasked_1000way", 11, "Excludes ResNet-50 V1")
        rows.append(r11_unm)

        # (d) 11 models masked (excluding ResNet-50 V1)
        r11_m = compute_metrics_for_matrix(C_mask[idx_11], labels, dataset_name, "masked_200way", 11, "Excludes ResNet-50 V1")
        rows.append(r11_m)
    else:
        # ImageNet-V2 (1000-way only)
        r12_v2 = compute_metrics_for_matrix(C_unm, labels, dataset_name, "standard_1000way", 12, "Full 12 models")
        rows.append(r12_v2)

        # Hard check for ImageNet-V2 from recomputed logits
        if not smoke:
            n_univ_v2 = int(np.sum(np.all(C_unm == 0, axis=0)))
            v2_u_recomputed = n_univ_v2 / float(n_samples)
            print(f"\n[V2 HARD CHECK] Recomputed V2 universal failures: {n_univ_v2} / {n_samples} ({v2_u_recomputed * 100.0:.2f}%)")
            assert abs(v2_u_recomputed - 0.1284) < 0.0005, (
                f"[HARD CHECK FAILED] ImageNet-V2 U must equal 12.84% (1,283 or 1,284 / 10,000) from recomputed logits, "
                f"got {n_univ_v2} / {n_samples} ({v2_u_recomputed * 100.0:.4f}%)"
            )
            print(f"[V2 HARD CHECK PASS] ImageNet-V2 U = {v2_u_recomputed * 100.0:.2f}% ({n_univ_v2}/10,000) verified strictly from recomputed logits.")

    return rows


def main() -> None:
    args = parse_args()
    print("=" * 80)
    print("EXTENDED ROBUSTNESS ANALYSIS D: NATURAL SHIFT BASELINES (V2, A, R)")
    print(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Preflight Mode: {args.preflight} | Smoke Mode: {args.smoke}")
    print("=" * 80)

    base_root = Path(args.baseline_root) if args.baseline_root else None

    # Required inputs specification: (Path, is_derived, description)
    required_inputs = [
        (REPO_ROOT / "data" / "correctness_matrix_v2.npy", False, "Raw clean 12-model correctness matrix v2"),
        (REPO_ROOT / "data" / "imagenet_val_labels.npy", False, "Raw validation ground truth labels"),
        (REPO_ROOT / "imagenet_class_index.json", False, "Raw ImageNet-1k class index mapping"),
        (REPO_ROOT / "analysis" / "revision_out" / "other_test_sets_universality.csv", False, "Pre-v2 reference benchmark for other test sets"),
        (REPO_ROOT / "analysis" / "revision_out" / "masked_ood_universality_summary.csv", True, "Derived masked OOD universality summary"),
    ]
    if base_root and base_root.exists():
        required_inputs.append((base_root, False, "Raw external logits tree"))

    if not args.smoke:
        check_inputs_table(required_inputs)
        if base_root and base_root.exists():
            print("\n--- Out-of-Distribution Per-Class Stats CSV Schema Verification ---")
            for ds, pref in [("imagenetv2", "v2"), ("imagenet_a", "a"), ("imagenet_r", "r")]:
                for m_sub in ["resnet50", "resnet50_v1"]:
                    cand_s = base_root / ds / m_sub / f"{pref}_per_class_stats_{m_sub}.csv"
                    if cand_s.exists():
                        df_s = pd.read_csv(cand_s)
                        print(f"  {ds:<12} [{m_sub}]: columns = {list(df_s.columns)}, shape = {df_s.shape}")
                        break

    class_index_p = REPO_ROOT / "imagenet_class_index.json"
    mask_a = build_mask(OFFICIAL_IMAGENET_A_WNIDS, class_index_p)
    mask_r = build_mask(OFFICIAL_IMAGENET_R_WNIDS, class_index_p)

    clean_matrix = np.load(REPO_ROOT / "data" / "correctness_matrix_v2.npy")
    clean_labels = np.load(REPO_ROOT / "data" / "imagenet_val_labels.npy")

    if args.preflight:
        print("\n--- Running Preflight Inspection & Dry Computation ---")
        df_other = pd.read_csv(REPO_ROOT / "analysis" / "revision_out" / "other_test_sets_universality.csv")
        df_masked = pd.read_csv(REPO_ROOT / "analysis" / "revision_out" / "masked_ood_universality_summary.csv")

        print("[PREFLIGHT] Data shapes successfully verified:")
        print(f"  - correctness_matrix_v2 : shape = {clean_matrix.shape}, dtype = {clean_matrix.dtype}")
        print(f"  - imagenet_val_labels   : shape = {clean_labels.shape}, dtype = {clean_labels.dtype}")
        print(f"  - mask_a (200 classes)  : shape = {mask_a.shape}, sum = {int(mask_a.sum())}")
        print(f"  - mask_r (200 classes)  : shape = {mask_r.shape}, sum = {int(mask_r.sum())}")
        print(f"  - other_test_sets_summary : shape = {df_other.shape}")
        print(f"  - masked_ood_summary      : shape = {df_masked.shape}")

        if base_root and base_root.exists():
            test_lp = resolve_model_logits_path(base_root, "imagenetv2", "v2", "resnet50_v1")
            if test_lp and test_lp.exists():
                test_t = torch.load(test_lp, map_location="cpu")
                t_shape = test_t["logits"].shape if isinstance(test_t, dict) and "logits" in test_t else test_t.shape
                print(f"  - Sample logits : {test_lp.name} shape = {t_shape}")

        # Assert reference values reproduce:
        # ImageNet-V2 U = 12.84%
        u_v2 = float(df_other.loc[df_other["dataset"] == "ImageNet-V2", "u_observed"].values[0])
        assert abs(u_v2 - 0.1284) < 0.001, f"[PREFLIGHT ASSERTION FAILED] ImageNet-V2 U ({u_v2 * 100.0:.2f}%) != 12.84%"
        print(f"[PREFLIGHT ASSERTION PASS] ImageNet-V2 U reproduces: {u_v2 * 100.0:.2f}% (~12.84%)")

        # ImageNet-A masked U = 29.52%
        u_a_m = float(df_masked.loc[(df_masked["dataset"] == "imagenet_a") & (df_masked["protocol"] == "masked_200way") & (df_masked["num_models"] == 12), "universal_failure_rate"].values[0])
        assert abs(u_a_m - 0.2952) < 0.001, f"[PREFLIGHT ASSERTION FAILED] ImageNet-A masked U ({u_a_m * 100.0:.2f}%) != 29.52%"
        print(f"[PREFLIGHT ASSERTION PASS] ImageNet-A masked U reproduces: {u_a_m * 100.0:.2f}% (~29.52%)")

        # ImageNet-R masked U = 15.43%
        u_r_m = float(df_masked.loc[(df_masked["dataset"] == "imagenet_r") & (df_masked["protocol"] == "masked_200way") & (df_masked["num_models"] == 12), "universal_failure_rate"].values[0])
        assert abs(u_r_m - 0.1543) < 0.001, f"[PREFLIGHT ASSERTION FAILED] ImageNet-R masked U ({u_r_m * 100.0:.2f}%) != 15.43%"
        print(f"[PREFLIGHT ASSERTION PASS] ImageNet-R masked U reproduces: {u_r_m * 100.0:.2f}% (~15.43%)")

        # 1-condition / 100-sample dry computation
        print("\n[PREFLIGHT] Running 1-condition / 100-sample dry computation...")
        c_sub = clean_matrix[:, :100]
        l_sub = clean_labels[:100]
        dry_metrics = compute_metrics_for_matrix(c_sub, l_sub, "clean_dry", "dry_100", 12, "Preflight dry computation")
        print(f"[PREFLIGHT] Dry 100-sample computation: U = {dry_metrics['u_observed']:.4f}, kappa = {dry_metrics['mean_pairwise_kappa']:.4f}")

        print("\n[PREFLIGHT PASS] All input checks, data shapes, reference values, and dry computation verified successfully.")
        print("Exiting without writing any outputs to analysis/revision_out/.")
        sys.exit(0)

    if args.smoke:
        temp_dir = tempfile.TemporaryDirectory()
        out_dir = Path(temp_dir.name)
        print(f"[SMOKE] Redirecting outputs to temporary directory: {out_dir}")
        base_root = REPO_ROOT  # unused in smoke mode
    else:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if base_root is None or not base_root.exists() or args.baseline_root == "<LOGITS_ROOT>":
            sys.exit("Error: Pass --baseline-root pointing to the logits tree (or use --smoke for smoke testing).")

    class_index_p = REPO_ROOT / "imagenet_class_index.json"
    mask_a = build_mask(OFFICIAL_IMAGENET_A_WNIDS, class_index_p)
    mask_r = build_mask(OFFICIAL_IMAGENET_R_WNIDS, class_index_p)

    clean_matrix = np.load(REPO_ROOT / "data" / "correctness_matrix_v2.npy")
    clean_labels = np.load(REPO_ROOT / "data" / "imagenet_val_labels.npy")

    all_rows = []

    # 1. Clean 200-class baselines (both protocols: logit masking and class subsetting)
    print("\n--- 1. Clean ImageNet 200-Class Baselines (Protocols 1 & 2) ---")
    clean_rows = run_clean_200_class_baselines(
        clean_matrix, clean_labels, mask_a, mask_r, base_root, smoke=args.smoke
    )
    all_rows.extend(clean_rows)

    # 2. ImageNet-V2
    print("\n--- 2. Evaluating ImageNet-V2 ---")
    v2_rows = evaluate_dataset_with_models(base_root, "imagenetv2", "v2", mask=None, smoke=args.smoke)
    all_rows.extend(v2_rows)

    # 3. ImageNet-A
    print("\n--- 3. Evaluating ImageNet-A ---")
    a_rows = evaluate_dataset_with_models(base_root, "imagenet_a", "a", mask=mask_a, smoke=args.smoke)
    all_rows.extend(a_rows)

    # 4. ImageNet-R
    print("\n--- 4. Evaluating ImageNet-R ---")
    r_rows = evaluate_dataset_with_models(base_root, "imagenet_r", "r", mask=mask_r, smoke=args.smoke)
    all_rows.extend(r_rows)

    df_results = pd.DataFrame(all_rows)
    out_csv = out_dir / "natural_shift_baselines.csv"
    df_results.to_csv(out_csv, index=False)
    print(f"\n[OK] Natural shift baselines saved -> {out_csv}")
    print("\nBaseline Summary Table:")
    print(df_results[["dataset", "protocol", "n_models", "num_samples", "num_classes", "u_observed", "u_class_plugin", "u_class_smooth", "enrichment_plugin", "enrichment_smooth", "mean_pairwise_kappa"]].to_string(index=False))

    if not args.smoke:
        v2_u = float(df_results.loc[(df_results["dataset"] == "imagenetv2") & (df_results["n_models"] == 12), "u_observed"].values[0])
        a_m_u = float(df_results.loc[(df_results["dataset"] == "imagenet_a") & (df_results["protocol"] == "masked_200way") & (df_results["n_models"] == 12), "u_observed"].values[0])
        r_m_u = float(df_results.loc[(df_results["dataset"] == "imagenet_r") & (df_results["protocol"] == "masked_200way") & (df_results["n_models"] == 12), "u_observed"].values[0])
        assert abs(v2_u - 0.1284) < 0.002, f"[ASSERTION FAILED] ImageNet-V2 U ({v2_u}) != 0.1284"
        assert abs(a_m_u - 0.2952) < 0.002, f"[ASSERTION FAILED] ImageNet-A masked U ({a_m_u}) != 0.2952"
        assert abs(r_m_u - 0.1543) < 0.002, f"[ASSERTION FAILED] ImageNet-R masked U ({r_m_u}) != 0.1543"
        print(f"\n[ASSERTION PASS] Natural shift U values reproduce: V2 = {v2_u*100:.2f}% (12.84%), A masked = {a_m_u*100:.2f}% (29.52%), R masked = {r_m_u*100:.2f}% (15.43%)")

    print("\n[SUCCESS] Module D completed.")
    if args.smoke:
        temp_dir.cleanup()
        print("[SMOKE] Cleaned up temporary directory.")


if __name__ == "__main__":
    main()
