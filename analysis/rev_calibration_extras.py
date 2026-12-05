#!/usr/bin/env python3
"""Extended Robustness Analysis E: Temperature Scaling Cross-Validation, Confidence Separation, and Ensemble Recovery.

Implements the formal extended robustness analyses for model calibration:
1. Temperature Scaling Split Evaluation (12 Models):
   - Fixed random split: 50,000 clean validation images partitioned into 10,000 calibration
     images (I_cal) and 40,000 evaluation images (I_eval) using seed = 42.
   - Temperature parameter T_m > 0 fit strictly by minimizing Negative Log-Likelihood (NLL)
     on the 10,000 calibration split only:
         min_T -1/|I_cal| sum_{i in I_cal} log softmax(z_i / T)_{y_i}
   - Evaluated on BOTH splits (10k calibration and 40k evaluation):
       * Accuracy (%)
       * Mean max-softmax confidence (%)
       * Signed calibration gap: mean(conf) - mean(acc) (% pts)
       * Expected Calibration Error (ECE, 15 equal-width bins, %)
       * Fitted temperature T_m

2. Post-Temperature Restricted Confidence Gap & AUROC:
   On images where each model made an error (acc == 0):
     - Compares mean confidence on universal failures (w = 12) vs. idiosyncratic errors (1 <= w <= 11).
     - Computes restricted mean confidence gap: mean(conf_univ) - mean(conf_other).
     - Computes AUROC for separating universal failures from non-universal errors via confidence.
     - Reports before and after temperature scaling, with B=500 bootstrap 95% CIs (seed 42).

3. Error Confidence as a Function of Wrongness:
   Computes mean error confidence for each model across wrongness levels w in {1..12}.
   Writes analysis/revision_out/rev_confidence_vs_wrongness.csv.

4. Temperature-Normalized Ensemble True-Class Recovery:
   Compares 12-model ensemble top-1 and top-5 true-class recovery on the 3,456 universal failures
   with vs. without temperature normalization before averaging logits:
       z_ens = 1/12 sum_m (z_m / T_m)

Outputs:
  - analysis/revision_out/rev_calibration_extras_summary.csv
  - analysis/revision_out/rev_confidence_vs_wrongness.csv

Usage:
  Full run (requires external drive):
    .venv/bin/python analysis/rev_calibration_extras.py --baseline-root <LOGITS_ROOT>
  Smoke test:
    .venv/bin/python analysis/rev_calibration_extras.py --smoke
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
from scipy import optimize, stats
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.run_clean_calibration import (
    compute_aurc,
    compute_auroc_ranksum,
    compute_ece,
    resolve_logits_path,
)

ALL_12_MODELS = [
    "resnet50_v1",
    "resnet50_v2",
    "resnet101",
    "convnext_tiny",
    "convnext_small",
    "efficientnet_b0",
    "efficientnet_b4",
    "vit_b_16",
    "vit_l_16",
    "swin_t",
    "maxvit_t",
    "vit_b_16_swag",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extended Robustness: Calibration Extras & Temperature Scaling")
    parser.add_argument(
        "--baseline-root",
        type=str,
        default="<LOGITS_ROOT>",
        help="Path to baseline logits on external drive (default: <LOGITS_ROOT>)",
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
        default=500,
        help="Number of bootstrap replicates for confidence gap & AUROC CIs (default: 500)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for data split and bootstrap (default: 42)",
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


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit optimal temperature T > 0 by minimizing NLL on calibration split."""
    # Convert to torch tensor for numerically stable cross entropy
    logits_t = torch.from_numpy(logits).float()
    labels_t = torch.from_numpy(labels).long()

    def nll_obj(T_val: float) -> float:
        scaled = logits_t / T_val
        loss = F.cross_entropy(scaled, labels_t, reduction="mean")
        return float(loss.item())

    res = optimize.minimize_scalar(nll_obj, bounds=(0.05, 10.0), method="bounded")
    return float(res.x)


def compute_calibration_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    temp: float = 1.0,
    n_bins: int = 15,
) -> Dict[str, float]:
    """Compute accuracy, mean confidence, signed gap, and ECE at temperature temp."""
    scaled = logits / temp
    # Softmax probabilities
    exp_z = np.exp(scaled - np.max(scaled, axis=1, keepdims=True))
    probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)

    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    accs = (preds == labels).astype(np.float64)

    acc = float(np.mean(accs) * 100.0)
    conf = float(np.mean(confs) * 100.0)
    gap = conf - acc
    ece = float(compute_ece(confs, accs, n_bins=n_bins) * 100.0)

    return {
        "accuracy": acc,
        "mean_confidence": conf,
        "signed_gap": gap,
        "ece": ece,
    }


def compute_restricted_gap_and_auroc(
    confs: np.ndarray,
    errors_mask: np.ndarray,
    is_univ_mask: np.ndarray,
    n_boot: int,
    seed: int,
) -> Dict[str, float]:
    """Compute restricted confidence gap and AUROC with bootstrap CIs on failed images."""
    conf_err = confs[errors_mask]
    target_univ = is_univ_mask[errors_mask].astype(int)

    n_err = len(conf_err)
    if n_err == 0 or np.sum(target_univ) == 0 or np.sum(target_univ) == n_err:
        return {
            "conf_gap": np.nan, "conf_gap_ci_low": np.nan, "conf_gap_ci_high": np.nan,
            "auroc": np.nan, "auroc_ci_low": np.nan, "auroc_ci_high": np.nan,
        }

    c_univ = conf_err[target_univ == 1]
    c_other = conf_err[target_univ == 0]
    point_gap = float((np.mean(c_univ) - np.mean(c_other)) * 100.0)
    point_auroc = float(compute_auroc_ranksum(conf_err, target_univ))

    rng = np.random.default_rng(seed)
    boot_gaps = np.empty(n_boot)
    boot_aurocs = np.empty(n_boot)

    for b in range(n_boot):
        b_idx = rng.choice(n_err, size=n_err, replace=True)
        b_conf = conf_err[b_idx]
        b_tgt = target_univ[b_idx]
        if np.sum(b_tgt) == 0 or np.sum(b_tgt) == n_err:
            boot_gaps[b] = point_gap
            boot_aurocs[b] = point_auroc
            continue
        u_b = b_conf[b_tgt == 1]
        o_b = b_conf[b_tgt == 0]
        boot_gaps[b] = (np.mean(u_b) - np.mean(o_b)) * 100.0
        boot_aurocs[b] = compute_auroc_ranksum(b_conf, b_tgt)

    return {
        "conf_gap": point_gap,
        "conf_gap_ci_low": float(np.percentile(boot_gaps, 2.5)),
        "conf_gap_ci_high": float(np.percentile(boot_gaps, 97.5)),
        "auroc": point_auroc,
        "auroc_ci_low": float(np.percentile(boot_aurocs, 2.5)),
        "auroc_ci_high": float(np.percentile(boot_aurocs, 97.5)),
    }


def main() -> None:
    args = parse_args()
    print("=" * 80)
    print("EXTENDED ROBUSTNESS ANALYSIS E: CALIBRATION EXTRAS & TEMPERATURE SCALING")
    print(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Preflight Mode: {args.preflight} | Smoke Mode: {args.smoke}")
    print("=" * 80)

    base_root = Path(args.baseline_root) if args.baseline_root else None

    # Required inputs specification: (Path, is_derived, description)
    required_inputs = [
        (REPO_ROOT / "data" / "correctness_matrix_v2.npy", False, "Raw clean 12-model correctness matrix v2"),
        (REPO_ROOT / "data" / "imagenet_val_labels.npy", False, "Raw validation ground truth labels"),
        (REPO_ROOT / "data" / "clean_universal_set_v2.npy", True, "Derived clean universal failure set (v2)"),
        (REPO_ROOT / "analysis" / "revision_out" / "clean_calibration_summary.csv", True, "Derived clean calibration summary"),
    ]
    if base_root and base_root.exists():
        required_inputs.append((base_root / "baseline", False, "Raw external baseline logits"))

    if not args.smoke:
        check_inputs_table(required_inputs)

    if args.preflight:
        print("\n--- Running Preflight Inspection & Dry Computation ---")
        c_matrix = np.load(REPO_ROOT / "data" / "correctness_matrix_v2.npy")
        labels = np.load(REPO_ROOT / "data" / "imagenet_val_labels.npy")
        u_set = np.load(REPO_ROOT / "data" / "clean_universal_set_v2.npy")
        df_calib = pd.read_csv(REPO_ROOT / "analysis" / "revision_out" / "clean_calibration_summary.csv")

        print("[PREFLIGHT] Data shapes successfully verified:")
        print(f"  - correctness_matrix_v2 : shape = {c_matrix.shape}, dtype = {c_matrix.dtype}")
        print(f"  - imagenet_val_labels   : shape = {labels.shape}, dtype = {labels.dtype}")
        print(f"  - clean_universal_set_v2: shape = {u_set.shape}, dtype = {u_set.dtype}")
        print(f"  - clean_calib_summary   : shape = {df_calib.shape}")

        if base_root and base_root.exists():
            lp = resolve_logits_path(base_root, "resnet50_v1")
            t_obj = torch.load(lp, map_location="cpu")
            if isinstance(t_obj, dict) and "logits" in t_obj:
                t_obj = t_obj["logits"]
            print(f"  - Sample logits : {lp.name} shape = {t_obj.shape}")

        # Assert reference values reproduce: clean U=0.06912 (3456)
        n_univ = int(np.sum(np.all(c_matrix == 0, axis=0)))
        u_clean = float(n_univ / c_matrix.shape[1])
        assert n_univ == 3456, f"[PREFLIGHT ASSERTION FAILED] Expected 3456 universal failures, got {n_univ}"
        assert abs(u_clean - 0.06912) < 1e-5, f"[PREFLIGHT ASSERTION FAILED] Expected clean U=0.06912, got {u_clean}"
        print(f"[PREFLIGHT ASSERTION PASS] Clean U reproduces: {u_clean:.5f} ({n_univ} / {c_matrix.shape[1]})")

        # 1-condition / 100-sample dry computation
        print("\n[PREFLIGHT] Running 1-condition / 100-sample dry computation...")
        rng_dry = np.random.default_rng(42)
        dry_logits = rng_dry.normal(0, 2, size=(100, 1000)).astype(np.float32)
        dry_labels = labels[:100]
        T_dry = fit_temperature(dry_logits, dry_labels)
        cal_dry_before = compute_calibration_metrics(dry_logits, dry_labels, temp=1.0)
        cal_dry_after = compute_calibration_metrics(dry_logits, dry_labels, temp=T_dry)
        print(f"[PREFLIGHT] Dry temperature fit: T = {T_dry:.3f} | ECE: {cal_dry_before['ece']:.2f}% -> {cal_dry_after['ece']:.2f}%")

        print("\n[PREFLIGHT PASS] All input checks, data shapes, reference values, and dry computation verified successfully.")
        print("Exiting without writing any outputs to analysis/revision_out/.")
        sys.exit(0)

    if args.smoke:
        temp_dir = tempfile.TemporaryDirectory()
        out_dir = Path(temp_dir.name)
        print(f"[SMOKE] Redirecting outputs to temporary directory: {out_dir}")
        N_samples = 500
        n_cal = 100
        n_boot = 30
    else:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        base_root = Path(args.baseline_root)
        if not base_root.exists() or args.baseline_root == "<LOGITS_ROOT>":
            sys.exit("Error: Pass --baseline-root pointing to the logits tree (or use --smoke for smoke testing).")
        N_samples = 50000
        n_cal = 10000
        n_boot = args.n_boot

    # 1. Load ground truth and universal mask
    rng = np.random.default_rng(args.seed)
    if args.smoke:
        labels = rng.integers(0, 1000, size=N_samples)
        c_matrix = (rng.random((12, N_samples)) > 0.3).astype(np.uint8)
        # Ensure at least 30 universal failures in smoke mode
        c_matrix[:, :30] = 0
        universal_mask = np.all(c_matrix == 0, axis=0)
    else:
        labels = np.load(REPO_ROOT / "data" / "imagenet_val_labels.npy")
        c_matrix = np.load(REPO_ROOT / "data" / "correctness_matrix_v2.npy")
        universal_set_idx = np.load(REPO_ROOT / "data" / "clean_universal_set_v2.npy")
        universal_mask = np.zeros(N_samples, dtype=bool)
        universal_mask[universal_set_idx] = True

    wrongness_counts = 12 - np.sum(c_matrix, axis=0)

    # 2. Partition into 10k calibration / 40k evaluation split
    all_indices = np.arange(N_samples)
    cal_indices = rng.choice(all_indices, size=n_cal, replace=False)
    eval_mask = np.ones(N_samples, dtype=bool)
    eval_mask[cal_indices] = False
    eval_indices = all_indices[eval_mask]

    print(f"Dataset Split: Calibration = {len(cal_indices):,d} images (seed {args.seed}); Evaluation = {len(eval_indices):,d} images.")

    # 3. Model-by-model Temperature Scaling & Evaluation
    model_summary_rows = []
    conf_vs_wrongness_records = []
    fitted_temperatures = {}
    all_raw_logits = []
    all_scaled_logits = []

    for m_idx, m_name in enumerate(ALL_12_MODELS):
        if args.smoke:
            # Synthetic logits
            logits = rng.normal(0, 2, size=(N_samples, 1000)).astype(np.float32)
            # Inject signal for true class on correct predictions
            for i in range(N_samples):
                if c_matrix[m_idx, i] == 1:
                    logits[i, labels[i]] += float(rng.uniform(3.0, 6.0))
                else:
                    logits[i, labels[i]] -= float(rng.uniform(2.0, 4.0))
        else:
            lp = resolve_logits_path(base_root, m_name)
            t_obj = torch.load(lp, map_location="cpu")
            if isinstance(t_obj, dict) and "logits" in t_obj:
                t_obj = t_obj["logits"]
            logits = t_obj.float().numpy()

        all_raw_logits.append(logits)

        # Fit temperature strictly on the 10k calibration split using NLL
        cal_logits = logits[cal_indices]
        cal_labels = labels[cal_indices]
        T_fit = fit_temperature(cal_logits, cal_labels)
        fitted_temperatures[m_name] = T_fit

        scaled_logits = logits / T_fit
        all_scaled_logits.append(scaled_logits)

        # Evaluate calibration on BOTH splits before and after scaling
        # Calibration split metrics
        cal_before = compute_calibration_metrics(cal_logits, cal_labels, temp=1.0)
        cal_after = compute_calibration_metrics(cal_logits, cal_labels, temp=T_fit)

        # Evaluation split metrics (the other 40k)
        eval_logits = logits[eval_indices]
        eval_labels = labels[eval_indices]
        eval_before = compute_calibration_metrics(eval_logits, eval_labels, temp=1.0)
        eval_after = compute_calibration_metrics(eval_logits, eval_labels, temp=T_fit)

        # Full-dataset probabilities for confidence separation & wrongness curve
        exp_raw = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs_raw = exp_raw / np.sum(exp_raw, axis=1, keepdims=True)
        confs_raw = np.max(probs_raw, axis=1)

        exp_scaled = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
        probs_scaled = exp_scaled / np.sum(exp_scaled, axis=1, keepdims=True)
        confs_scaled = np.max(probs_scaled, axis=1)

        # Restricted confidence gap on failed images
        errors_m = (c_matrix[m_idx] == 0)
        gap_raw = compute_restricted_gap_and_auroc(confs_raw, errors_m, universal_mask, n_boot, args.seed)
        gap_scaled = compute_restricted_gap_and_auroc(confs_scaled, errors_m, universal_mask, n_boot, args.seed)

        model_summary_rows.append({
            "model": m_name,
            "fitted_temperature": T_fit,
            # Calibration split (10k)
            "cal_acc": cal_before["accuracy"],
            "cal_ece_before": cal_before["ece"],
            "cal_ece_after": cal_after["ece"],
            "cal_signed_gap_before": cal_before["signed_gap"],
            "cal_signed_gap_after": cal_after["signed_gap"],
            # Evaluation split (40k)
            "eval_acc": eval_before["accuracy"],
            "eval_ece_before": eval_before["ece"],
            "eval_ece_after": eval_after["ece"],
            "eval_signed_gap_before": eval_before["signed_gap"],
            "eval_signed_gap_after": eval_after["signed_gap"],
            # Restricted confidence gap (Univ vs Other errors)
            "conf_gap_before_pct": gap_raw["conf_gap"],
            "conf_gap_before_ci_low": gap_raw["conf_gap_ci_low"],
            "conf_gap_before_ci_high": gap_raw["conf_gap_ci_high"],
            "conf_gap_after_pct": gap_scaled["conf_gap"],
            "conf_gap_after_ci_low": gap_scaled["conf_gap_ci_low"],
            "conf_gap_after_ci_high": gap_scaled["conf_gap_ci_high"],
            # AUROC
            "auroc_before": gap_raw["auroc"],
            "auroc_before_ci_low": gap_raw["auroc_ci_low"],
            "auroc_before_ci_high": gap_raw["auroc_ci_high"],
            "auroc_after": gap_scaled["auroc"],
            "auroc_after_ci_low": gap_scaled["auroc_ci_low"],
            "auroc_after_ci_high": gap_scaled["auroc_ci_high"],
        })

        # Wrongness vs mean confidence curve (for errors w in 1..12)
        for w in range(1, 13):
            mask_w = (wrongness_counts == w) & errors_m
            if np.sum(mask_w) > 0:
                conf_vs_wrongness_records.append({
                    "model": m_name,
                    "wrongness": w,
                    "n_samples": int(np.sum(mask_w)),
                    "mean_conf_raw": float(np.mean(confs_raw[mask_w])),
                    "mean_conf_temperature_scaled": float(np.mean(confs_scaled[mask_w])),
                })

    # 4. Temperature-Normalized 12-Model Ensemble Recovery on Universal Failures
    print("\n--- 4. Evaluating Temperature-Normalized Ensemble True-Class Recovery ---")
    ens_raw = np.mean(np.stack(all_raw_logits, axis=0), axis=0)
    ens_scaled = np.mean(np.stack(all_scaled_logits, axis=0), axis=0)

    univ_indices = np.where(universal_mask)[0]
    n_univ = len(univ_indices)
    assert n_univ > 0, "No universal failures found."
    if not args.smoke:
        assert n_univ == 3456, f"[ASSERTION FAILED] Universal failures count ({n_univ}) != 3456"
        u_clean = float(n_univ / N_samples)
        assert abs(u_clean - 0.06912) < 1e-5, f"[ASSERTION FAILED] Clean U ({u_clean}) != 0.06912"
        print(f"\n[ASSERTION PASS] Universal failure count reproduces: {n_univ} (clean U = {u_clean:.5f})")

    # Top-1 and Top-5 true-class recovery
    # (a) Raw ensemble
    preds_raw = np.argsort(-ens_raw[univ_indices], axis=1)
    true_labels_univ = labels[univ_indices][:, None]
    top1_raw = float(np.mean(preds_raw[:, 0:1] == true_labels_univ) * 100.0)
    top5_raw = float(np.mean(np.any(preds_raw[:, 0:5] == true_labels_univ, axis=1)) * 100.0)

    # (b) Temperature-normalized ensemble
    preds_scaled = np.argsort(-ens_scaled[univ_indices], axis=1)
    top1_scaled = float(np.mean(preds_scaled[:, 0:1] == true_labels_univ) * 100.0)
    top5_scaled = float(np.mean(np.any(preds_scaled[:, 0:5] == true_labels_univ, axis=1)) * 100.0)

    print(f"Universal Failures Evaluated: n = {n_univ:,d}")
    print(f"  Raw Ensemble Recovery              : Top-1 = {top1_raw:.2f}%, Top-5 = {top5_raw:.1f}%")
    print(f"  Temperature-Normalized Recovery    : Top-1 = {top1_scaled:.2f}%, Top-5 = {top5_scaled:.1f}%")

    df_models = pd.DataFrame(model_summary_rows)

    # Append ensemble summary row
    ens_row = {
        "model": "12_model_ensemble_comparison",
        "fitted_temperature": np.nan,
        "cal_acc": np.nan, "cal_ece_before": np.nan, "cal_ece_after": np.nan,
        "cal_signed_gap_before": np.nan, "cal_signed_gap_after": np.nan,
        "eval_acc": np.nan, "eval_ece_before": np.nan, "eval_ece_after": np.nan,
        "eval_signed_gap_before": np.nan, "eval_signed_gap_after": np.nan,
        "conf_gap_before_pct": np.nan, "conf_gap_before_ci_low": np.nan, "conf_gap_before_ci_high": np.nan,
        "conf_gap_after_pct": np.nan, "conf_gap_after_ci_low": np.nan, "conf_gap_after_ci_high": np.nan,
        "auroc_before": np.nan, "auroc_before_ci_low": np.nan, "auroc_before_ci_high": np.nan,
        "auroc_after": np.nan, "auroc_after_ci_low": np.nan, "auroc_after_ci_high": np.nan,
    }
    # Add notes column
    df_models["notes"] = [
        f"T fit on 10k NLL. ECE before/after: cal {r['cal_ece_before']:.2f}%->{r['cal_ece_after']:.2f}%, eval {r['eval_ece_before']:.2f}%->{r['eval_ece_after']:.2f}%"
        for _, r in df_models.iterrows()
    ]
    ens_row["notes"] = (
        f"3,456 universal failures recovery: Raw Top-1 {top1_raw:.2f}%, Top-5 {top5_raw:.1f}%; "
        f"Temp-Normalized Top-1 {top1_scaled:.2f}%, Top-5 {top5_scaled:.1f}%"
    )
    df_models = pd.concat([df_models, pd.DataFrame([ens_row])], ignore_index=True)

    out_csv = out_dir / "rev_calibration_extras_summary.csv"
    df_models.to_csv(out_csv, index=False)
    print(f"\n[OK] Calibration summary saved -> {out_csv}")

    df_wrong = pd.DataFrame(conf_vs_wrongness_records)
    out_wrong = out_dir / "rev_confidence_vs_wrongness.csv"
    df_wrong.to_csv(out_wrong, index=False)
    print(f"[OK] Confidence vs. wrongness table saved -> {out_wrong}")

    print("\nModel Calibration Summary (Eval Split 40k):")
    print(df_models[["model", "fitted_temperature", "eval_acc", "eval_ece_before", "eval_ece_after", "conf_gap_before_pct", "conf_gap_after_pct", "auroc_before", "auroc_after"]].to_string(index=False))

    print("\n[SUCCESS] Module E completed.")
    if args.smoke:
        temp_dir.cleanup()
        print("[SMOKE] Cleaned up temporary directory.")


if __name__ == "__main__":
    main()
