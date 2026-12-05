#!/usr/bin/env python3
"""Extended Robustness Analysis C: Blind Controlled Audit Diagnostics & Annotator Separation.

Implements extended robustness diagnostics on the 300-image blind manual audit:
1. Control Error Wrongness Distribution & Artifact Prevalence:
   Examines the distribution of wrongness w in {1..11} among the 150 control items.
   Groups control errors into three wrongness tiers:
     - Tier 1: w in [1, 3]  (idiosyncratic, few models fail)
     - Tier 2: w in [4, 7]  (moderate consensus)
     - Tier 3: w in [8, 11] (near-universal)
   Reports sample count n, adjudicated label-space artifact prevalence (a+b+c) with Wilson 95% CIs,
   and compares directly with universal failures (w = 12, n=150, 56.67%).

2. Pre-Adjudication Annotator Separation:
   Evaluates raw annotations for Annotator 1 and Annotator 2 individually before adjudication:
     - Universal vs. Control artifact prevalence with Wilson 95% CIs.
     - Odds ratio and two-sided p-value from Fisher's exact test for each annotator independently.

3. Class-Matched Control Check:
   Identifies how many universal audit items (out of 150) belong to ImageNet classes that also
   contain at least one control audit item.
   If n_matched >= 40, computes the artifact rate difference and Fisher exact test restricted
   to those shared classes. If n_matched < 40, reports n and skips per specification.

4. Universal Bottom-50 Class Overlap:
   Identifies the overlap between classes represented in the audit and the universal bottom-50
   classes (the 50 classes with lowest accuracy on clean ImageNet across the 12-model suite).

PRIVACY & SECURITY GUARANTEES:
  - `data/audit_blind_key.csv` is read strictly in-memory within this script.
  - Per-item labels, individual filenames, and unblinded keys are NEVER printed to stdout
    or written to disk.
  - Output files contain ONLY aggregated sample counts, percentages, confidence intervals,
    and statistical test results.
  - An explicit assertion enforces that no per-item metadata exists in the exported summary.

Outputs:
  - analysis/revision_out/rev_audit_controls_summary.csv

Usage:
  Full run:
    .venv/bin/python analysis/rev_audit_controls.py
  Smoke test:
    .venv/bin/python analysis/rev_audit_controls.py --smoke
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
import time
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.nulls import wilson_ci


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extended Robustness: Audit Diagnostics & Controls")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="analysis/revision_out",
        help="Directory to save outputs (default: analysis/revision_out)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory containing audit sheets and key (default: data)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast smoke test with mock in-memory data in a temporary directory",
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


def load_in_memory_audit_data(data_dir: Path) -> pd.DataFrame:
    """Read blind key and annotation sheets strictly in memory without writing unblinded data."""
    key_path = data_dir / "audit_blind_key.csv"
    annot1_path = data_dir / "annot1_sheet.csv"
    annot2_path = data_dir / "annot2_sheet.csv"
    adjudicated_path = data_dir / "adjudicated_labels.csv"

    df_key = pd.read_csv(key_path)
    df_a1 = pd.read_csv(annot1_path)
    df_a2 = pd.read_csv(annot2_path)
    df_adj = pd.read_csv(adjudicated_path)

    # Validate row count
    assert len(df_key) == 300, f"Expected 300 items in key, found {len(df_key)}"
    assert len(df_a1) == 300, f"Expected 300 items in annot1 sheet, found {len(df_a1)}"
    assert len(df_a2) == 300, f"Expected 300 items in annot2 sheet, found {len(df_a2)}"

    # Build merged working dataframe
    records = []
    adj_map = dict(zip(df_adj["blind_id"], df_adj["final_label"]))

    # Map blind_id to annot1 and annot2 labels
    a1_map = dict(zip(df_a1["blind_id"], df_a1["annot1"]))
    a2_map = dict(zip(df_a2["blind_id"], df_a2["annot2"]))

    for _, row in df_key.iterrows():
        b_id = int(row["blind_id"])
        grp = str(row["group"])
        w = int(row["wrongness"])
        cls_idx = int(row["true_class_idx"])

        l1 = str(a1_map.get(b_id, "")).strip().lower()
        l2 = str(a2_map.get(b_id, "")).strip().lower()

        # If adjudicated, use final_label; else if consensus, use consensus label
        if b_id in adj_map:
            final_l = str(adj_map[b_id]).strip().lower()
        else:
            final_l = l1

        records.append({
            "blind_id": b_id,
            "group": grp,
            "wrongness": w,
            "true_class_idx": cls_idx,
            "annot1": l1,
            "annot2": l2,
            "final_label": final_l,
            "is_artifact_final": final_l in ["a", "b", "c"],
            "is_artifact_annot1": l1 in ["a", "b", "c"],
            "is_artifact_annot2": l2 in ["a", "b", "c"],
        })

    return pd.DataFrame(records)


def make_mock_audit_df() -> pd.DataFrame:
    """Generate synthetic in-memory audit dataframe for smoke testing."""
    rng = np.random.default_rng(42)
    records = []
    for i in range(1, 301):
        grp = "universal" if i <= 150 else "control"
        w = 12 if grp == "universal" else int(rng.integers(1, 12))
        cls_idx = int(rng.integers(0, 100))
        # Artifact with probability 0.55 if universal, 0.35 if control
        p_art = 0.55 if grp == "universal" else 0.35
        l1 = "a" if rng.random() < p_art else "d"
        l2 = "a" if rng.random() < p_art else "d"
        final_l = l1 if l1 == l2 else ("a" if rng.random() < p_art else "d")
        records.append({
            "blind_id": i,
            "group": grp,
            "wrongness": w,
            "true_class_idx": cls_idx,
            "annot1": l1,
            "annot2": l2,
            "final_label": final_l,
            "is_artifact_final": final_l in ["a", "b", "c"],
            "is_artifact_annot1": l1 in ["a", "b", "c"],
            "is_artifact_annot2": l2 in ["a", "b", "c"],
        })
    return pd.DataFrame(records)


def main() -> None:
    args = parse_args()
    print("=" * 80)
    print("EXTENDED ROBUSTNESS ANALYSIS C: AUDIT CONTROLS & ANNOTATOR SEPARATION")
    print(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Preflight Mode: {args.preflight} | Smoke Mode: {args.smoke}")
    print("=" * 80)

    data_dir = REPO_ROOT / args.data_dir

    if not args.smoke and not (data_dir / "audit_blind_key.csv").exists():
        print(f"\n[INFO] {data_dir / 'audit_blind_key.csv'} not found (audit key and raw annotations are withheld for privacy).")
        print("[INFO] Skipping audit controls evaluation.")
        print("[INFO] To test the audit pipeline with synthetic data, run:")
        print("       python analysis/score_audit.py --mock-annotations")
        print("       python analysis/rev_audit_controls.py --smoke")
        return

    # Required inputs specification: (Path, is_derived, description)
    required_inputs = [
        (data_dir / "audit_blind_key.csv", False, "Raw private audit blind key"),
        (data_dir / "annot1_sheet.csv", False, "Raw Annotator 1 evaluations"),
        (data_dir / "annot2_sheet.csv", False, "Raw Annotator 2 evaluations"),
        (data_dir / "adjudicated_labels.csv", True, "Derived adjudicated labels"),
        (REPO_ROOT / "analysis" / "revision_out" / "audit_results_final.csv", True, "Derived final audit summary"),
        (REPO_ROOT / "data" / "correctness_matrix_v2.npy", False, "Raw clean correctness matrix"),
        (REPO_ROOT / "data" / "imagenet_val_labels.npy", False, "Raw validation ground truth labels"),
    ]

    if not args.smoke:
        check_inputs_table(required_inputs)

    if args.preflight:
        print("\n--- Running Preflight Inspection & Dry Computation ---")
        df = load_in_memory_audit_data(data_dir)
        df_key = pd.read_csv(data_dir / "audit_blind_key.csv")
        df_a1 = pd.read_csv(data_dir / "annot1_sheet.csv")
        df_a2 = pd.read_csv(data_dir / "annot2_sheet.csv")
        df_adj = pd.read_csv(data_dir / "adjudicated_labels.csv")
        df_final = pd.read_csv(REPO_ROOT / "analysis" / "revision_out" / "audit_results_final.csv")

        print("[PREFLIGHT] Data shapes successfully verified:")
        print(f"  - audit_blind_key       : shape = {df_key.shape}")
        print(f"  - annot1_sheet          : shape = {df_a1.shape}")
        print(f"  - annot2_sheet          : shape = {df_a2.shape}")
        print(f"  - adjudicated_labels    : shape = {df_adj.shape}")
        print(f"  - audit_results_final   : shape = {df_final.shape}")
        print(f"  - in-memory merged df   : shape = {df.shape}")

        # Assert reference values reproduce: adjudicated artifact rates 56.7% and 34.0%
        u_items = df[df["group"] == "universal"]
        c_items = df[df["group"] == "control"]
        u_rate = float(u_items["is_artifact_final"].mean() * 100.0)
        c_rate = float(c_items["is_artifact_final"].mean() * 100.0)
        assert abs(u_rate - 56.6667) < 0.2, f"[PREFLIGHT ASSERTION FAILED] Universal artifact rate ({u_rate:.2f}%) not ~56.7%"
        assert abs(c_rate - 34.0000) < 0.2, f"[PREFLIGHT ASSERTION FAILED] Control artifact rate ({c_rate:.2f}%) not ~34.0%"
        print(f"[PREFLIGHT ASSERTION PASS] Adjudicated artifact rates reproduce: Universal = {u_rate:.1f}% (~56.7%), Control = {c_rate:.1f}% (~34.0%)")

        # 1-condition / 100-sample dry computation
        print("\n[PREFLIGHT] Running 1-condition / 100-sample dry computation...")
        df_dry = df.iloc[:100]
        t_dry = pd.crosstab(df_dry["group"], df_dry["is_artifact_final"])
        odds_dry, p_dry = stats.fisher_exact(t_dry)
        print(f"[PREFLIGHT] Dry Fisher test on 100 samples: OR = {odds_dry:.3f}, p = {p_dry:.4e}")

        print("\n[PREFLIGHT PASS] All input checks, data shapes, reference values, and dry computation verified successfully.")
        print("Exiting without writing any outputs to analysis/revision_out/.")
        sys.exit(0)

    if args.smoke:
        temp_dir = tempfile.TemporaryDirectory()
        out_dir = Path(temp_dir.name)
        print(f"[SMOKE] Redirecting outputs to temporary directory: {out_dir}")
        df = make_mock_audit_df()
        # Mock bottom 50
        bottom_50_classes = set(range(50))
    else:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        df = load_in_memory_audit_data(data_dir)

        # Compute bottom-50 classes from clean correctness matrix v2
        c_matrix = np.load(REPO_ROOT / "data" / "correctness_matrix_v2.npy")
        labels = np.load(REPO_ROOT / "data" / "imagenet_val_labels.npy")
        unique_classes, counts = np.unique(labels, return_counts=True)
        class_map = {cls: idx for idx, cls in enumerate(unique_classes)}
        label_idx = np.array([class_map[lbl] for lbl in labels], dtype=int)
        correct_sum = np.zeros(len(unique_classes), dtype=np.float64)
        np.add.at(correct_sum, label_idx, np.sum(c_matrix, axis=0))
        mean_class_acc = correct_sum / (counts * 12.0)
        sorted_bottom_indices = np.argsort(mean_class_acc)[:50]
        bottom_50_classes = set(unique_classes[sorted_bottom_indices])

    print(f"[OK] Audit data loaded strictly in-memory: {len(df)} total items.")

    summary_rows = []

    # --------------------------------------------------------------------------
    # 1. Control Wrongness Distribution & Artifact Prevalence by Bucket
    # --------------------------------------------------------------------------
    print("\n--- 1. Control Error Wrongness Distribution & Artifact Prevalence ---")
    df_ctrl = df[df["group"] == "control"].copy()
    df_univ = df[df["group"] == "universal"].copy()

    assert len(df_ctrl) == 150, f"Expected 150 control items, got {len(df_ctrl)}"
    assert len(df_univ) == 150, f"Expected 150 universal items, got {len(df_univ)}"

    # Universal baseline
    u_art_cnt = int(df_univ["is_artifact_final"].sum())
    u_art_pct = (u_art_cnt / 150.0) * 100.0
    u_ci_lo, u_ci_hi = wilson_ci(u_art_cnt, 150)
    summary_rows.append({
        "section": "1_wrongness_tiers",
        "category": "Universal failures (w=12)",
        "sample_count_n": 150,
        "artifact_count_k": u_art_cnt,
        "artifact_rate_pct": u_art_pct,
        "ci_95_low_pct": u_ci_lo * 100.0,
        "ci_95_high_pct": u_ci_hi * 100.0,
        "notes": "Adjudicated label-space artifacts (a+b+c)",
    })
    print(f"Universal Failures (w=12) : n = 150, Artifact Rate = {u_art_pct:.2f}% [{u_ci_lo*100.0:.2f}%, {u_ci_hi*100.0:.2f}%]")

    # Overall Control
    c_art_cnt = int(df_ctrl["is_artifact_final"].sum())
    c_art_pct = (c_art_cnt / 150.0) * 100.0
    c_ci_lo, c_ci_hi = wilson_ci(c_art_cnt, 150)
    summary_rows.append({
        "section": "1_wrongness_tiers",
        "category": "All Control errors (w=1..11)",
        "sample_count_n": 150,
        "artifact_count_k": c_art_cnt,
        "artifact_rate_pct": c_art_pct,
        "ci_95_low_pct": c_ci_lo * 100.0,
        "ci_95_high_pct": c_ci_hi * 100.0,
        "notes": "Overall matched control errors",
    })
    print(f"All Control Errors (w=1..11): n = 150, Artifact Rate = {c_art_pct:.2f}% [{c_ci_lo*100.0:.2f}%, {c_ci_hi*100.0:.2f}%]")

    if not args.smoke:
        assert abs(u_art_pct - 56.6667) < 0.2, f"[ASSERTION FAILED] Universal artifact rate ({u_art_pct:.2f}%) not ~56.7%"
        assert abs(c_art_pct - 34.0000) < 0.2, f"[ASSERTION FAILED] Control artifact rate ({c_art_pct:.2f}%) not ~34.0%"
        print(f"\n[ASSERTION PASS] Adjudicated artifact rates reproduce: Universal = {u_art_pct:.1f}% (~56.7%), Control = {c_art_pct:.1f}% (~34.0%)")

    # Three wrongness buckets
    buckets = [
        ("Control Tier 1 (w in [1, 3])", df_ctrl["wrongness"].between(1, 3)),
        ("Control Tier 2 (w in [4, 7])", df_ctrl["wrongness"].between(4, 7)),
        ("Control Tier 3 (w in [8, 11])", df_ctrl["wrongness"].between(8, 11)),
    ]

    for b_name, b_mask in buckets:
        sub = df_ctrl[b_mask]
        n_b = len(sub)
        k_b = int(sub["is_artifact_final"].sum()) if n_b > 0 else 0
        pct_b = (k_b / float(n_b) * 100.0) if n_b > 0 else 0.0
        lo_b, hi_b = wilson_ci(k_b, n_b) if n_b > 0 else (0.0, 0.0)
        summary_rows.append({
            "section": "1_wrongness_tiers",
            "category": b_name,
            "sample_count_n": n_b,
            "artifact_count_k": k_b,
            "artifact_rate_pct": pct_b,
            "ci_95_low_pct": lo_b * 100.0,
            "ci_95_high_pct": hi_b * 100.0,
            "notes": "Adjudicated label-space artifacts in wrongness bucket",
        })
        print(f"{b_name:<30}: n = {n_b:3d}, Artifact Rate = {pct_b:5.2f}% [{lo_b*100.0:5.2f}%, {hi_b*100.0:5.2f}%]")

    # --------------------------------------------------------------------------
    # 2. Pre-Adjudication Annotator Separation & Individual Fisher Tests
    # --------------------------------------------------------------------------
    print("\n--- 2. Pre-Adjudication Annotator Separation ---")
    for annot_idx, col_name in [(1, "is_artifact_annot1"), (2, "is_artifact_annot2")]:
        k_u = int(df_univ[col_name].sum())
        k_c = int(df_ctrl[col_name].sum())
        pct_u = (k_u / 150.0) * 100.0
        pct_c = (k_c / 150.0) * 100.0
        u_lo, u_hi = wilson_ci(k_u, 150)
        c_lo, c_hi = wilson_ci(k_c, 150)

        # 2x2 contingency table: [[univ_art, univ_valid], [ctrl_art, ctrl_valid]]
        table = [[k_u, 150 - k_u], [k_c, 150 - k_c]]
        res = stats.fisher_exact(table, alternative="two-sided")
        odds_ratio = float(res.statistic if hasattr(res, "statistic") else res[0])
        p_val = float(res.pvalue if hasattr(res, "pvalue") else res[1])

        summary_rows.append({
            "section": "2_annotator_separation",
            "category": f"Annotator {annot_idx} (Pre-Adjudication)",
            "sample_count_n": 300,
            "artifact_count_k": k_u + k_c,
            "artifact_rate_pct": np.nan,
            "ci_95_low_pct": np.nan,
            "ci_95_high_pct": np.nan,
            "notes": (
                f"Univ: {pct_u:.1f}% [{u_lo*100:.1f}%, {u_hi*100:.1f}%]; "
                f"Ctrl: {pct_c:.1f}% [{c_lo*100:.1f}%, {c_hi*100:.1f}%]; "
                f"OR = {odds_ratio:.3f}, Fisher p = {p_val:.4e}"
            ),
        })
        print(f"Annotator {annot_idx}: Universal = {pct_u:.1f}% [{u_lo*100:.1f}%, {u_hi*100:.1f}%] vs Control = {pct_c:.1f}% [{c_lo*100:.1f}%, {c_hi*100:.1f}%] | OR = {odds_ratio:.3f}, p = {p_val:.4e}")

    # --------------------------------------------------------------------------
    # 3. Class-Matched Control Check
    # --------------------------------------------------------------------------
    print("\n--- 3. Class-Matched Control Check ---")
    ctrl_classes: Set[int] = set(df_ctrl["true_class_idx"].unique())
    univ_classes: Set[int] = set(df_univ["true_class_idx"].unique())
    shared_classes: Set[int] = univ_classes.intersection(ctrl_classes)

    matched_univ = df_univ[df_univ["true_class_idx"].isin(shared_classes)]
    matched_ctrl = df_ctrl[df_ctrl["true_class_idx"].isin(shared_classes)]
    n_matched_univ = len(matched_univ)
    n_matched_ctrl = len(matched_ctrl)

    print(f"Number of shared classes represented in both sets : {len(shared_classes)}")
    print(f"Universal items belonging to shared classes        : n = {n_matched_univ} / 150")
    print(f"Control items belonging to shared classes          : n = {n_matched_ctrl} / 150")

    if n_matched_univ >= 40:
        k_mu = int(matched_univ["is_artifact_final"].sum())
        k_mc = int(matched_ctrl["is_artifact_final"].sum())
        pct_mu = (k_mu / float(n_matched_univ)) * 100.0
        pct_mc = (k_mc / float(n_matched_ctrl)) * 100.0
        table_m = [[k_mu, n_matched_univ - k_mu], [k_mc, n_matched_ctrl - k_mc]]
        res_m = stats.fisher_exact(table_m, alternative="two-sided")
        or_m = float(res_m.statistic if hasattr(res_m, "statistic") else res_m[0])
        p_m = float(res_m.pvalue if hasattr(res_m, "pvalue") else res_m[1])
        summary_rows.append({
            "section": "3_class_matched",
            "category": "Class-matched subset (shared classes)",
            "sample_count_n": n_matched_univ + n_matched_ctrl,
            "artifact_count_k": k_mu + k_mc,
            "artifact_rate_pct": pct_mu - pct_mc,
            "ci_95_low_pct": np.nan,
            "ci_95_high_pct": np.nan,
            "notes": f"n_univ={n_matched_univ} ({pct_mu:.1f}%), n_ctrl={n_matched_ctrl} ({pct_mc:.1f}%), Diff={pct_mu-pct_mc:.1f}%, OR={or_m:.3f}, Fisher p={p_m:.4e}",
        })
        print(f"[EVALUATED] n_matched >= 40: Univ {pct_mu:.1f}% vs Ctrl {pct_mc:.1f}%, Diff = {pct_mu-pct_mc:.1f}%, Fisher p = {p_m:.4e}")
    else:
        summary_rows.append({
            "section": "3_class_matched",
            "category": "Class-matched subset (shared classes)",
            "sample_count_n": n_matched_univ + n_matched_ctrl,
            "artifact_count_k": np.nan,
            "artifact_rate_pct": np.nan,
            "ci_95_low_pct": np.nan,
            "ci_95_high_pct": np.nan,
            "notes": f"n_matched={n_matched_univ} < 40: restricted test skipped per protocol specification",
        })
        print(f"[SKIPPED] n_matched = {n_matched_univ} (< 40 threshold). Reported n and skipped statistical test per specification.")

    # --------------------------------------------------------------------------
    # 4. Overlap with Universal Bottom-50 Classes
    # --------------------------------------------------------------------------
    print("\n--- 4. Overlap with Universal Bottom-50 Classes ---")
    univ_in_b50 = univ_classes.intersection(bottom_50_classes)
    ctrl_in_b50 = ctrl_classes.intersection(bottom_50_classes)

    print(f"Total unique classes in Universal audit (n=150) : {len(univ_classes)}")
    print(f"Total unique classes in Control audit (n=150)   : {len(ctrl_classes)}")
    print(f"Universal audit classes in Bottom-50            : {len(univ_in_b50)} / {len(univ_classes)} ({len(univ_in_b50)/len(univ_classes)*100.0:.1f}%)")
    print(f"Control audit classes in Bottom-50              : {len(ctrl_in_b50)} / {len(ctrl_classes)} ({len(ctrl_in_b50)/len(ctrl_classes)*100.0:.1f}%)")

    summary_rows.append({
        "section": "4_bottom50_overlap",
        "category": "Universal audited classes in Bottom-50",
        "sample_count_n": len(univ_classes),
        "artifact_count_k": len(univ_in_b50),
        "artifact_rate_pct": (len(univ_in_b50) / float(len(univ_classes))) * 100.0,
        "ci_95_low_pct": np.nan,
        "ci_95_high_pct": np.nan,
        "notes": f"{len(univ_in_b50)} of {len(univ_classes)} unique universal failure classes fall in bottom-50 lowest-accuracy classes",
    })
    summary_rows.append({
        "section": "4_bottom50_overlap",
        "category": "Control audited classes in Bottom-50",
        "sample_count_n": len(ctrl_classes),
        "artifact_count_k": len(ctrl_in_b50),
        "artifact_rate_pct": (len(ctrl_in_b50) / float(len(ctrl_classes))) * 100.0,
        "ci_95_low_pct": np.nan,
        "ci_95_high_pct": np.nan,
        "notes": f"{len(ctrl_in_b50)} of {len(ctrl_classes)} unique control error classes fall in bottom-50 lowest-accuracy classes",
    })

    # Export aggregated summary CSV
    df_summary = pd.DataFrame(summary_rows)

    # STRICT ASSERTION: verify no individual item metadata is present in output dataframe
    forbidden_cols = ["blind_id", "filename", "image_index", "original_filename", "true_class_name", "annot1", "annot2"]
    for col in forbidden_cols:
        assert col not in df_summary.columns, f"SECURITY VIOLATION: Per-item column '{col}' detected in export dataframe!"

    out_csv = out_dir / "rev_audit_controls_summary.csv"
    df_summary.to_csv(out_csv, index=False)
    print(f"\n[OK] Aggregated audit summary saved -> {out_csv}")
    print("[OK] Confirmed zero per-item labels or keys written to disk.")

    print("\n[SUCCESS] Module C completed.")
    if args.smoke:
        temp_dir.cleanup()
        print("[SMOKE] Cleaned up temporary directory.")


if __name__ == "__main__":
    main()
