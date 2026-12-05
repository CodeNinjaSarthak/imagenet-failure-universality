#!/usr/bin/env python3
"""Score the blind, controlled manual audit of ImageNet-1K failures.

Computes:
  1. Inter-annotator reliability:
     - 4-class Cohen's kappa across categories {a, b, c, d}.
     - Binary Cohen's kappa for label-space artifacts ({a, b, c}) vs. hard-but-valid (d).
  2. Adjudication export:
     - Disagreements between annot1 and annot2 saved to data/audit_adjudication_needed.csv.
  3. Category distribution & Wilson 95% CIs:
     - Universal failures (150 images) vs. non-universal control errors (150 images).
  4. Statistical test:
     - Fisher's exact test and 2x2 contingency chi-square testing enrichment of
       label-space artifacts in universal failures vs. control.

SAFETY GUARANTEE:
  When --mock-annotations is provided for smoke testing, all temporary sheets and keys
  are created and processed inside a temporary directory and NEVER touch repo files.

Run:
    python analysis/score_audit.py
Smoke test:
    python analysis/score_audit.py --mock-annotations
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy import stats

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.nulls import cohen_kappa, wilson_ci


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score Blind Controlled Audit")
    parser.add_argument(
        "--sheet",
        type=str,
        default="data/audit_blind_sheet.csv",
        help="Path to annotated blind sheet",
    )
    parser.add_argument(
        "--key",
        type=str,
        default="data/audit_blind_key.csv",
        help="Path to private adjudication key",
    )
    parser.add_argument(
        "--adjudicated",
        type=str,
        default=None,
        help="Path to adjudicated labels CSV (blind_id, annot1, annot2, final_label)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="analysis/revision_out",
        help="Output directory for results",
    )
    parser.add_argument(
        "--mock-annotations",
        action="store_true",
        help="Generate synthetic annotations in a temporary directory for smoke testing (never touches repo data)",
    )
    return parser.parse_args()


def multiclass_cohen_kappa(y1: list[str], y2: list[str], categories: list[str]) -> float:
    """Multi-class Cohen's kappa using pure numpy."""
    cat_map = {cat: i for i, cat in enumerate(categories)}
    K = len(categories)
    conf_mat = np.zeros((K, K), dtype=np.float64)

    for a, b in zip(y1, y2):
        if a in cat_map and b in cat_map:
            conf_mat[cat_map[a], cat_map[b]] += 1.0

    n_total = np.sum(conf_mat)
    if n_total == 0:
        return 0.0

    p_o = np.trace(conf_mat) / n_total
    row_sums = np.sum(conf_mat, axis=1) / n_total
    col_sums = np.sum(conf_mat, axis=0) / n_total
    p_e = np.sum(row_sums * col_sums)

    if p_e >= 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return float((p_o - p_e) / (1.0 - p_e))


def run_scoring(
    sheet_path: Path,
    key_path: Path,
    out_dir: Path,
    adjud_export_path: Path,
    adjudicated_path: Path | None = None,
) -> None:
    df_sheet = pd.read_csv(sheet_path)
    df_key = pd.read_csv(key_path)

    # Merge on blind_id
    merged = pd.merge(df_sheet, df_key, on="blind_id", suffixes=("", "_key"))
    valid_mask = merged["annot1"].notna() & merged["annot2"].notna()
    merged = merged[valid_mask].copy()

    n_labeled = len(merged)
    print(f"Total labeled samples: {n_labeled} / {len(df_sheet)}")

    if n_labeled == 0:
        print("[WARN] No labeled rows found. Fill in 'annot1' and 'annot2' columns in the sheet.")
        return

    a1 = merged["annot1"].astype(str).str.strip().str.lower().tolist()
    a2 = merged["annot2"].astype(str).str.strip().str.lower().tolist()
    categories = ["a", "b", "c", "d"]
    cat_names = {
        "a": "a (Confusable Pair)",
        "b": "b (Multi-Label)",
        "c": "c (Mislabeled GT)",
        "d": "d (Hard-but-Valid)",
        "artifact": "Label-Space Artifact (a+b+c)",
    }

    # 1. Pre-Adjudication Inter-Annotator Agreement
    kappa_4class = multiclass_cohen_kappa(a1, a2, categories)

    # Binary: label-space artifact {a, b, c} vs hard-but-valid {d}
    b1 = np.array([1 if x in ["a", "b", "c"] else 0 for x in a1])
    b2 = np.array([1 if x in ["a", "b", "c"] else 0 for x in a2])
    kappa_binary = cohen_kappa(b1, b2)

    agreement_raw = float(np.mean(np.array(a1) == np.array(a2)))
    n_agree = int(np.sum(np.array(a1) == np.array(a2)))
    disag_mask = np.array(a1) != np.array(a2)
    n_disag = int(np.sum(disag_mask))

    print(f"\n======================================================================")
    print(f"PRE-ADJUDICATION INTER-ANNOTATOR AGREEMENT")
    print(f"======================================================================")
    print(f"Total Samples Evaluated        : {n_labeled} / {len(df_sheet)}")
    print(f"Raw Agreement (Identical Label): {agreement_raw * 100:.2f}% ({n_agree} / {n_labeled})")
    print(f"Overall 4-Class Cohen's Kappa  : {kappa_4class:.4f}")
    print(f"Binary Artifact Cohen's Kappa  : {kappa_binary:.4f}")
    print(f"Disagreements Requiring Adjud. : {n_disag} ({n_disag / n_labeled * 100:.1f}%)")

    # Confusion matrix between Annotator 1 and Annotator 2 (all samples)
    conf_matrix = pd.DataFrame(
        0,
        index=[f"Annot1_{c}" for c in categories],
        columns=[f"Annot2_{c}" for c in categories],
    )
    for x1, x2 in zip(a1, a2):
        if x1 in categories and x2 in categories:
            conf_matrix.loc[f"Annot1_{x1}", f"Annot2_{x2}"] += 1

    # Confusion matrix on disagreements only (off-diagonal)
    conf_matrix_disag = pd.DataFrame(
        0,
        index=[f"Annot1_{c}" for c in categories],
        columns=[f"Annot2_{c}" for c in categories],
    )
    for x1, x2 in zip(a1, a2):
        if x1 != x2 and x1 in categories and x2 in categories:
            conf_matrix_disag.loc[f"Annot1_{x1}", f"Annot2_{x2}"] += 1

    print(f"\nAnnotator 1 (rows) vs Annotator 2 (columns) Confusion Matrix (Disagreements Only):")
    print(conf_matrix_disag)

    is_adjudicated = adjudicated_path is not None

    if not is_adjudicated:
        # Pre-adjudication export for disagreements
        disagreements = merged[disag_mask]
        if len(disagreements) > 0:
            disag_cols = ["blind_id", "filename", "true_class_name", "annot1", "annot2", "group", "is_universal", "wrongness", "notes"]
            avail_cols = [c for c in disag_cols if c in disagreements.columns]
            disagreements[avail_cols].to_csv(adjud_export_path, index=False)
            print(f"\nExported adjudication sheet -> {adjud_export_path}")

        # Default to annot1 before adjudication
        assigned = [x1 if x1 == x2 else x1 for x1, x2 in zip(a1, a2)]
        merged["category"] = assigned
        merged["was_disagreement"] = disag_mask
        merged["is_artifact"] = merged["category"].isin(["a", "b", "c"]).astype(int)
        print("\n[NOTE] Pre-adjudication scoring: unresolved disagreements default to Annotator 1.")

    else:
        # Adjudicated mode
        if not adjudicated_path.exists():
            raise FileNotFoundError(f"Adjudicated labels file not found: {adjudicated_path}")

        df_adj = pd.read_csv(adjudicated_path)
        required_cols = {"blind_id", "final_label"}
        if not required_cols.issubset(df_adj.columns):
            raise ValueError(f"Adjudication file must contain columns {required_cols}, found {df_adj.columns.tolist()}")

        df_adj["blind_id_str"] = df_adj["blind_id"].astype(str).str.strip()
        df_adj["final_label_clean"] = df_adj["final_label"].fillna("").astype(str).str.strip().str.lower()

        adj_map = dict(zip(df_adj["blind_id_str"], df_adj["final_label_clean"]))

        # Fail loudly if any disagreement lacks a valid adjudicated label
        disag_df = merged[disag_mask]
        missing_ids = []
        for _, row in disag_df.iterrows():
            bid = str(row["blind_id"]).strip()
            lbl = adj_map.get(bid, "")
            if lbl not in categories:
                missing_ids.append(row["blind_id"])

        if missing_ids:
            raise ValueError(
                f"Adjudication incomplete! {len(missing_ids)} disagreement(s) lack a valid adjudicated label in {set(categories)}: {missing_ids}"
            )

        # Build final labels: consensus if agreed, else adjudicated label
        final_labels = []
        for i, (x1, x2) in enumerate(zip(a1, a2)):
            if x1 == x2:
                final_labels.append(x1)
            else:
                bid = str(merged.iloc[i]["blind_id"]).strip()
                final_labels.append(adj_map[bid])

        merged["category"] = final_labels
        merged["was_disagreement"] = disag_mask
        merged["is_artifact"] = merged["category"].isin(["a", "b", "c"]).astype(int)

        print(f"\nFinal labels built: {n_agree} consensus ({n_agree / n_labeled * 100:.1f}%) + {n_disag} adjudicated ({n_disag / n_labeled * 100:.1f}%). Total = {n_labeled}")

    # Proportions for Universal vs Control (primary: group, fallback: is_universal)
    if "group" in merged.columns:
        univ_grp = merged[merged["group"] == "universal"]
        ctrl_grp = merged[merged["group"] == "control"]
    elif "is_universal" in merged.columns:
        univ_grp = merged[merged["is_universal"] == 1]
        ctrl_grp = merged[merged["is_universal"] == 0]
    else:
        raise ValueError("Neither 'group' nor 'is_universal' found in key.")

    n_u = len(univ_grp)
    n_c = len(ctrl_grp)
    print(f"\nUniversal samples evaluated: {n_u}")
    print(f"Control samples evaluated  : {n_c}")

    header_title = "FINAL ADJUDICATED CATEGORY BREAKDOWN & WILSON 95% CIs" if is_adjudicated else "CATEGORY BREAKDOWN & WILSON 95% CIs (PRE-ADJUDICATION)"
    print(f"\n======================================================================")
    print(header_title)
    print(f"======================================================================")
    print(f"{'Category':<32} {'Universal %':<16} {'Universal 95% CI':<22} {'Control %':<16} {'Control 95% CI':<22}")
    print("-" * 110)

    # For consensus vs adjudicated breakdown if adjudicated
    df_cons = merged[~merged["was_disagreement"]]
    df_adj_items = merged[merged["was_disagreement"]]
    n_cons = len(df_cons)
    n_adj = len(df_adj_items)

    results_table = []
    split_table = []

    for cat in ["a", "b", "c", "d"]:
        k_u = int((univ_grp["category"] == cat).sum()) if n_u > 0 else 0
        k_c = int((ctrl_grp["category"] == cat).sum()) if n_c > 0 else 0
        p_u = (k_u / n_u) if n_u > 0 else 0.0
        p_c = (k_c / n_c) if n_c > 0 else 0.0
        ci_u = wilson_ci(k_u, n_u)
        ci_c = wilson_ci(k_c, n_c)

        c_cons = int((df_cons["category"] == cat).sum()) if n_cons > 0 else 0
        c_adj = int((df_adj_items["category"] == cat).sum()) if n_adj > 0 else 0
        c_tot = int((merged["category"] == cat).sum())
        p_cons = (c_cons / n_cons * 100.0) if n_cons > 0 else 0.0
        p_adj = (c_adj / n_adj * 100.0) if n_adj > 0 else 0.0
        p_tot = (c_tot / n_labeled * 100.0) if n_labeled > 0 else 0.0

        print(f"{cat_names[cat]:<32} {p_u*100:6.2f}% ({k_u:2d})   [{ci_u[0]*100:5.2f}%, {ci_u[1]*100:5.2f}%]   {p_c*100:6.2f}% ({k_c:2d})   [{ci_c[0]*100:5.2f}%, {ci_c[1]*100:5.2f}%]")
        results_table.append({
            "category": cat,
            "category_name": cat_names[cat],
            "universal_count": k_u,
            "universal_total": n_u,
            "universal_pct": p_u * 100.0,
            "universal_ci_low": ci_u[0] * 100.0,
            "universal_ci_high": ci_u[1] * 100.0,
            "control_count": k_c,
            "control_total": n_c,
            "control_pct": p_c * 100.0,
            "control_ci_low": ci_c[0] * 100.0,
            "control_ci_high": ci_c[1] * 100.0,
            "consensus_count": c_cons,
            "consensus_pct": p_cons,
            "adjudicated_count": c_adj,
            "adjudicated_pct": p_adj,
            "all_count": c_tot,
            "all_pct": p_tot,
        })
        split_table.append({
            "category": cat,
            "category_name": cat_names[cat],
            "consensus_count": c_cons,
            "consensus_pct": p_cons,
            "adjudicated_count": c_adj,
            "adjudicated_pct": p_adj,
            "all_count": c_tot,
            "all_pct": p_tot,
        })

    # Summary row for label-space artifacts
    art_u = int(univ_grp["is_artifact"].sum()) if n_u > 0 else 0
    art_c = int(ctrl_grp["is_artifact"].sum()) if n_c > 0 else 0
    p_art_u = (art_u / n_u) if n_u > 0 else 0.0
    p_art_c = (art_c / n_c) if n_c > 0 else 0.0
    ci_art_u = wilson_ci(art_u, n_u)
    ci_art_c = wilson_ci(art_c, n_c)

    c_cons_art = int(df_cons["is_artifact"].sum()) if n_cons > 0 else 0
    c_adj_art = int(df_adj_items["is_artifact"].sum()) if n_adj > 0 else 0
    c_tot_art = int(merged["is_artifact"].sum())
    p_cons_art = (c_cons_art / n_cons * 100.0) if n_cons > 0 else 0.0
    p_adj_art = (c_adj_art / n_adj * 100.0) if n_adj > 0 else 0.0
    p_tot_art = (c_tot_art / n_labeled * 100.0) if n_labeled > 0 else 0.0

    print("-" * 110)
    print(f"{cat_names['artifact']:<32} {p_art_u*100:6.2f}% ({art_u:2d})   [{ci_art_u[0]*100:5.2f}%, {ci_art_u[1]*100:5.2f}%]   {p_art_c*100:6.2f}% ({art_c:2d})   [{ci_art_c[0]*100:5.2f}%, {ci_art_c[1]*100:5.2f}%]")
    results_table.append({
        "category": "artifact",
        "category_name": cat_names["artifact"],
        "universal_count": art_u,
        "universal_total": n_u,
        "universal_pct": p_art_u * 100.0,
        "universal_ci_low": ci_art_u[0] * 100.0,
        "universal_ci_high": ci_art_u[1] * 100.0,
        "control_count": art_c,
        "control_total": n_c,
        "control_pct": p_art_c * 100.0,
        "control_ci_low": ci_art_c[0] * 100.0,
        "control_ci_high": ci_art_c[1] * 100.0,
        "consensus_count": c_cons_art,
        "consensus_pct": p_cons_art,
        "adjudicated_count": c_adj_art,
        "adjudicated_pct": p_adj_art,
        "all_count": c_tot_art,
        "all_pct": p_tot_art,
    })
    split_table.append({
        "category": "artifact",
        "category_name": cat_names["artifact"],
        "consensus_count": c_cons_art,
        "consensus_pct": p_cons_art,
        "adjudicated_count": c_adj_art,
        "adjudicated_pct": p_adj_art,
        "all_count": c_tot_art,
        "all_pct": p_tot_art,
    })

    # Statistical test: 2x2 contingency table
    table = np.array([
        [art_u, n_u - art_u],
        [art_c, n_c - art_c],
    ])
    odds_ratio, p_fisher = stats.fisher_exact(table)
    chi2, p_chi2, _, _ = stats.chi2_contingency(table)

    print(f"\n--- Statistical Test: Universal vs. Control Artifact Rate ---")
    print(f"2x2 Contingency Table:\n{table}")
    print(f"Odds Ratio (Universal / Control): {odds_ratio:.4f}")
    print(f"Fisher's Exact Test p-value     : {p_fisher:.4e}")
    print(f"Chi-Square Statistic            : {chi2:.4f} (p = {p_chi2:.4e})")

    if is_adjudicated:
        print(f"\n======================================================================")
        print(f"CONSENSUS (N={n_cons}) vs. ADJUDICATED (N={n_adj}) CATEGORY MOVEMENT")
        print(f"======================================================================")
        print(f"{'Category':<32} {'Consensus % (N)':<20} {'Adjudicated % (N)':<20} {'All Final % (N)':<20}")
        print("-" * 92)
        for row in split_table[:-1]:
            print(f"{row['category_name']:<32} {row['consensus_pct']:5.1f}% ({row['consensus_count']:2d})         {row['adjudicated_pct']:5.1f}% ({row['adjudicated_count']:2d})         {row['all_pct']:5.1f}% ({row['all_count']:2d})")
        print("-" * 92)
        art_row = split_table[-1]
        print(f"{art_row['category_name']:<32} {art_row['consensus_pct']:5.1f}% ({art_row['consensus_count']:2d})         {art_row['adjudicated_pct']:5.1f}% ({art_row['adjudicated_count']:2d})         {art_row['all_pct']:5.1f}% ({art_row['all_count']:2d})")

        out_csv = out_dir / "audit_results_final.csv"
        pd.DataFrame(results_table).to_csv(out_csv, index=False)
        print(f"\nSaved final results table -> {out_csv}")

        # Generate audit_final_summary.md
        md_lines = [
            "# Blind Controlled Audit: Final Adjudicated Results Summary",
            "",
            "## 1. Pre-Adjudication Inter-Annotator Agreement",
            f"- **Total Samples Evaluated**: {n_labeled} / {len(df_sheet)}",
            f"- **Raw Agreement (Identical Labels)**: {agreement_raw * 100:.2f}% ({n_agree} / {n_labeled})",
            f"- **4-Class Cohen's Kappa**: {kappa_4class:.4f}",
            f"- **Binary Label-Space Artifact Kappa**: {kappa_binary:.4f}",
            f"- **Disagreements Requiring Adjudication**: {n_disag} ({n_disag / n_labeled * 100:.1f}%)",
            "",
            "### Annotator 1 vs. Annotator 2 Confusion Matrix (All Samples)",
            "| Annotator 1 \\ Annotator 2 | a (Confusable) | b (Multi-label) | c (Mislabeled) | d (Hard-but-valid) | Total |",
            "|---|---|---|---|---|---|",
        ]
        for cat1 in categories:
            row_counts = [conf_matrix.loc[f"Annot1_{cat1}", f"Annot2_{cat2}"] for cat2 in categories]
            row_total = sum(row_counts)
            md_lines.append(f"| **{cat_names[cat1]}** | " + " | ".join(str(c) for c in row_counts) + f" | **{row_total}** |")

        col_totals = [sum(conf_matrix.loc[f"Annot1_{cat1}", f"Annot2_{cat2}"] for cat1 in categories) for cat2 in categories]
        md_lines.append(f"| **Total** | " + " | ".join(str(c) for c in col_totals) + f" | **{sum(col_totals)}** |")

        md_lines.extend([
            "",
            "### Annotator 1 vs. Annotator 2 Disagreements Only (Off-Diagonal)",
            "| Annotator 1 \\ Annotator 2 | a (Confusable) | b (Multi-label) | c (Mislabeled) | d (Hard-but-valid) | Total |",
            "|---|---|---|---|---|---|",
        ])
        for cat1 in categories:
            row_counts = [conf_matrix_disag.loc[f"Annot1_{cat1}", f"Annot2_{cat2}"] for cat2 in categories]
            row_total = sum(row_counts)
            md_lines.append(f"| **{cat_names[cat1]}** | " + " | ".join(str(c) for c in row_counts) + f" | **{row_total}** |")

        col_disag_totals = [sum(conf_matrix_disag.loc[f"Annot1_{cat1}", f"Annot2_{cat2}"] for cat1 in categories) for cat2 in categories]
        md_lines.append(f"| **Total** | " + " | ".join(str(c) for c in col_disag_totals) + f" | **{sum(col_disag_totals)}** |")

        md_lines.extend([
            "",
            "## 2. Adjudication & Category Movement",
            f"- **Consensus Items**: {n_agree} ({n_agree / n_labeled * 100:.1f}%)",
            f"- **Adjudicated Items**: {n_disag} ({n_disag / n_labeled * 100:.1f}%)",
            "",
            "| Category | Consensus Items (N) | Consensus (%) | Adjudicated Items (N) | Adjudicated (%) | Final Total (N) | Final Total (%) |",
            "|---|---|---|---|---|---|---|",
        ])
        for row in split_table:
            md_lines.append(
                f"| {row['category_name']} | {row['consensus_count']} | {row['consensus_pct']:.1f}% | {row['adjudicated_count']} | {row['adjudicated_pct']:.1f}% | {row['all_count']} | {row['all_pct']:.1f}% |"
            )

        md_lines.extend([
            "",
            "## 3. Final Category Breakdown (Universal vs. Control)",
            "| Category | Universal Count | Universal % | Universal 95% CI | Control Count | Control % | Control 95% CI |",
            "|---|---|---|---|---|---|---|",
        ])
        for row in results_table:
            md_lines.append(
                f"| {row['category_name']} | {row['universal_count']} / {row['universal_total']} | {row['universal_pct']:.2f}% | [{row['universal_ci_low']:.2f}%, {row['universal_ci_high']:.2f}%] | {row['control_count']} / {row['control_total']} | {row['control_pct']:.2f}% | [{row['control_ci_low']:.2f}%, {row['control_ci_high']:.2f}%] |"
            )

        md_lines.extend([
            "",
            "## 4. Statistical Significance (Label-Space Artifact Enrichment)",
            "- **2x2 Contingency Table (Artifact vs. Hard-but-Valid)**:",
            f"  - Universal: {art_u} artifacts, {n_u - art_u} hard-but-valid (Total: {n_u})",
            f"  - Control: {art_c} artifacts, {n_c - art_c} hard-but-valid (Total: {n_c})",
            f"- **Odds Ratio**: {odds_ratio:.4f}",
            f"- **Fisher's Exact Test p-value**: {p_fisher:.4e}",
            f"- **Chi-Square Statistic**: {chi2:.4f} (p = {p_chi2:.4e})",
            "",
            f"**Conclusion**: {'Statistically significant enrichment of label-space artifacts in universal failures (p < 0.05).' if p_fisher < 0.05 else 'No statistically significant difference (p >= 0.05).'}",
        ])

        summary_md_path = out_dir / "audit_final_summary.md"
        summary_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        print(f"Saved final summary report -> {summary_md_path}")

    else:
        out_csv = out_dir / "audit_results_summary.csv"
        pd.DataFrame(results_table).to_csv(out_csv, index=False)
        print(f"\nSaved summary table -> {out_csv}")


def main() -> None:
    args = parse_args()

    print("=" * 80)
    print("Scoring Blind Controlled ImageNet Audit")
    print("=" * 80)

    if args.mock_annotations:
        print("[MOCK MODE] Running mock test in an isolated temporary directory.")
        print("[MOCK MODE] Repo data files will NOT be touched.")
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            tmp_sheet = tmp_path / "mock_blind_sheet.csv"
            tmp_key = tmp_path / "mock_blind_key.csv"
            tmp_out = tmp_path / "out"
            tmp_out.mkdir()
            tmp_adjud_needed = tmp_out / "audit_adjudication_needed.csv"
            tmp_adjud_labels = tmp_path / "mock_adjudicated_labels.csv"

            # Create mock 300-sample dataset
            rng = np.random.default_rng(42)
            is_univ = np.array([1] * 150 + [0] * 150)
            perm = rng.permutation(300)
            is_univ = is_univ[perm]

            cats_u = ["a", "b", "c", "d"]
            probs_u = [0.35, 0.25, 0.15, 0.25]
            cats_c = ["a", "b", "c", "d"]
            probs_c = [0.15, 0.15, 0.10, 0.60]

            annot1_list = []
            annot2_list = []

            for u in is_univ:
                if u == 1:
                    c1 = rng.choice(cats_u, p=probs_u)
                    c2 = c1 if rng.random() < 0.80 else rng.choice(cats_u)
                else:
                    c1 = rng.choice(cats_c, p=probs_c)
                    c2 = c1 if rng.random() < 0.80 else rng.choice(cats_c)
                annot1_list.append(c1)
                annot2_list.append(c2)

            df_mock_sheet = pd.DataFrame({
                "blind_id": np.arange(1, 301),
                "filename": [f"blind_{i:03d}.jpg" for i in range(1, 301)],
                "true_class_name": ["mock_class"] * 300,
                "annot1": annot1_list,
                "annot2": annot2_list,
                "notes": [""] * 300,
            })
            df_mock_sheet.to_csv(tmp_sheet, index=False)

            groups = ["universal" if u == 1 else "control" for u in is_univ]
            df_mock_key = pd.DataFrame({
                "blind_id": np.arange(1, 301),
                "image_index": np.arange(1, 301),
                "group": groups,
                "wrongness": [12 if u == 1 else 6 for u in is_univ],
                "true_class_idx": [0] * 300,
                "original_filename": [f"ILSVRC2012_val_{i:08d}.JPEG" for i in range(1, 301)],
            })
            df_mock_key.to_csv(tmp_key, index=False)

            print("\n>>> Phase 1: Pre-adjudication scoring verification...")
            run_scoring(tmp_sheet, tmp_key, tmp_out, tmp_adjud_needed)
            assert tmp_adjud_needed.exists(), "Disagreement export failed to create file."

            df_disag = pd.read_csv(tmp_adjud_needed)
            print(f">>> Disagreements exported: {len(df_disag)}")
            assert len(df_disag) > 0, "Expected mock disagreements."

            print("\n>>> Phase 2: Testing missing adjudication failure guard...")
            # Incomplete adjudication test: omit the first disagreement
            df_incomplete = pd.DataFrame({
                "blind_id": df_disag["blind_id"].iloc[1:],
                "annot1": df_disag["annot1"].iloc[1:],
                "annot2": df_disag["annot2"].iloc[1:],
                "final_label": ["a"] * (len(df_disag) - 1),
            })
            tmp_incomplete = tmp_path / "incomplete_adjud.csv"
            df_incomplete.to_csv(tmp_incomplete, index=False)
            try:
                run_scoring(tmp_sheet, tmp_key, tmp_out, tmp_adjud_needed, tmp_incomplete)
                raise AssertionError("Expected ValueError on incomplete adjudication, but succeeded.")
            except ValueError as e:
                print(f"  -> Caught expected error for missing adjudication: {e}")

            print("\n>>> Phase 3: Testing full adjudicated scoring pipeline...")
            # Complete adjudication: assign labels
            adj_choices = ["a", "b", "c", "d"]
            adj_labels = [rng.choice(adj_choices) for _ in range(len(df_disag))]
            df_complete = pd.DataFrame({
                "blind_id": df_disag["blind_id"],
                "annot1": df_disag["annot1"],
                "annot2": df_disag["annot2"],
                "final_label": adj_labels,
            })
            df_complete.to_csv(tmp_adjud_labels, index=False)

            run_scoring(tmp_sheet, tmp_key, tmp_out, tmp_adjud_needed, tmp_adjud_labels)

            out_csv = tmp_out / "audit_results_final.csv"
            out_md = tmp_out / "audit_final_summary.md"
            assert out_csv.exists(), "audit_results_final.csv not created."
            assert out_md.exists(), "audit_final_summary.md not created."
            assert out_md.stat().st_size > 500, "audit_final_summary.md appears truncated."

            print("\n[MOCK MODE COMPLETE] Isolated mock scoring verified successfully.")
            return

    # Real mode
    sheet_p = REPO_ROOT / args.sheet
    key_p = REPO_ROOT / args.key
    out_dir = REPO_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    adjud_export_p = REPO_ROOT / "data" / "audit_adjudication_needed.csv"
    adjud_labels_p = (REPO_ROOT / args.adjudicated) if args.adjudicated else None

    if not sheet_p.exists() or not key_p.exists():
        print(f"[ERROR] Sheet or Key not found: {sheet_p}, {key_p}")
        print("Run 'python analysis/make_blind_audit.py' first.")
        sys.exit(1)

    run_scoring(sheet_p, key_p, out_dir, adjud_export_p, adjud_labels_p)
    print("=" * 80)
    print("Audit scoring completed.")


if __name__ == "__main__":
    main()
