#!/usr/bin/env python3
"""Merge Independent Annotations for the ImageNet-1K Blind Audit.

Combines data/annot1_sheet.csv and data/annot2_sheet.csv into
data/audit_annotated_sheet.csv formatted for analysis/score_audit.py.

Validation Checks:
  1. Both annotator sheets exist and contain all 300 rows matching blind_ids.
  2. All labels in annot1 and annot2 belong strictly to {'a', 'b', 'c', 'd'}.
  3. Reports missing/unlabeled items with row indices and blind_ids.
  4. Computes raw agreement percentage and disagreement count.

Usage:
    uv run python analysis/merge_annotations.py
Custom Paths:
    uv run python analysis/merge_annotations.py --annot1 data/annot1_sheet.csv --annot2 data/annot2_sheet.csv --output data/audit_annotated_sheet.csv
Smoke test (temp dir only, zero real data touched):
    uv run python analysis/merge_annotations.py --mock
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
from typing import Dict, List, Set, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_LABELS = {"a", "b", "c", "d"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge Blind Audit Annotations")
    parser.add_argument(
        "--annot1",
        type=str,
        default="data/annot1_sheet.csv",
        help="Path to annotator 1 sheet (default: data/annot1_sheet.csv)",
    )
    parser.add_argument(
        "--annot2",
        type=str,
        default="data/annot2_sheet.csv",
        help="Path to annotator 2 sheet (default: data/annot2_sheet.csv)",
    )
    parser.add_argument(
        "--blind-sheet",
        type=str,
        default="data/audit_blind_sheet.csv",
        help="Path to reference blind sheet (default: data/audit_blind_sheet.csv)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/audit_annotated_sheet.csv",
        help="Path to output merged sheet (default: data/audit_annotated_sheet.csv)",
    )
    parser.add_argument(
        "--expected-rows",
        type=int,
        default=300,
        help="Expected total number of rows (default: 300)",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Export merged sheet even if some rows are missing/unlabeled (warns instead of raising error)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run self-contained smoke test in a temporary directory",
    )
    return parser.parse_args()


def atomic_save_csv(df: pd.DataFrame, dest_path: Path) -> None:
    """Save dataframe to CSV atomically to prevent corrupted writes."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.parent / f".{dest_path.name}.{os.getpid()}.tmp"
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, dest_path)


def validate_sheet(df: pd.DataFrame, annot_col: str, name: str, expected_rows: int) -> Tuple[List[int], List[Tuple[int, str]]]:
    """Validate sheet length, columns, and verify labels are in {a, b, c, d}.

    Returns:
      (missing_blind_ids, invalid_labels_list)
    """
    if len(df) != expected_rows:
        raise ValueError(
            f"Row count mismatch in {name}: expected {expected_rows} rows, found {len(df)}."
        )

    if "blind_id" not in df.columns:
        raise ValueError(f"Missing required column 'blind_id' in {name}.")
    if annot_col not in df.columns:
        raise ValueError(f"Missing required column '{annot_col}' in {name}.")

    missing_ids: List[int] = []
    invalid_labels: List[Tuple[int, str]] = []

    for _, row in df.iterrows():
        b_id = int(row["blind_id"])
        val = row[annot_col]

        if pd.isna(val) or str(val).strip() == "":
            missing_ids.append(b_id)
        else:
            clean_val = str(val).strip().lower()
            if clean_val not in VALID_LABELS:
                invalid_labels.append((b_id, str(val)))

    return missing_ids, invalid_labels


def merge_sheets(
    annot1_path: Path,
    annot2_path: Path,
    blind_path: Path,
    output_path: Path,
    expected_rows: int = 300,
    allow_incomplete: bool = False,
) -> pd.DataFrame:
    """Merge annot1 and annot2 sheets into audit_annotated_sheet.csv."""
    if not annot1_path.exists():
        raise FileNotFoundError(f"Annotator 1 sheet not found: {annot1_path}")
    if not annot2_path.exists():
        raise FileNotFoundError(f"Annotator 2 sheet not found: {annot2_path}")

    df1 = pd.read_csv(annot1_path)
    df2 = pd.read_csv(annot2_path)

    # 1. Validate both annotator sheets
    missing1, invalid1 = validate_sheet(df1, "annot1", str(annot1_path.name), expected_rows)
    missing2, invalid2 = validate_sheet(df2, "annot2", str(annot2_path.name), expected_rows)

    # Check alignment
    if not (df1["blind_id"].values == df2["blind_id"].values).all():
        raise ValueError("Blind IDs in annotator 1 and annotator 2 sheets do not match in sequence!")

    has_errors = False
    if invalid1:
        has_errors = True
        print(f"[ERROR] Annotator 1 has {len(invalid1)} invalid label(s) not in {VALID_LABELS}:")
        for b_id, bad_lbl in invalid1[:10]:
            print(f"  blind_id {b_id}: '{bad_lbl}'")

    if invalid2:
        has_errors = True
        print(f"[ERROR] Annotator 2 has {len(invalid2)} invalid label(s) not in {VALID_LABELS}:")
        for b_id, bad_lbl in invalid2[:10]:
            print(f"  blind_id {b_id}: '{bad_lbl}'")

    if missing1:
        print(f"[WARN] Annotator 1 is missing {len(missing1)} / {expected_rows} label(s): blind_ids {missing1[:15]}{'...' if len(missing1) > 15 else ''}")
        if not allow_incomplete:
            has_errors = True

    if missing2:
        print(f"[WARN] Annotator 2 is missing {len(missing2)} / {expected_rows} label(s): blind_ids {missing2[:15]}{'...' if len(missing2) > 15 else ''}")
        if not allow_incomplete:
            has_errors = True

    if has_errors:
        err_parts = []
        if invalid1 or invalid2:
            err_parts.append(f"{len(invalid1) + len(invalid2)} invalid label(s)")
        if missing1 or missing2:
            err_parts.append(f"{len(missing1) + len(missing2)} missing/unlabeled row(s)")
        raise ValueError(
            f"Validation failed due to {', '.join(err_parts)}. Both annotators must complete all samples with valid categories {{a,b,c,d}} before merging."
        )

    # 2. Build merged dataframe
    # Use reference blind sheet for metadata if present, else df1
    if blind_path.exists():
        df_merged = pd.read_csv(blind_path)
    else:
        df_merged = df1[["blind_id", "filename", "true_class_name"]].copy()

    df_merged["annot1"] = df1["annot1"].astype(str).str.strip().str.lower().replace({"nan": ""})
    df_merged["annot2"] = df2["annot2"].astype(str).str.strip().str.lower().replace({"nan": ""})

    # Merge notes if present
    notes_list: List[str] = []
    n1_col = "notes" if "notes" in df1.columns else None
    n2_col = "notes" if "notes" in df2.columns else None

    for i in range(len(df_merged)):
        n1 = str(df1.at[i, n1_col]).strip() if n1_col and pd.notna(df1.at[i, n1_col]) else ""
        n2 = str(df2.at[i, n2_col]).strip() if n2_col and pd.notna(df2.at[i, n2_col]) else ""
        if n1 and n2:
            notes_list.append(f"annot1: {n1} | annot2: {n2}")
        elif n1:
            notes_list.append(f"annot1: {n1}")
        elif n2:
            notes_list.append(f"annot2: {n2}")
        else:
            notes_list.append("")
    df_merged["notes"] = notes_list

    # Ensure required columns matching score_audit.py input format
    required_cols = ["blind_id", "filename", "true_class_name", "annot1", "annot2", "notes"]
    df_merged = df_merged[required_cols]

    # Save merged sheet atomically
    atomic_save_csv(df_merged, output_path)
    print(f"\n[OK] Successfully merged annotations -> {output_path}")

    # 3. Summary statistics
    completed_mask = (df_merged["annot1"] != "") & (df_merged["annot2"] != "")
    n_completed = int(completed_mask.sum())
    print(f"Total rows in sheet       : {len(df_merged)}")
    print(f"Both annotators completed : {n_completed} / {len(df_merged)}")

    if n_completed > 0:
        a1 = df_merged.loc[completed_mask, "annot1"]
        a2 = df_merged.loc[completed_mask, "annot2"]
        agreements = int((a1 == a2).sum())
        disagreements = n_completed - agreements
        pct = agreements / n_completed * 100.0
        print(f"Raw agreement             : {pct:.2f}% ({agreements}/{n_completed})")
        print(f"Disagreements             : {disagreements} / {n_completed}")

        print("\nCategory Distribution:")
        print(f"  Annotator 1 : {dict(a1.value_counts())}")
        print(f"  Annotator 2 : {dict(a2.value_counts())}")

    return df_merged


# ==============================================================================
# MOCK / SMOKE TESTING ROUTINES
# ==============================================================================

def run_mock_smoke_test() -> None:
    """Run an isolated smoke test for merge_annotations in a temporary directory."""
    print("=" * 70)
    print("SMOKE TEST: Blind Audit Annotation Merger (--mock)")
    print("=" * 70)

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)

        # 1. Generate 6 mock blind items
        mock_items = [
            (1, "img_001.jpg", "tench", "a", "a"),
            (2, "img_002.jpg", "goldfish", "b", "b"),
            (3, "img_003.jpg", "great_white_shark", "c", "c"),
            (4, "img_004.jpg", "tiger_shark", "d", "d"),
            (5, "img_005.jpg", "hammerhead", "a", "b"),  # disagreement
            (6, "img_006.jpg", "electric_ray", "d", "d"),
        ]

        blind_p = tmp_dir / "audit_blind_sheet.csv"
        df_blind = pd.DataFrame([
            {"blind_id": b_id, "filename": fname, "true_class_name": cname, "annot1": "", "annot2": "", "notes": ""}
            for b_id, fname, cname, _, _ in mock_items
        ])
        df_blind.to_csv(blind_p, index=False)

        # 2. Create valid annot1 and annot2 sheets
        a1_p = tmp_dir / "annot1_sheet.csv"
        a2_p = tmp_dir / "annot2_sheet.csv"

        df_a1 = df_blind.copy()
        df_a1["annot1"] = [a1 for _, _, _, a1, _ in mock_items]
        df_a1["notes"] = ["note1" if i == 0 else "" for i in range(len(mock_items))]
        df_a1.to_csv(a1_p, index=False)

        df_a2 = df_blind.copy()
        df_a2["annot2"] = [a2 for _, _, _, _, a2 in mock_items]
        df_a2["notes"] = ["note2" if i == 0 else "" for i in range(len(mock_items))]
        df_a2.to_csv(a2_p, index=False)

        out_merged = tmp_dir / "audit_annotated_sheet.csv"

        print("[TEST 1/3] Merging valid mock annotations (6 samples)...")
        df_merged = merge_sheets(
            annot1_path=a1_p,
            annot2_path=a2_p,
            blind_path=blind_p,
            output_path=out_merged,
            expected_rows=6,
        )
        assert out_merged.exists(), "Merged output file was not created"
        assert len(df_merged) == 6, f"Expected 6 rows, got {len(df_merged)}"
        assert list(df_merged.columns) == ["blind_id", "filename", "true_class_name", "annot1", "annot2", "notes"]
        assert df_merged.at[0, "notes"] == "annot1: note1 | annot2: note2"
        print("  -> Valid merge and column formatting verified.")

        # 3. Test Invalid Label Detection
        print("[TEST 2/3] Verifying invalid label detection (e.g. 'x')...")
        df_bad = df_a1.copy()
        df_bad.at[0, "annot1"] = "x"  # invalid
        bad_p = tmp_dir / "bad_annot.csv"
        df_bad.to_csv(bad_p, index=False)

        caught_invalid = False
        try:
            merge_sheets(
                annot1_path=bad_p,
                annot2_path=a2_p,
                blind_path=blind_p,
                output_path=tmp_dir / "should_fail.csv",
                expected_rows=6,
            )
        except ValueError as e:
            caught_invalid = True
            assert "invalid label" in str(e).lower()
        assert caught_invalid, "Failed to catch invalid label 'x'"
        print("  -> Invalid label rejection verified.")

        # 4. Test Missing Label Detection
        print("[TEST 3/3] Verifying missing label detection...")
        df_missing = df_a1.copy()
        df_missing.at[2, "annot1"] = ""  # blank
        missing_p = tmp_dir / "missing_annot.csv"
        df_missing.to_csv(missing_p, index=False)

        caught_missing = False
        try:
            merge_sheets(
                annot1_path=missing_p,
                annot2_path=a2_p,
                blind_path=blind_p,
                output_path=tmp_dir / "should_fail.csv",
                expected_rows=6,
            )
        except ValueError as e:
            caught_missing = True
            assert "validation failed" in str(e).lower()
        assert caught_missing, "Failed to catch missing label"
        print("  -> Missing label detection verified.")

        # Check that no repo files were modified
        for f in REPO_ROOT.glob("data/annot*.csv"):
            raise AssertionError(f"Smoke test leaked file into repository data: {f}")

        print("=" * 70)
        print("[OK] ALL MERGER SMOKE TESTS PASSED (Zero real data touched).")
        print("=" * 70)


def main() -> None:
    args = parse_args()
    if args.mock:
        run_mock_smoke_test()
        return

    a1_p = Path(args.annot1) if Path(args.annot1).is_absolute() else REPO_ROOT / args.annot1
    a2_p = Path(args.annot2) if Path(args.annot2).is_absolute() else REPO_ROOT / args.annot2
    blind_p = Path(args.blind_sheet) if Path(args.blind_sheet).is_absolute() else REPO_ROOT / args.blind_sheet
    out_p = Path(args.output) if Path(args.output).is_absolute() else REPO_ROOT / args.output

    print("=" * 70)
    print("Merge Blind Audit Annotations")
    print(f"Annotator 1 Sheet: {a1_p}")
    print(f"Annotator 2 Sheet: {a2_p}")
    print(f"Output Sheet     : {out_p}")
    print(f"Expected Samples : {args.expected_rows}")
    print("=" * 70)

    merge_sheets(
        annot1_path=a1_p,
        annot2_path=a2_p,
        blind_path=blind_p,
        output_path=out_p,
        expected_rows=args.expected_rows,
        allow_incomplete=args.allow_incomplete,
    )


if __name__ == "__main__":
    main()
