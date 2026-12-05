#!/usr/bin/env python3
"""Blind Manual Audit Adjudication Viewer for ImageNet-1K Failures.

Standardized blinded interface for adjudicating inter-annotator disagreements.
Adjudicators evaluate the 73 disagreements between Annotator 1 and Annotator 2
without access to model predictions, error convergence, or group membership
(universal failure vs. control error).

Key Requirements:
  1. Strict Blinding: Never reads or references data/audit_blind_key.csv.
     Does not display group, wrongness, or model predictions.
  2. Display: Large image display with title strictly:
     "blind_id | true label: <name> | i/73".
  3. Side Panel: Displays rubric legend, plus:
     "Annotator 1: X | Annotator 2: Y" for each disagreement.
  4. Output: Saves to data/adjudicated_labels.csv with atomic writes.
     Columns: blind_id, annot1, annot2, final_label.
  5. Resumable: Automatically resumes at the first unadjudicated item on startup.
     Shows "adjudicated X/73".
  6. Controls:
     - a / b / c / d : Assign final label & auto-advance to next unadjudicated sample.
     - Left / Right  : Navigate to previous / next disagreement.
     - u             : Undo last action and jump back.
     - s             : Skip without modifying.
     - q             : Save and quit cleanly.

Usage:
    uv run python analysis/adjudicate_viewer.py
Custom Paths:
    uv run python analysis/adjudicate_viewer.py --input data/audit_adjudication_needed.csv --output data/adjudicated_labels.csv
Smoke test (temp dir only, zero real data touched):
    uv run python analysis/adjudicate_viewer.py --mock
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

# Backend configuration: prefer macOS native or TkAgg for desktop interactivity
import matplotlib
for backend in ["MacOSX", "TkAgg"]:
    try:
        matplotlib.use(backend)
        break
    except Exception:
        pass
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]

RUBRIC_CATEGORIES = {
    "a": "Confusable Pair / Fine-Grained Synonym",
    "b": "Multi-Label / Prominent Co-occurrence",
    "c": "Mislabeled Ground Truth",
    "d": "Hard-but-Valid Classification Error",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blind Audit Adjudication Viewer")
    parser.add_argument(
        "--input",
        type=str,
        default="data/audit_adjudication_needed.csv",
        help="Path to disagreements CSV (default: data/audit_adjudication_needed.csv)",
    )
    parser.add_argument(
        "--img-dir",
        type=str,
        default="data/audit_images_blind",
        help="Path to blind images folder (default: data/audit_images_blind)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/adjudicated_labels.csv",
        help="Path to adjudicated output CSV (default: data/adjudicated_labels.csv)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run self-contained smoke test with mock data in a temporary directory",
    )
    return parser.parse_args()


def atomic_save_csv(df: pd.DataFrame, dest_path: Path) -> None:
    """Save dataframe to CSV atomically to prevent data corruption upon interrupt."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.parent / f".{dest_path.name}.{os.getpid()}.tmp"
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, dest_path)


class BlindAdjudicationApp:
    def __init__(
        self,
        disag_path: Path,
        img_dir: Path,
        output_path: Path,
        interactive: bool = True,
    ) -> None:
        self.disag_path = Path(disag_path)
        self.img_dir = Path(img_dir)
        self.output_path = Path(output_path)
        self.interactive = interactive

        if not self.disag_path.exists():
            raise FileNotFoundError(f"Adjudication input sheet not found at: {self.disag_path}")

        raw_df = pd.read_csv(self.disag_path)
        # Adapt to available columns: ensure blind_id, filename, true_class_name, annot1, annot2
        req_cols = ["blind_id", "filename", "true_class_name", "annot1", "annot2"]
        for c in req_cols:
            if c not in raw_df.columns:
                raise ValueError(f"Required column '{c}' missing from {self.disag_path}")

        # Strictly ignore any non-blind columns (e.g. group, wrongness, predictions)
        self.df = raw_df[req_cols].copy()
        if "notes" in raw_df.columns:
            self.df["notes"] = raw_df["notes"].fillna("").astype(str)
        else:
            self.df["notes"] = ""

        # Load existing adjudication if resuming
        if self.output_path.exists():
            print(f"[INFO] Resuming from existing adjudication sheet: {self.output_path}")
            existing_df = pd.read_csv(self.output_path)
            if "final_label" in existing_df.columns:
                # Merge on blind_id to preserve progress
                label_map = dict(zip(existing_df["blind_id"], existing_df["final_label"]))
                self.df["final_label"] = self.df["blind_id"].map(label_map).fillna("").astype(str).str.strip().str.lower()
            else:
                self.df["final_label"] = ""
        else:
            self.df["final_label"] = ""
            # Save initial template atomically
            self.save()

        self.df["final_label"] = self.df["final_label"].fillna("").astype(str).str.strip().str.lower()
        self.total = len(self.df)

        # History stack for undo support: stores (index, previous_value)
        self.undo_stack: List[Tuple[int, str]] = []

        # Find first unadjudicated item for resumption
        unadjudicated_indices = self.df.index[self.df["final_label"] == ""].tolist()
        if unadjudicated_indices:
            self.idx = int(unadjudicated_indices[0])
            print(f"[INFO] Resuming at first unadjudicated item: #{self.idx + 1} / {self.total} (Blind ID: {self.df.at[self.idx, 'blind_id']})")
        else:
            self.idx = 0
            print(f"[INFO] All {self.total} items already adjudicated. Starting at item 1.")

        if self.interactive:
            self.setup_ui()

    def count_adjudicated(self) -> int:
        return int((self.df["final_label"] != "").sum())

    def save(self) -> None:
        """Save exclusively the required adjudication schema: blind_id, annot1, annot2, final_label."""
        out_cols = ["blind_id", "annot1", "annot2", "final_label"]
        if "notes" in self.df.columns:
            out_cols.append("notes")
        save_df = self.df[out_cols].copy()
        atomic_save_csv(save_df, self.output_path)

    def setup_ui(self) -> None:
        self.fig = plt.figure(figsize=(13.5, 7.5))
        # Two-panel layout: large image on left, rubric legend & disagreement comparison on right
        self.gs = self.fig.add_gridspec(
            1, 2, width_ratios=[3.2, 1.8], left=0.04, right=0.96, top=0.92, bottom=0.06, wspace=0.12
        )
        self.ax_img = self.fig.add_subplot(self.gs[0, 0])
        self.ax_legend = self.fig.add_subplot(self.gs[0, 1])
        self.ax_legend.axis("off")

        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.render()

    def render(self) -> None:
        if not self.interactive:
            return

        row = self.df.iloc[self.idx]
        blind_id = row["blind_id"]
        true_name = str(row["true_class_name"])
        img_name = str(row["filename"])
        annot1 = str(row["annot1"]).strip().lower()
        annot2 = str(row["annot2"]).strip().lower()
        final_lbl = str(row["final_label"]).strip().lower()

        img_path = self.img_dir / img_name

        # 1. Render Image (Left Panel)
        self.ax_img.clear()
        if img_path.exists():
            try:
                img = Image.open(img_path).convert("RGB")
                self.ax_img.imshow(img)
            except Exception as e:
                self.ax_img.text(0.5, 0.5, f"Error loading image:\n{e}", ha="center", va="center")
        else:
            self.ax_img.text(0.5, 0.5, f"Image file not found:\n{img_name}", ha="center", va="center")

        self.ax_img.axis("off")
        # Strict blinding: blind_id | true label: <name> | i/73
        title_str = f"{blind_id} | true label: {true_name} | {self.idx + 1}/{self.total}"
        self.ax_img.set_title(title_str, fontsize=13, fontweight="bold", pad=12)

        # 2. Render Rubric & Disagreement Status (Right Panel)
        self.ax_legend.clear()
        self.ax_legend.axis("off")

        n_adj = self.count_adjudicated()
        pct = (n_adj / self.total * 100.0) if self.total > 0 else 0.0

        a1_desc = f"[{annot1}] {RUBRIC_CATEGORIES.get(annot1, '')}"
        a2_desc = f"[{annot2}] {RUBRIC_CATEGORIES.get(annot2, '')}"
        final_disp = f"[{final_lbl}] {RUBRIC_CATEGORIES.get(final_lbl, '')}" if final_lbl else "(unadjudicated)"

        lines = [
            "=== BLIND AUDIT: ADJUDICATION SESSION ===",
            f"Progress: adjudicated {n_adj} / {self.total} ({pct:.1f}%)",
            f"Disagreement Item #{self.idx + 1} (Blind ID: {blind_id})",
            "-" * 44,
            "DISAGREEMENT FOR THIS SAMPLE:",
            f"  Annotator 1 : {a1_desc}",
            f"  Annotator 2 : {a2_desc}",
            f"  Final Label : {final_disp}",
            "-" * 44,
            "RUBRIC CATEGORIES (from docs/audit_rubric.md):",
            "",
            "[a] Confusable Pair / Fine-Grained Synonym",
            "    Near-indistinguishable visual concepts or synonyms.",
            "",
            "[b] Multi-Label / Prominent Co-occurrence",
            "    Multiple prominent, valid objects from different classes.",
            "    Secondary class occupies >=20% foreground/focus.",
            "",
            "[c] Mislabeled Ground Truth",
            "    Label is factually incorrect, inverted, or absent.",
            "",
            "[d] Hard-but-Valid Classification Error",
            "    True label unambiguous; failure from visual difficulty.",
            "",
            "ADJUDICATION PRECEDENCE RULE:",
            "  If consensus cannot be reached, code 'd' is given",
            "  conservative precedence.",
            "-" * 44,
            "KEYBOARD CONTROLS:",
            "  a / b / c / d : Assign final label & advance",
            "  ← / →       : Previous / Next disagreement",
            "  u           : Undo last action",
            "  s           : Skip (keep current label)",
            "  q           : Save & Quit",
        ]

        text_content = "\n".join(lines)
        self.ax_legend.text(
            0.02,
            0.98,
            text_content,
            ha="left",
            va="top",
            fontsize=8.5,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8f9fa", edgecolor="#ced4da", alpha=0.9),
            transform=self.ax_legend.transAxes,
        )

        self.fig.canvas.draw_idle()

    def advance_to_next_unadjudicated(self) -> None:
        """Advance to next unadjudicated item, or next sequential if all subsequent are resolved."""
        subsequent = [
            i for i in range(self.idx + 1, self.total) if self.df.at[i, "final_label"] == ""
        ]
        if subsequent:
            self.idx = subsequent[0]
        elif self.idx < self.total - 1:
            self.idx += 1
        else:
            earlier = [i for i in range(0, self.idx) if self.df.at[i, "final_label"] == ""]
            if earlier:
                self.idx = earlier[0]

    def on_key(self, event) -> None:
        key = event.key.lower() if event.key else ""

        # Category labeling keys: a, b, c, d
        if key in ("a", "b", "c", "d"):
            old_val = self.df.at[self.idx, "final_label"]
            self.undo_stack.append((self.idx, old_val))
            self.df.at[self.idx, "final_label"] = key
            self.save()
            print(f"[Item {self.idx + 1}/{self.total}] Blind ID {self.df.at[self.idx, 'blind_id']} -> Final: [{key}] {RUBRIC_CATEGORIES[key]}")
            self.advance_to_next_unadjudicated()
            self.render()

        # Undo key: u
        elif key == "u":
            if self.undo_stack:
                prev_idx, prev_val = self.undo_stack.pop()
                self.df.at[prev_idx, "final_label"] = prev_val
                self.save()
                self.idx = prev_idx
                print(f"[UNDO] Reverted item {self.idx + 1} to '{prev_val or '(unadjudicated)'}'")
                self.render()
            else:
                print("[UNDO] Nothing to undo.")

        # Navigation: Left arrow (previous)
        elif key in ("left", "p"):
            if self.idx > 0:
                self.idx -= 1
                self.render()

        # Navigation: Right arrow (next)
        elif key in ("right", "n"):
            if self.idx < self.total - 1:
                self.idx += 1
                self.render()

        # Skip: s
        elif key == "s":
            if self.idx < self.total - 1:
                self.idx += 1
                self.render()

        # Quit: q
        elif key == "q":
            self.save()
            print(f"\n[INFO] Progress saved ({self.count_adjudicated()}/{self.total} adjudicated). Exiting viewer.")
            plt.close(self.fig)


# ==============================================================================
# MOCK / SMOKE TESTING ROUTINES
# ==============================================================================

def run_mock_smoke_test() -> None:
    """Run an isolated smoke test in a temporary directory without touching real data."""
    print("=" * 70)
    print("SMOKE TEST: Blind Audit Adjudication Viewer (--mock)")
    print("=" * 70)

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        img_dir = tmp_dir / "mock_images"
        img_dir.mkdir(parents=True, exist_ok=True)

        # 1. Create 6 synthetic JPEG images
        mock_data = [
            (5, "mock_005.jpg", "hog", "d", "a"),
            (6, "mock_006.jpg", "stole", "b", "d"),
            (8, "mock_008.jpg", "minivan", "c", "b"),
            (9, "mock_009.jpg", "measuring_cup", "b", "d"),
            (12, "mock_012.jpg", "ballplayer", "a", "b"),
            (17, "mock_017.jpg", "Band_Aid", "c", "d"),
        ]

        for _, fname, _, _, _ in mock_data:
            img = Image.new("RGB", (128, 128), color=(100, 150, 200))
            img.save(img_dir / fname)

        # 2. Create mock audit_adjudication_needed.csv (including extra columns to verify filtering)
        disag_path = tmp_dir / "audit_adjudication_needed.csv"
        df_disag = pd.DataFrame([
            {
                "blind_id": b_id,
                "filename": fname,
                "true_class_name": cname,
                "annot1": a1,
                "annot2": a2,
                "group": "control",       # must be ignored
                "wrongness": 11,           # must be ignored
                "notes": "",
            }
            for b_id, fname, cname, a1, a2 in mock_data
        ])
        df_disag.to_csv(disag_path, index=False)

        out_adj = tmp_dir / "adjudicated_labels.csv"

        # 3. Instantiate App non-interactively
        print("[TEST 1/5] Initializing adjudication viewer in temporary directory...")
        app = BlindAdjudicationApp(
            disag_path=disag_path,
            img_dir=img_dir,
            output_path=out_adj,
            interactive=False,
        )
        assert app.idx == 0
        assert app.count_adjudicated() == 0
        print("  -> App initialized successfully at item 0.")

        # 4. Simulate simulated keypresses
        class MockEvent:
            def __init__(self, key: str):
                self.key = key

        print("[TEST 2/5] Simulating adjudication keypresses (d, b)...")
        app.on_key(MockEvent("d"))
        assert app.df.at[0, "final_label"] == "d"
        assert app.idx == 1
        assert out_adj.exists(), "Adjudicated CSV was not autosaved"

        app.on_key(MockEvent("b"))
        assert app.df.at[1, "final_label"] == "b"
        assert app.idx == 2
        print("  -> Adjudication and auto-advancing validated.")

        # 5. Simulate Undo (u)
        print("[TEST 3/5] Simulating undo (u)...")
        app.on_key(MockEvent("u"))
        assert app.df.at[1, "final_label"] == ""
        assert app.idx == 1
        print("  -> Undo functionality and state restoration validated.")

        # Re-assign 'c' to item 1
        app.on_key(MockEvent("c"))
        assert app.df.at[1, "final_label"] == "c"
        assert app.idx == 2

        # 6. Verify Navigation (left, right, skip)
        print("[TEST 4/5] Simulating navigation (left, right, skip)...")
        app.on_key(MockEvent("left"))
        assert app.idx == 1
        app.on_key(MockEvent("right"))
        assert app.idx == 2
        app.on_key(MockEvent("s"))
        assert app.idx == 3
        print("  -> Navigation keys validated.")

        # 7. Verify Atomic Resumption
        print("[TEST 5/5] Testing resumption at first unadjudicated item...")
        app2 = BlindAdjudicationApp(
            disag_path=disag_path,
            img_dir=img_dir,
            output_path=out_adj,
            interactive=False,
        )
        assert app2.idx == 2, f"Expected resumption at index 2, got {app2.idx}"
        assert app2.count_adjudicated() == 2, f"Expected 2 adjudicated, got {app2.count_adjudicated()}"
        print("  -> Resumption verified: jumped directly to first unadjudicated item (index 2).")

        # Verify output file columns
        saved_df = pd.read_csv(out_adj)
        assert list(saved_df.columns[:4]) == ["blind_id", "annot1", "annot2", "final_label"]
        assert "group" not in saved_df.columns, "Leaked 'group' into adjudicated output!"
        assert "wrongness" not in saved_df.columns, "Leaked 'wrongness' into adjudicated output!"

        # Confirm zero repository files were touched
        for f in REPO_ROOT.glob("data/adjudicated_labels*.csv"):
            raise AssertionError(f"Smoke test leaked file into repository data: {f}")

        print("=" * 70)
        print("[OK] ALL ADJUDICATION SMOKE TESTS PASSED (Zero real data touched).")
        print("=" * 70)


def main() -> None:
    args = parse_args()
    if args.mock:
        run_mock_smoke_test()
        return

    disag_p = Path(args.input) if Path(args.input).is_absolute() else REPO_ROOT / args.input
    img_d = Path(args.img_dir) if Path(args.img_dir).is_absolute() else REPO_ROOT / args.img_dir
    out_p = Path(args.output) if Path(args.output).is_absolute() else REPO_ROOT / args.output

    print("=" * 70)
    print("Blind Audit Adjudication Viewer")
    print(f"Disagreements CSV : {disag_p}")
    print(f"Images Directory  : {img_d}")
    print(f"Output Sheet      : {out_p}")
    print("=" * 70)

    app = BlindAdjudicationApp(
        disag_path=disag_p,
        img_dir=img_d,
        output_path=out_p,
        interactive=True,
    )
    plt.show()


if __name__ == "__main__":
    main()
