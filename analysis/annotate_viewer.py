#!/usr/bin/env python3
"""Blind Manual Audit Annotation Viewer for ImageNet-1K Failures.

Standardized blinded annotation interface for independent annotators.
Each annotator evaluates 300 blinded images without access to model
predictions, error convergence, or group membership (universal vs. control).

Key Requirements:
  1. Blinding: Only displays "blind_id / 300 | true label: <true_class_name>".
     Never reads or references data/audit_blind_key.csv.
  2. Isolated Output: Saves exclusively to data/annot{N}_sheet.csv with atomic writes.
  3. Resumable: Automatically resumes at the first unlabeled sample on startup.
  4. Rubric Legend: Displays rubric categories and boundary definitions beside the image.
  5. Controls:
     - a / b / c / d : Assign category and auto-advance to next unlabeled sample.
     - Left / Right  : Navigate to previous / next sample.
     - u             : Undo last action and jump back.
     - s             : Skip without modifying.
     - q             : Save and quit cleanly.

Usage:
    uv run python analysis/annotate_viewer.py --annotator 1
    uv run python analysis/annotate_viewer.py --annotator 2

Smoke test (no real data touched):
    uv run python analysis/annotate_viewer.py --mock
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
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

RUBRIC_DESCRIPTIONS = {
    "a": "Near-indistinguishable visual concepts or biological sub-species.\nRequires specialized guide/measurements to separate.",
    "b": "Multiple prominent, valid objects from different ImageNet classes.\nSecondary class occupies >=20% foreground/focus.",
    "c": "Ground-truth label is factually incorrect, inverted, or missing\nentirely from the visual scene.",
    "d": "Ground-truth unambiguously primary; scene not multi-label/synonym.\nFailure caused by visual difficulty (occlusion, pose, lighting).",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blind Audit Annotation Viewer")
    parser.add_argument(
        "--annotator",
        type=int,
        choices=[1, 2],
        default=1,
        help="Annotator ID (1 or 2). Writes exclusively to data/annot{N}_sheet.csv",
    )
    parser.add_argument(
        "--sheet",
        type=str,
        default="data/audit_blind_sheet.csv",
        help="Path to initial blind sheet (default: data/audit_blind_sheet.csv)",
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
        default=None,
        help="Path to annotator output CSV (default: data/annot{N}_sheet.csv)",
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


class BlindAnnotatorApp:
    def __init__(
        self,
        sheet_path: Path,
        img_dir: Path,
        output_path: Path,
        annotator_id: int,
        interactive: bool = True,
    ) -> None:
        self.sheet_path = Path(sheet_path)
        self.img_dir = Path(img_dir)
        self.output_path = Path(output_path)
        self.annotator_id = annotator_id
        self.annot_col = f"annot{annotator_id}"
        self.other_col = f"annot{2 if annotator_id == 1 else 1}"
        self.interactive = interactive

        # Load existing annotator sheet if present (resuming), or initialize from blind sheet
        if self.output_path.exists():
            print(f"[INFO] Resuming from existing annotator sheet: {self.output_path}")
            self.df = pd.read_csv(self.output_path)
        else:
            print(f"[INFO] Initializing new annotator sheet from: {self.sheet_path}")
            if not self.sheet_path.exists():
                raise FileNotFoundError(f"Blind sheet not found at: {self.sheet_path}")
            self.df = pd.read_csv(self.sheet_path)
            # Ensure annot columns exist and blank out other annotator's column for privacy
            for col in ["annot1", "annot2", "notes"]:
                if col not in self.df.columns:
                    self.df[col] = ""
            self.df[self.other_col] = ""
            atomic_save_csv(self.df, self.output_path)

        # Standardize annotation strings
        self.df[self.annot_col] = self.df[self.annot_col].fillna("").astype(str).str.strip().str.lower()
        self.total = len(self.df)

        # History stack for undo support: stores (index, previous_value)
        self.undo_stack: List[Tuple[int, str]] = []

        # Find first unlabeled item for resumption
        unlabeled_indices = self.df.index[self.df[self.annot_col] == ""].tolist()
        if unlabeled_indices:
            self.idx = int(unlabeled_indices[0])
            print(f"[INFO] Resuming at first unlabeled sample: index {self.idx + 1} / {self.total}")
        else:
            self.idx = 0
            print(f"[INFO] All {self.total} samples already labeled. Starting at sample 1.")

        if self.interactive:
            self.setup_ui()

    def count_labeled(self) -> int:
        return int((self.df[self.annot_col] != "").sum())

    def save(self) -> None:
        atomic_save_csv(self.df, self.output_path)

    def setup_ui(self) -> None:
        self.fig = plt.figure(figsize=(13, 7.5))
        # Two-panel layout: large image on left, rubric legend & controls on right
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
        # Blinding requirement: ONLY blind_id / 300 | true label: <true_class_name>
        title_str = f"{blind_id} / {self.total} | true label: {true_name}"
        self.ax_img.set_title(title_str, fontsize=13, fontweight="bold", pad=12)

        # 2. Render Rubric & Status Legend (Right Panel)
        self.ax_legend.clear()
        self.ax_legend.axis("off")

        n_labeled = self.count_labeled()
        curr_label = self.df.at[self.idx, self.annot_col]
        curr_label_disp = f"[{curr_label}] {RUBRIC_CATEGORIES.get(curr_label, '')}" if curr_label else "(unlabeled)"

        # Formatted sidebar text
        lines = [
            f"=== BLIND AUDIT: ANNOTATOR {self.annotator_id} ===",
            f"Progress: labeled {n_labeled} / {self.total} ({n_labeled / self.total * 100:.1f}%)",
            f"Current Sample: #{self.idx + 1} (Blind ID: {blind_id})",
            f"Current Label : {curr_label_disp}",
            "-" * 44,
            "RUBRIC CATEGORIES (from docs/audit_rubric.md):",
            "",
            "[a] Confusable Pair / Fine-Grained",
            "    Near-indistinguishable visual concepts/synonyms.",
            "    e.g. Husky vs Malamute; near-synonyms.",
            "",
            "[b] Multi-Label / Prominent Co-occurrence",
            "    Multiple prominent, valid ImageNet objects.",
            "    e.g. Person wearing necktie; guitar & amp.",
            "",
            "[c] Mislabeled Ground Truth",
            "    Label is factually incorrect, inverted, or absent.",
            "    e.g. Aircraft carrier label for fighter jet.",
            "",
            "[d] Hard-but-Valid Error (Genuine)",
            "    True label unambiguous; not multi-label/synonym.",
            "    Failure from visual difficulty (occlusion/pose/lighting).",
            "-" * 44,
            "KEYBOARD CONTROLS:",
            "  a / b / c / d : Assign category & advance",
            "  ← / →       : Previous / Next sample",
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

    def advance_to_next_unlabeled(self) -> None:
        """Advance to the next unlabeled item, or next sequential if all subsequent are labeled."""
        subsequent_unlabeled = [
            i for i in range(self.idx + 1, self.total) if self.df.at[i, self.annot_col] == ""
        ]
        if subsequent_unlabeled:
            self.idx = subsequent_unlabeled[0]
        elif self.idx < self.total - 1:
            self.idx += 1
        else:
            # Check if any earlier items remain unlabeled
            earlier_unlabeled = [i for i in range(0, self.idx) if self.df.at[i, self.annot_col] == ""]
            if earlier_unlabeled:
                self.idx = earlier_unlabeled[0]

    def on_key(self, event) -> None:
        key = event.key.lower() if event.key else ""

        # Category labeling keys: a, b, c, d
        if key in ("a", "b", "c", "d"):
            old_val = self.df.at[self.idx, self.annot_col]
            self.undo_stack.append((self.idx, old_val))
            self.df.at[self.idx, self.annot_col] = key
            self.save()
            print(f"[Sample {self.idx + 1}/{self.total}] Blind ID {self.df.at[self.idx, 'blind_id']} -> [{key}] {RUBRIC_CATEGORIES[key]}")
            self.advance_to_next_unlabeled()
            self.render()

        # Undo key: u
        elif key == "u":
            if self.undo_stack:
                prev_idx, prev_val = self.undo_stack.pop()
                self.df.at[prev_idx, self.annot_col] = prev_val
                self.save()
                self.idx = prev_idx
                print(f"[UNDO] Reverted sample {self.idx + 1} to '{prev_val or '(unlabeled)'}'")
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
            print(f"\n[INFO] Progress saved ({self.count_labeled()}/{self.total} labeled). Exiting viewer.")
            plt.close(self.fig)


# ==============================================================================
# MOCK / SMOKE TESTING ROUTINES
# ==============================================================================

def run_mock_smoke_test() -> None:
    """Run an isolated smoke test in a temporary directory without touching real data."""
    print("=" * 70)
    print("SMOKE TEST: Blind Audit Annotation Viewer (--mock)")
    print("=" * 70)

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        img_dir = tmp_dir / "mock_images"
        img_dir.mkdir(parents=True, exist_ok=True)

        # 1. Create 6 synthetic JPEG images
        mock_data = [
            (1, "mock_001.jpg", "tench"),
            (2, "mock_002.jpg", "goldfish"),
            (3, "mock_003.jpg", "great_white_shark"),
            (4, "mock_004.jpg", "tiger_shark"),
            (5, "mock_005.jpg", "hammerhead"),
            (6, "mock_006.jpg", "electric_ray"),
        ]

        for _, fname, _ in mock_data:
            img = Image.new("RGB", (128, 128), color=(np.random.randint(50, 200), np.random.randint(50, 200), np.random.randint(50, 200)))
            img.save(img_dir / fname)

        # 2. Create mock blind sheet
        sheet_path = tmp_dir / "audit_blind_sheet.csv"
        df_blind = pd.DataFrame([
            {"blind_id": b_id, "filename": fname, "true_class_name": cname, "annot1": "", "annot2": "", "notes": ""}
            for b_id, fname, cname in mock_data
        ])
        df_blind.to_csv(sheet_path, index=False)

        out_annot1 = tmp_dir / "annot1_sheet.csv"

        # 3. Instantiate App non-interactively
        print("[TEST 1/5] Initializing app in isolated temporary environment...")
        app = BlindAnnotatorApp(
            sheet_path=sheet_path,
            img_dir=img_dir,
            output_path=out_annot1,
            annotator_id=1,
            interactive=False,
        )
        assert app.idx == 0, f"Expected start idx 0, got {app.idx}"
        assert app.count_labeled() == 0, "Expected 0 labeled initial"
        print("  -> App initialized successfully at index 0.")

        # 4. Simulate simulated keypress events
        class MockEvent:
            def __init__(self, key: str):
                self.key = key

        print("[TEST 2/5] Simulating labeling keypresses (a, b)...")
        app.on_key(MockEvent("a"))
        assert app.df.at[0, "annot1"] == "a", "Key 'a' did not assign annot1='a'"
        assert app.idx == 1, f"Expected auto-advance to index 1, got {app.idx}"
        assert out_annot1.exists(), "Output CSV was not autosaved"

        app.on_key(MockEvent("b"))
        assert app.df.at[1, "annot1"] == "b"
        assert app.idx == 2, f"Expected auto-advance to index 2, got {app.idx}"
        print("  -> Labeling and auto-advancing validated.")

        # 5. Simulate Undo (u)
        print("[TEST 3/5] Simulating undo (u)...")
        app.on_key(MockEvent("u"))
        assert app.df.at[1, "annot1"] == "", f"Undo did not clear sample 2 label, got '{app.df.at[1, 'annot1']}'"
        assert app.idx == 1, f"Undo did not restore index to 1, got {app.idx}"
        print("  -> Undo functionality and state restoration validated.")

        # Assign 'd' to sample 2
        app.on_key(MockEvent("d"))
        assert app.df.at[1, "annot1"] == "d"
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
        print("[TEST 5/5] Testing resumption at first unlabeled item...")
        # Save state and reload in a new app instance
        app2 = BlindAnnotatorApp(
            sheet_path=sheet_path,
            img_dir=img_dir,
            output_path=out_annot1,
            annotator_id=1,
            interactive=False,
        )
        assert app2.idx == 2, f"Expected resumption at first unlabeled index 2, got {app2.idx}"
        assert app2.count_labeled() == 2, f"Expected 2 labeled, got {app2.count_labeled()}"
        print("  -> Resumption verified: jumped directly to first unlabeled sample (index 2).")

        # Confirm zero real data files in repo were touched
        for f in REPO_ROOT.glob("data/annot*.csv"):
            raise AssertionError(f"Smoke test leaked file into repository data: {f}")

        print("=" * 70)
        print("[OK] ALL SMOKE TESTS PASSED CLEANLY (Zero real data touched).")
        print("=" * 70)


def main() -> None:
    args = parse_args()
    if args.mock:
        run_mock_smoke_test()
        return

    sheet_p = Path(args.sheet) if Path(args.sheet).is_absolute() else REPO_ROOT / args.sheet
    img_d = Path(args.img_dir) if Path(args.img_dir).is_absolute() else REPO_ROOT / args.img_dir
    out_p = (
        Path(args.output)
        if args.output
        else REPO_ROOT / "data" / f"annot{args.annotator}_sheet.csv"
    )

    print("=" * 70)
    print("Blind Audit Annotation Viewer")
    print(f"Annotator ID    : {args.annotator}")
    print(f"Input Sheet     : {sheet_p}")
    print(f"Images Directory: {img_d}")
    print(f"Output Sheet    : {out_p}")
    print("=" * 70)

    app = BlindAnnotatorApp(
        sheet_path=sheet_p,
        img_dir=img_d,
        output_path=out_p,
        annotator_id=args.annotator,
        interactive=True,
    )
    plt.show()


if __name__ == "__main__":
    main()
