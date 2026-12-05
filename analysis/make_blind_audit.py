#!/usr/bin/env python3
"""Generate the randomized blind audit sheet and private adjudication key.

Creates:
  1. data/audit_blind_sheet.csv: Public sheet for two independent annotators.
     Columns: blind_id, filename, true_class_name, annot1, annot2, notes.
     (Completely blind: no indication of universal vs. control, no val indices).
  2. data/audit_blind_key.csv: Private key for scoring.
     Columns: blind_id, image_index, group, wrongness, true_class_idx, original_filename.
  3. Neutral images in data/audit_images_blind/:
     blind_001.jpg ... blind_300.jpg (EXIF/metadata stripped, re-saved as JPEG quality 95).

Run:
    python analysis/make_blind_audit.py
Smoke test:
    python analysis/make_blind_audit.py --limit 6
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Blind Audit Sheet and Key")
    parser.add_argument(
        "--matrix",
        type=str,
        default="data/correctness_matrix_v2.npy",
        help="Path to correctness matrix (default: data/correctness_matrix_v2.npy)",
    )
    parser.add_argument(
        "--universal-set",
        type=str,
        default="data/manual_audit_sample_idx_v2.npy",
        help="Path to manual audit sample indices (default: data/manual_audit_sample_idx_v2.npy)",
    )
    parser.add_argument(
        "--val-dir",
        type=str,
        default="data/imagenet_val/val",
        help="Path to clean ImageNet-1K validation images directory (default: data/imagenet_val/val)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data",
        help="Destination directory for CSV sheet and key (default: data)",
    )
    parser.add_argument(
        "--out-img-dir",
        type=str,
        default="data/audit_images_blind",
        help="Destination directory for blind images (default: data/audit_images_blind)",
    )
    parser.add_argument(
        "--control-seed",
        type=int,
        default=43,
        help="Random seed for sampling non-universal control errors (default: 43)",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=44,
        help="Random seed for shuffling combined audit images (default: 44)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Smoke mode: limit sample size (e.g. 6) and output strictly to a temp directory",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing sheet, key, and image folder if they exist",
    )
    return parser.parse_args()


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def find_image(val_dir: Path, filename: str, wnid: str | None = None) -> Path | None:
    """Find image in val_dir supporting flat or per-WNID hierarchy."""
    # 1. Flat lookup
    flat_path = val_dir / filename
    if flat_path.is_file():
        return flat_path

    # 2. Per-WNID subfolder lookup
    if wnid:
        wnid_path = val_dir / wnid / filename
        if wnid_path.is_file():
            return wnid_path

    # 3. Fallback: glob search in immediate subdirectories
    matches = list(val_dir.glob(f"*/{filename}"))
    if matches and matches[0].is_file():
        return matches[0]

    return None


def copy_and_strip_metadata(src_path: Path, dst_path: Path, quality: int = 95) -> None:
    """Open image, convert to RGB, and re-save as clean JPEG without EXIF/metadata."""
    with Image.open(src_path) as img:
        rgb_img = img.convert("RGB")
        # Saving without passing exif or icc_profile strips metadata
        rgb_img.save(dst_path, "JPEG", quality=quality)


def main() -> None:
    args = parse_args()

    # Determine execution mode (Smoke vs Real)
    is_smoke = args.limit is not None
    if is_smoke:
        temp_dir_obj = tempfile.TemporaryDirectory()
        base_out_dir = Path(temp_dir_obj.name)
        out_sheet_path = base_out_dir / "audit_blind_sheet.csv"
        out_key_path = base_out_dir / "audit_blind_key.csv"
        out_img_dir = base_out_dir / "audit_images_blind"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        print("=" * 80)
        print(f"[SMOKE MODE] Generating blind audit with limit={args.limit} in temporary dir:")
        print(f"  {base_out_dir}")
        print("  Repo data files will NOT be touched.")
        print("=" * 80)
    else:
        temp_dir_obj = None
        base_out_dir = REPO_ROOT / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
        out_sheet_path = base_out_dir / "audit_blind_sheet.csv"
        out_key_path = base_out_dir / "audit_blind_key.csv"
        out_img_dir = REPO_ROOT / args.out_img_dir if not Path(args.out_img_dir).is_absolute() else Path(args.out_img_dir)
        print("=" * 80)
        print("Generating Full Blind Audit Annotation Sheet, Key, and Neutral Images")
        print(f"Control sample seed : {args.control_seed}")
        print(f"Shuffle seed        : {args.shuffle_seed}")
        print(f"Output Sheet        : {out_sheet_path}")
        print(f"Output Key          : {out_key_path}")
        print(f"Output Image Dir    : {out_img_dir}")
        print("=" * 80)

        # Overwrite protection
        if not args.force:
            existing = []
            if out_sheet_path.exists():
                existing.append(str(out_sheet_path))
            if out_key_path.exists():
                existing.append(str(out_key_path))
            if existing:
                print(f"[ERROR] Output files already exist:\n  " + "\n  ".join(existing))
                print("Use --force to overwrite existing files.")
                sys.exit(1)

    # 1. Load correctness matrix, labels, and class names
    matrix_path = REPO_ROOT / args.matrix if not Path(args.matrix).is_absolute() else Path(args.matrix)
    if not matrix_path.exists():
        print(f"[ERROR] Matrix file not found: {matrix_path}")
        sys.exit(1)

    c_matrix = np.load(matrix_path)
    M, N = c_matrix.shape
    wrongness = M - np.sum(c_matrix, axis=0)
    print(f"Loaded correctness matrix: {matrix_path.name} (shape: {c_matrix.shape}, M={M}, N={N})")

    labels_path = REPO_ROOT / "data" / "imagenet_val_labels.npy"
    if not labels_path.exists():
        print(f"[ERROR] Val labels file not found: {labels_path}")
        sys.exit(1)
    labels = np.load(labels_path)

    class_index_path = REPO_ROOT / "imagenet_class_index.json"
    if not class_index_path.exists():
        print(f"[ERROR] Class index file not found: {class_index_path}")
        sys.exit(1)
    with open(class_index_path, "r") as f:
        class_index_json = json.load(f)

    # 2. Universal failure samples (target 150)
    univ_idx_path = REPO_ROOT / args.universal_set if not Path(args.universal_set).is_absolute() else Path(args.universal_set)
    if not univ_idx_path.exists():
        print(f"[ERROR] Universal sample index not found: {univ_idx_path}")
        sys.exit(1)

    universal_indices = np.load(univ_idx_path).astype(int)
    print(f"Loaded {len(universal_indices)} universal failure indices from {univ_idx_path.name}")

    # 3. Control sample: target 150 non-universal errors (1 <= wrongness <= M - 1)
    control_candidates = np.where((wrongness >= 1) & (wrongness <= M - 1))[0]
    rng_c = np.random.default_rng(args.control_seed)
    control_indices = rng_c.choice(control_candidates, size=150, replace=False).astype(int)
    print(f"Sampled {len(control_indices)} non-universal control errors (seed {args.control_seed})")

    # If smoke mode, limit the sample sizes
    if is_smoke:
        half_limit = max(1, args.limit // 2)
        universal_indices = universal_indices[:half_limit]
        control_indices = control_indices[:half_limit]
        print(f"[SMOKE] Subsampled to {len(universal_indices)} universal and {len(control_indices)} control items.")

    # 4. Runtime assertions
    print("\nVerifying runtime assertions...")
    assert len(universal_indices) > 0, "Universal indices list is empty"
    assert len(control_indices) > 0, "Control indices list is empty"

    # Universals must have w == M (12)
    univ_w = wrongness[universal_indices]
    assert np.all(univ_w == M), f"Not all universal samples have w == {M}: found {np.unique(univ_w)}"

    # Controls must have 1 <= w <= M - 1 (1 <= w <= 11)
    ctrl_w = wrongness[control_indices]
    assert np.all((ctrl_w >= 1) & (ctrl_w <= M - 1)), (
        f"Control samples outside range [1, {M-1}]: min={np.min(ctrl_w)}, max={np.max(ctrl_w)}"
    )

    # Zero overlap
    overlap = set(universal_indices).intersection(set(control_indices))
    assert len(overlap) == 0, f"Found {len(overlap)} overlapping indices between universal and control sets!"

    # Unique indices
    all_selected = list(universal_indices) + list(control_indices)
    assert len(all_selected) == len(set(all_selected)), "Duplicate indices detected in sample selection!"

    total_expected = len(all_selected)
    print(f"Assertions passed: {len(universal_indices)} universal (w={M}), {len(control_indices)} control (1<=w<={M-1}), zero overlap, {total_expected} unique indices.")

    # 5. Build raw sample records
    records = []
    for idx in universal_indices:
        idx = int(idx)
        cls_id = int(labels[idx])
        wnid, cls_name = class_index_json[str(cls_id)]
        orig_fname = f"ILSVRC2012_val_{idx + 1:08d}.JPEG"
        records.append({
            "image_index": idx,
            "group": "universal",
            "wrongness": int(wrongness[idx]),
            "true_class_idx": cls_id,
            "true_class_name": cls_name,
            "wnid": wnid,
            "original_filename": orig_fname,
        })

    for idx in control_indices:
        idx = int(idx)
        cls_id = int(labels[idx])
        wnid, cls_name = class_index_json[str(cls_id)]
        orig_fname = f"ILSVRC2012_val_{idx + 1:08d}.JPEG"
        records.append({
            "image_index": idx,
            "group": "control",
            "wrongness": int(wrongness[idx]),
            "true_class_idx": cls_id,
            "true_class_name": cls_name,
            "wnid": wnid,
            "original_filename": orig_fname,
        })

    # 6. Shuffle combined samples with shuffle_seed
    rng_s = np.random.default_rng(args.shuffle_seed)
    perm_order = rng_s.permutation(len(records))
    shuffled_records = [records[i] for i in perm_order]

    # Assign 1-indexed blind_id and neutral filename
    for blind_id, r in enumerate(shuffled_records, start=1):
        r["blind_id"] = blind_id
        r["neutral_filename"] = f"blind_{blind_id:03d}.jpg"

    # 7. Check val images and copy with EXIF stripping
    val_dir = REPO_ROOT / args.val_dir if not Path(args.val_dir).is_absolute() else Path(args.val_dir)
    if not val_dir.exists():
        print(f"[ERROR] Validation directory not found: {val_dir}")
        sys.exit(1)

    print(f"\nLocating and copying {len(shuffled_records)} images from {val_dir} to {out_img_dir}...")
    out_img_dir.mkdir(parents=True, exist_ok=True)

    # First, verify all images exist before copying
    missing = []
    resolved_sources = []
    for r in shuffled_records:
        src = find_image(val_dir, r["original_filename"], r["wnid"])
        if src is None or not src.is_file():
            missing.append(r["original_filename"])
        else:
            resolved_sources.append((src, out_img_dir / r["neutral_filename"]))

    if missing:
        print(f"[ERROR] {len(missing)} images missing from {val_dir}! First 5:")
        for m in missing[:5]:
            print(f"  - {m}")
        print("Aborting copy. No partial output generated.")
        sys.exit(1)

    # Copy and strip EXIF
    for src, dst in resolved_sources:
        copy_and_strip_metadata(src, dst, quality=95)

    copied_count = len(list(out_img_dir.glob("blind_*.jpg")))
    if copied_count != len(shuffled_records):
        print(f"[ERROR] Expected {len(shuffled_records)} images in {out_img_dir}, found {copied_count}!")
        sys.exit(1)
    print(f"Successfully copied and stripped EXIF for {copied_count}/{len(shuffled_records)} images.")

    # 8. Create and export public blind sheet
    # Strictly neutral: blind_id, filename, true_class_name, annot1, annot2, notes
    blind_sheet_df = pd.DataFrame([{
        "blind_id": r["blind_id"],
        "filename": r["neutral_filename"],
        "true_class_name": r["true_class_name"],
        "annot1": "",
        "annot2": "",
        "notes": "",
    } for r in shuffled_records])

    out_sheet_path.parent.mkdir(parents=True, exist_ok=True)
    blind_sheet_df.to_csv(out_sheet_path, index=False)
    sheet_sha = compute_sha256(out_sheet_path)
    print(f"\nSaved public blind sheet -> {out_sheet_path} ({len(blind_sheet_df)} rows)")
    print(f"  SHA-256: {sheet_sha}")

    # 9. Create and export private key
    # Columns: blind_id, image_index, group, wrongness, true_class_idx, original_filename
    key_df = pd.DataFrame([{
        "blind_id": r["blind_id"],
        "image_index": r["image_index"],
        "group": r["group"],
        "wrongness": r["wrongness"],
        "true_class_idx": r["true_class_idx"],
        "original_filename": r["original_filename"],
    } for r in shuffled_records])

    out_key_path.parent.mkdir(parents=True, exist_ok=True)
    key_df.to_csv(out_key_path, index=False)
    key_sha = compute_sha256(out_key_path)
    print(f"Saved private key        -> {out_key_path} ({len(key_df)} rows)")
    print(f"  SHA-256: {key_sha}")

    # If smoke mode, print heads of both CSVs
    if is_smoke:
        print("\n" + "=" * 80)
        print("[SMOKE TEST OUTPUT] Public Sheet Head (First 5 rows):")
        print("=" * 80)
        print(blind_sheet_df.head(5).to_string(index=False))

        print("\n" + "=" * 80)
        print("[SMOKE TEST OUTPUT] Private Key Head (First 5 rows):")
        print("=" * 80)
        print(key_df.head(5).to_string(index=False))
        print("=" * 80)
        print("[SMOKE TEST COMPLETE] All checks passed successfully.")
        temp_dir_obj.cleanup()
    else:
        print("\n" + "=" * 80)
        print("Blind audit generation complete.")
        print("=" * 80)


if __name__ == "__main__":
    main()
