#!/usr/bin/env python3
"""Rebuild clean ImageNet correctness matrix (v2) directly from clean model logits.

This script fixes the baseline class-index mapping bug affecting Classes 134, 264, and 639.
It derives the 12x50,000 correctness matrix directly as:
    correctness = (argmax(logits) == imagenet_val_labels)

Features:
- Reads clean logits from the baseline directory for all 12 models in model_order.npy order.
- Reports logit tie statistics and documents tie-breaking conventions.
- Formally asserts that the 3 corrupted classes (134, 264, 639) now have non-zero, realistic accuracies.
- Leaves the legacy data/correctness_matrix.npy unchanged.
- Saves the corrected matrix to data/correctness_matrix_v2.npy and logit universal failure indices
  to data/clean_universal_set_v2.npy.

Usage:
    # Full build:
    python analysis/rebuild_clean_matrix.py

    # Smoke test (e.g. first 2000 images):
    python analysis/rebuild_clean_matrix.py --limit 2000
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

def resolve_logits_path(baseline_root: Path, model_name: str) -> Path:
    """Resolve clean logits path handling model aliases and file conventions."""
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

    for d in search_dirs:
        for f in filename_candidates:
            p = d / f
            if p.exists():
                return p

    raise FileNotFoundError(
        f"Could not find logits for {model_name} in {search_dirs} with candidates {filename_candidates}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild Clean ImageNet Correctness Matrix V2")
    parser.add_argument(
        "--baseline-root",
        type=str,
        default="<LOGITS_ROOT>",
        help="Path to baseline logits root directory (default: <LOGITS_ROOT>)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Path to repository data directory",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/correctness_matrix_v2.npy",
        help="Path to save v2 correctness matrix",
    )
    parser.add_argument(
        "--universal-output",
        type=str,
        default="data/clean_universal_set_v2.npy",
        help="Path to save v2 universal failure indices",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of samples for fast smoke testing",
    )
    return parser.parse_args()


def compute_file_sha256(filepath: Path) -> str:
    """Compute sha256 checksum of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    args = parse_args()
    data_dir = REPO_ROOT / args.data_dir
    baseline_root = Path(args.baseline_root)
    if not baseline_root.exists() or args.baseline_root == "<LOGITS_ROOT>":
        sys.exit("Error: Pass --baseline-root pointing to the logits tree.")

    output_path = REPO_ROOT / args.output
    univ_output_path = REPO_ROOT / args.universal_output
    old_matrix_path = data_dir / "correctness_matrix.npy"

    print("=" * 80)
    print("Rebuilding Clean Correctness Matrix V2 from Raw Logits")
    print(f"Data directory       : {data_dir}")
    print(f"Baseline logits root : {baseline_root}")
    print(f"Output v2 matrix     : {output_path}")
    print(f"Output v2 univ set   : {univ_output_path}")
    print(f"Sample limit         : {args.limit or 'Full 50,000'}")
    print("=" * 80)

    # Optional legacy matrix comparison
    if old_matrix_path.exists():
        old_matrix_hash_before = compute_file_sha256(old_matrix_path)
        old_matrix = np.load(old_matrix_path)
        if args.limit is not None:
            old_matrix = old_matrix[:, : args.limit]
    else:
        print(f"[WARN] Legacy correctness matrix not found at {old_matrix_path}; skipping v1 comparison diffs.")
        old_matrix_hash_before = None
        old_matrix = None

    labels = np.load(data_dir / "imagenet_val_labels.npy")
    model_order = [str(m) for m in np.load(data_dir / "model_order.npy")]

    if args.limit is not None:
        labels = labels[: args.limit]

    M = len(model_order)
    N = len(labels)
    c_matrix_v2 = np.zeros((M, N), dtype=np.uint8)

    print(f"Loaded ground truth labels: {N:,d} samples")
    print(f"Models to evaluate ({M}): {model_order}")

    print("\n--- Evaluating Models from Logits ---")
    model_reports: List[Dict[str, Any]] = []

    for m_idx, m_name in enumerate(model_order):
        logits_path = resolve_logits_path(baseline_root, m_name)
        logits = torch.load(logits_path, map_location="cpu")
        if isinstance(logits, dict) and "logits" in logits:
            logits = logits["logits"]
        logits = logits.float()

        if args.limit is not None:
            logits = logits[: args.limit]

        # Top-2 margins to detect exact ties
        top2_vals, _ = torch.topk(logits, 2, dim=1)
        margins = (top2_vals[:, 0] - top2_vals[:, 1]).numpy()
        exact_ties = int(np.sum(margins == 0.0))
        near_ties = int(np.sum((margins > 0.0) & (margins < 1e-4)))

        # Predictions: torch.argmax breaks ties by returning the first (lowest) class index
        preds = torch.argmax(logits, dim=1).numpy().astype(np.int32)
        c_v2 = (preds == labels).astype(np.uint8)
        c_matrix_v2[m_idx] = c_v2

        acc_v2 = float(c_v2.mean() * 100)
        if old_matrix is not None:
            acc_old = float(old_matrix[m_idx].mean() * 100)
            mismatches = int(np.sum(c_v2 != old_matrix[m_idx]))
            print(
                f"[{m_idx + 1:2d}/{M}] {m_name:<18}: Acc {acc_v2:6.2f}% (v1: {acc_old:6.2f}%, delta: +{acc_v2 - acc_old:+.2f}%) "
                f"| Mismatches vs v1: {mismatches:4d} | Exact ties: {exact_ties:2d}"
            )
            model_reports.append({
                "model": m_name,
                "acc_v2": acc_v2,
                "acc_old": acc_old,
                "delta": acc_v2 - acc_old,
                "mismatches": mismatches,
                "exact_ties": exact_ties,
                "near_ties": near_ties,
            })
        else:
            print(
                f"[{m_idx + 1:2d}/{M}] {m_name:<18}: Acc {acc_v2:6.2f}% | Exact ties: {exact_ties:2d}"
            )
            model_reports.append({
                "model": m_name,
                "acc_v2": acc_v2,
                "exact_ties": exact_ties,
                "near_ties": near_ties,
            })

    # Summary of ties handling
    total_exact_ties = sum(r["exact_ties"] for r in model_reports)
    print("\n" + "=" * 80)
    print("TIES HANDLING REPORT")
    print("=" * 80)
    print(f"Total model-image exact ties detected across all 12 models: {total_exact_ties}")
    print("Tie-Breaking Specification:")
    print("  - When two or more logit activations are numerically identical (diff == 0.0),")
    print("    predictions are determined by torch.argmax / np.argmax, which selects the lowest class index.")
    print("  - Exact ties arise due to float16 quantization when saving baseline logits.")
    print("  - No random or non-deterministic tie-breaking is used.")

    # Assertions for corrupted classes (if evaluating full dataset)
    if args.limit is None:
        print("\n" + "=" * 80)
        print("VERIFYING RESOLUTION OF CORRUPTED CLASSES (134, 264, 639)")
        print("=" * 80)
        # Class 134: crane (bird)
        c134_mask = (labels == 134)
        c134_correct = c_matrix_v2[:, c134_mask].sum(axis=1)
        if old_matrix is not None:
            c134_old = old_matrix[:, c134_mask].sum(axis=1)
            print(f"Class 134 (crane): v2 correct counts per model = {c134_correct.tolist()} (old: {c134_old.tolist()})")
        else:
            print(f"Class 134 (crane): v2 correct counts per model = {c134_correct.tolist()}")
        assert np.all(c134_correct > 0), "Assertion failed: Class 134 still has 0 correct models!"
        assert np.all(c134_correct >= 30), f"Assertion failed: Class 134 accuracy unexpectedly low: {c134_correct}"

        # Class 264: Cardigan (corgi)
        c264_mask = (labels == 264)
        c264_correct = c_matrix_v2[:, c264_mask].sum(axis=1)
        if old_matrix is not None:
            c264_old = old_matrix[:, c264_mask].sum(axis=1)
            print(f"Class 264 (Cardigan): v2 correct counts per model = {c264_correct.tolist()} (old: {c264_old.tolist()})")
        else:
            print(f"Class 264 (Cardigan): v2 correct counts per model = {c264_correct.tolist()}")
        assert np.all(c264_correct > 0), "Assertion failed: Class 264 still has 0 correct models!"
        assert np.all(c264_correct >= 30), f"Assertion failed: Class 264 accuracy unexpectedly low: {c264_correct}"

        # Class 639: maillot (suit)
        c639_mask = (labels == 639)
        c639_correct = c_matrix_v2[:, c639_mask].sum(axis=1)
        if old_matrix is not None:
            c639_old = old_matrix[:, c639_mask].sum(axis=1)
            print(f"Class 639 (maillot): v2 correct counts per model = {c639_correct.tolist()} (old: {c639_old.tolist()})")
        else:
            print(f"Class 639 (maillot): v2 correct counts per model = {c639_correct.tolist()}")
        assert np.all(c639_correct > 0), "Assertion failed: Class 639 has 0 correct models!"

        print("[OK] Assertions passed: All 3 previously corrupted classes are now correctly evaluated!")

    # Universal failure set comparison
    wrongness_v2 = M - np.sum(c_matrix_v2, axis=0)
    u_v2_mask = (wrongness_v2 == M)
    u_v2_indices = np.where(u_v2_mask)[0]
    n_u_v2 = len(u_v2_indices)

    print("\n" + "=" * 80)
    print("UNIVERSAL FAILURE COMPARISON")
    print("=" * 80)
    if old_matrix is not None:
        wrongness_old = M - np.sum(old_matrix, axis=0)
        u_old_mask = (wrongness_old == M)
        u_old_indices = np.where(u_old_mask)[0]
        n_u_old = len(u_old_indices)
        print(f"V1 (stored matrix) universal failures: {n_u_old:,d} ({n_u_old / N * 100:.3f}%)")
        print(f"V2 (rebuilt matrix) universal failures: {n_u_v2:,d} ({n_u_v2 / N * 100:.3f}%)")
        print(f"Delta: {n_u_v2 - n_u_old:+d} images")
    else:
        print(f"V2 (rebuilt matrix) universal failures: {n_u_v2:,d} ({n_u_v2 / N * 100:.3f}%)")

    # Save output v2 matrix
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, c_matrix_v2)
    print(f"\n[OK] Saved V2 correctness matrix -> {output_path} (shape: {c_matrix_v2.shape}, dtype: {c_matrix_v2.dtype})")

    # Save v2 universal failure indices
    univ_output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(univ_output_path, u_v2_indices.astype(np.int32))
    print(f"[OK] Saved V2 universal failure indices -> {univ_output_path} (count: {len(u_v2_indices)})")

    # Verify that the old correctness matrix was untouched if present
    if old_matrix_hash_before is not None:
        old_matrix_hash_after = compute_file_sha256(old_matrix_path)
        assert old_matrix_hash_before == old_matrix_hash_after, (
            "CRITICAL ERROR: data/correctness_matrix.npy was modified! Hash mismatch."
        )
        print(f"[OK] Verified legacy {old_matrix_path.name} is completely unchanged (sha256: {old_matrix_hash_before[:12]}...)")


if __name__ == "__main__":
    main()
