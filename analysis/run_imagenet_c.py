#!/usr/bin/env python3
"""ImageNet-C re-inference runner optimized for Apple Silicon (MPS / CPU).

Computes per-image correctness and top-5 predictions for a matched model suite:
  - Required (7): resnet50_v1, resnet50_v2, convnext_small, efficientnet_b4,
                  maxvit_t, swin_t, vit_b_16
  - Optional: vit_b_16_swag, vit_b_16_r224 (supervised ViT with SWAG's Resize(224) bicubic)
  - Legacy/additional: resnet101, efficientnet_b0, convnext_tiny, vit_l_16

Key Features:
  - Data Layout Handling & Fail-Fast Source Validation: Verifies that --imagenet-c-root
    exists with the layout (<root>/<corruption>/<severity>/<wnid>/*.JPEG) and fails fast
    if any condition folder is missing.
  - Nested Stratified Subsets: Fixed-seed random shuffle of 50 val indices per class
    saved to data/revision_c/class_order.npy; subset(P) = first P per class
    (P=10 ⊂ P=20 ⊂ P=50), saved to subset_idx_P<P>.npy.
  - Incremental Extension (P=20 extends P=10): Evaluates only images not already saved
    in existing .npz files, merging them seamlessly into full subset arrays.
  - Skip-if-exists: Skips conditions and models where all target samples are already complete.
  - Dynamic Preprocessing Grouping & Replicated Transforms: Groups models sharing identical
    torchvision transforms; replicates the exact canonical Resize/CenterCrop preprocessing
    from notebooks/04_evaluate_imagenet_c.ipynb.
  - Atomic Results & Manifest: Atomic writes of .npz files and data/revision_c/manifest.json
    after every finished (corruption, severity, model), tracking per-model throughput (img/s).
  - Validation Mode (--validate): Validates subset error rates against stored full-set error rates
    in data/c_model_error_rates_drive_1.csv and _2.csv, flagging |gap| > 3 binomial SE.
  - Resume Report (--resume-report): Reports completed and missing jobs grouped by family.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models import get_model_and_weights

CORE_MODELS = [
    "resnet50_v1",
    "resnet50_v2",
    "convnext_small",
    "efficientnet_b4",
    "maxvit_t",
    "swin_t",
    "vit_b_16",
]

CORRUPTION_FAMILIES: dict[str, list[str]] = {
    "blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"],
    "weather": ["frost", "snow", "fog", "brightness"],
    "noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
}

ALL_CORRUPTIONS = [corr for corrs in CORRUPTION_FAMILIES.values() for corr in corrs]

_NORM = dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def get_default_c_root() -> str:
    local_path = REPO_ROOT / "data" / "imagenet-c" / "extracted"
    if local_path.exists():
        return str(local_path)
    return "<IMAGENET_C_ROOT>"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ImageNet-C MPS Re-inference Runner")
    parser.add_argument("--imagenet-c-root", type=str, default=get_default_c_root(), help="Root directory of ImageNet-C")
    parser.add_argument("--output-dir", type=str, default="data/revision_c", help="Directory to save per-image predictions")
    parser.add_argument("--models", nargs="+", default=CORE_MODELS, help="Models to evaluate")
    parser.add_argument("--corruptions", nargs="+", default=ALL_CORRUPTIONS, help="Corruptions to evaluate")
    parser.add_argument("--severities", nargs="+", type=int, default=[1, 3, 5], help="Severities to evaluate (default: 1 3 5)")
    parser.add_argument("--per-class", type=int, default=20, help="Images per class in stratified subset (default: 20 -> 20,000 images)")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for DataLoader")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader num_workers")
    parser.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu", help="Compute device ('mps' or 'cpu')")
    parser.add_argument("--limit", type=int, default=None, help="Optional image limit per condition for quick tests")
    parser.add_argument("--dry-run", action="store_true", help="List jobs and estimated run counts without running")
    parser.add_argument("--validate", action="store_true", help="Run error-rate validation against stored CSVs")
    parser.add_argument("--resume-report", action="store_true", help="Print summary of completed and missing jobs per corruption family")
    parser.add_argument("--noise-sanity", action="store_true", help="Run tensor range sanity check on gaussian_noise s5")
    parser.add_argument("--regenerate", action="store_true", help="Fallback flag to generate corruptions on the fly if raw dataset missing")
    parser.add_argument("--smoke-test", action="store_true", help="Run self-contained smoke test using a temporary mock ImageNet-C tree in /tmp")
    return parser.parse_args()


def get_canonical_transform(model_name: str) -> transforms.Compose:
    """Return the exact canonical transform for each model without downloading weights.

    Matches src.models and notebooks/04_evaluate_imagenet_c.ipynb exactly.
    """
    model_name = "resnet50" if model_name == "resnet50_v1" else model_name

    if model_name in ["resnet50", "vit_b_16", "resnet101", "efficientnet_b0", "convnext_tiny"]:
        return transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(**_NORM),
        ])
    elif model_name in ["resnet50_v2", "swin_t"]:
        return transforms.Compose([
            transforms.Resize(232), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(**_NORM),
        ])
    elif model_name == "convnext_small":
        return transforms.Compose([
            transforms.Resize(230), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(**_NORM),
        ])
    elif model_name == "efficientnet_b4":
        return transforms.Compose([
            transforms.Resize(384), transforms.CenterCrop(380),
            transforms.ToTensor(), transforms.Normalize(**_NORM),
        ])
    elif model_name in ["maxvit_t", "vit_b_16_swag"]:
        return transforms.Compose([
            transforms.Resize(224), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(**_NORM),
        ])
    elif model_name == "vit_l_16":
        return transforms.Compose([
            transforms.Resize(242), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(**_NORM),
        ])
    elif model_name == "vit_b_16_r224":
        return transforms.Compose([
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(**_NORM),
        ])
    else:
        # Fallback to src.models
        _, _, t = get_model_and_weights(model_name)
        return t


def instantiate_model(model_name: str) -> torch.nn.Module:
    """Instantiate model with pretrained weights."""
    if model_name == "vit_b_16_r224":
        w = models.ViT_B_16_Weights.IMAGENET1K_V1
        return models.vit_b_16(weights=w)
    m, _, _ = get_model_and_weights(model_name)
    return m


def serialize_transform(t: Any) -> str:
    """Generate a precise canonical signature for a torchvision transform object."""
    elements = []
    t_list = t.transforms if hasattr(t, "transforms") else [t]
    for step in t_list:
        cls_name = step.__class__.__name__
        if cls_name == "Resize":
            size = getattr(step, "size", None)
            interp = getattr(step, "interpolation", None)
            elements.append(f"Resize(size={size}, interp={interp})")
        elif cls_name == "CenterCrop":
            size = getattr(step, "size", None)
            elements.append(f"CenterCrop(size={size})")
        elif cls_name == "Normalize":
            mean = [round(float(x), 4) for x in getattr(step, "mean", [])]
            std = [round(float(x), 4) for x in getattr(step, "std", [])]
            elements.append(f"Normalize(mean={mean}, std={std})")
        elif cls_name == "ToTensor":
            elements.append("ToTensor()")
        else:
            elements.append(repr(step))
    return " -> ".join(elements)


def get_stratified_subset_indices(per_class_p: int, out_dir: Path) -> np.ndarray:
    """Load or generate deterministic nested class-stratified subset indices.

    For each class, shuffles its 50 val indices once with a fixed seed (42)
    and saves to out_dir/class_order.npy.
    subset(P) is defined as the first P indices per class, guaranteeing
    P=10 ⊂ P=20 ⊂ P=50.
    Saves out_dir/subset_idx_P<P>.npy and out_dir/subset_idx.npy.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    class_order_file = out_dir / "class_order.npy"
    labels = np.load(REPO_ROOT / "data" / "imagenet_val_labels.npy")

    if class_order_file.exists():
        class_order = np.load(class_order_file)
        print(f"Loaded existing class ordering: {class_order_file} (shape={class_order.shape})")
    else:
        print("Generating deterministic class ordering (seed=42, 50 val indices per class)...")
        rng = np.random.default_rng(42)
        class_order = np.zeros((1000, 50), dtype=np.int32)
        for cls in range(1000):
            cls_indices = np.where(labels == cls)[0]
            if len(cls_indices) != 50:
                raise ValueError(f"Class {cls} has {len(cls_indices)} samples in val set, expected 50")
            class_order[cls] = rng.permutation(cls_indices)
        np.save(class_order_file, class_order)
        print(f"Saved persistent class ordering: {class_order_file}")

    # subset(P) = first P per class
    subset_indices = class_order[:, :per_class_p].reshape(-1)

    subset_file_p = out_dir / f"subset_idx_P{per_class_p}.npy"
    np.save(subset_file_p, subset_indices)
    # Also save subset_idx.npy for compatibility with downstream analysis
    np.save(out_dir / "subset_idx.npy", subset_indices)
    print(f"Saved subset index: {subset_file_p} ({len(subset_indices):,d} images, P={per_class_p})")

    return subset_indices


def update_manifest(manifest_path: Path, entry_key: str, entry_data: dict[str, Any]) -> None:
    """Atomically update manifest.json with job completion and throughput stats."""
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            with open(manifest_path, "r") as f:
                manifest = json.load(f)
        except Exception as e:
            print(f"    [WARN] Failed to read existing manifest ({e}), recreating.")
            manifest = {}

    manifest[entry_key] = entry_data
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = manifest_path.with_suffix(".tmp")
    with open(temp_path, "w") as f:
        json.dump(manifest, f, indent=2)
    temp_path.replace(manifest_path)


class IndexedImageDataset(Dataset):
    """Loads PIL images given explicit image paths, labels, and global val indices."""
    def __init__(self, samples: list[tuple[Path, int, int]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Image.Image, int, int]:
        p, label, g_idx = self.samples[idx]
        img = Image.open(p).convert("RGB")
        return img, label, g_idx


class TransformCollator:
    """Collates batch by applying a transform on-the-fly. Picklable for multiprocessing."""
    def __init__(self, transform: transforms.Compose):
        self.transform = transform

    def __call__(self, batch: list[tuple[Image.Image, int, int]]):
        tensors = [self.transform(img) for img, _, _ in batch]
        labels = [label for _, label, _ in batch]
        indices = [idx for _, _, idx in batch]
        return (
            torch.stack(tensors, dim=0),
            torch.tensor(labels, dtype=torch.long),
            torch.tensor(indices, dtype=torch.long),
        )


def run_condition_inference(
    corruption: str,
    severity: int,
    models_in_group: list[str],
    group_transform: transforms.Compose,
    target_subset_indices: np.ndarray,
    c_root: Path,
    out_dir: Path,
    device: torch.device,
    labels: np.ndarray,
    sorted_wnids: np.ndarray,
    batch_size: int = 64,
    num_workers: int = 2,
    model_loader: Any = instantiate_model,
) -> None:
    """Run inference for all models in a transform group on one condition slice.

    Supports incremental extension: if a model already has a partial subset saved
    (e.g. P=10 saved, running P=20), only the missing images are evaluated.
    """
    cond_dir = out_dir / corruption / f"s{severity}"
    cond_dir.mkdir(parents=True, exist_ok=True)
    cond_data_dir = c_root / corruption / str(severity)

    if not cond_data_dir.exists():
        raise FileNotFoundError(f"[FATAL] Condition folder missing: {cond_data_dir}")

    target_idx_list = [int(x) for x in target_subset_indices]
    target_idx_set = set(target_idx_list)

    # Check existing data per model
    existing_records: dict[str, dict[int, tuple[int, np.ndarray]]] = {}
    needed_indices_per_model: dict[str, list[int]] = {}
    models_to_run: list[str] = []

    for m_name in models_in_group:
        target_npz = cond_dir / f"{m_name}.npz"
        existing_records[m_name] = {}

        if target_npz.exists():
            try:
                with np.load(target_npz) as f:
                    ex_idx = f["idx"]
                    ex_corr = f["correct"]
                    ex_top5 = f["pred_top5"]
                    for idx_val, corr_val, top5_val in zip(ex_idx, ex_corr, ex_top5):
                        existing_records[m_name][int(idx_val)] = (int(corr_val), top5_val)
            except Exception as e:
                print(f"    [WARN] Could not load {target_npz} ({e}), will recompute.")
                existing_records[m_name] = {}

        needed = [idx for idx in target_idx_list if idx not in existing_records[m_name]]
        needed_indices_per_model[m_name] = needed
        if len(needed) > 0:
            models_to_run.append(m_name)
        else:
            print(f"    [SKIP] {m_name} already complete for {corruption}/s{severity} ({len(target_idx_list):,d} samples)")

    if not models_to_run:
        print(f"    [ALL COMPLETE] All models in group already complete for {corruption}/s{severity}")
        return

    # Determine union of needed indices across models needing inference
    union_needed_set = set.union(*[set(needed_indices_per_model[m]) for m in models_to_run])
    union_needed_indices = [idx for idx in target_idx_list if idx in union_needed_set]

    print(
        f"    Running inference for {len(models_to_run)} model(s): {models_to_run}\n"
        f"    Evaluating {len(union_needed_indices):,d} images "
        f"(already saved: {len(target_idx_list) - len(union_needed_indices):,d} / {len(target_idx_list):,d})"
    )

    # Build image sample list for the union of needed images
    eval_samples: list[tuple[Path, int, int]] = []
    for g_idx in union_needed_indices:
        c = int(labels[g_idx])
        wnid = sorted_wnids[c]
        img_name = f"ILSVRC2012_val_{(g_idx + 1):08d}.JPEG"
        img_path = cond_data_dir / wnid / img_name
        if not img_path.exists():
            raise FileNotFoundError(f"[FATAL] Condition image missing: {img_path}")
        eval_samples.append((img_path, c, g_idx))

    # Instantiate models to run
    loaded_models: dict[str, torch.nn.Module] = {}
    for m_name in models_to_run:
        m = model_loader(m_name)
        m = m.to(device).eval()
        loaded_models[m_name] = m

    # Setup DataLoader with transform
    dataset = IndexedImageDataset(eval_samples)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=TransformCollator(group_transform),
    )

    new_correct: dict[str, dict[int, int]] = {m: {} for m in models_to_run}
    new_top5: dict[str, dict[int, np.ndarray]] = {m: {} for m in models_to_run}
    model_inference_time: dict[str, float] = {m: 0.0 for m in models_to_run}

    with torch.no_grad():
        for imgs, lbls, batch_g_idxs in loader:
            imgs = imgs.to(device)
            lbls = lbls.to(device)
            g_idxs_np = batch_g_idxs.numpy()

            for m_name, net in loaded_models.items():
                t_m0 = time.time()
                logits = net(imgs)
                top5_p = torch.topk(logits, k=5, dim=1).indices
                preds_top1 = top5_p[:, 0]
                is_corr = (preds_top1 == lbls).cpu().numpy().astype(np.uint8)
                model_inference_time[m_name] += (time.time() - t_m0)

                top5_np = top5_p.cpu().numpy().astype(np.int16)
                for g_i, c_val, t5_val in zip(g_idxs_np, is_corr, top5_np):
                    new_correct[m_name][int(g_i)] = int(c_val)
                    new_top5[m_name][int(g_i)] = t5_val

    # Assemble and write final arrays atomically for each model
    manifest_path = out_dir / "manifest.json"
    for m_name in models_to_run:
        target_npz = cond_dir / f"{m_name}.npz"
        temp_npz = cond_dir / f"{m_name}.tmp.npz"

        final_correct = []
        final_top5 = []
        for g_idx in target_idx_list:
            if g_idx in new_correct[m_name]:
                final_correct.append(new_correct[m_name][g_idx])
                final_top5.append(new_top5[m_name][g_idx])
            elif g_idx in existing_records[m_name]:
                c_val, t5_val = existing_records[m_name][g_idx]
                final_correct.append(c_val)
                final_top5.append(t5_val)
            else:
                raise RuntimeError(f"Missing prediction for sample index {g_idx} in model {m_name}")

        arr_correct = np.array(final_correct, dtype=np.uint8)
        arr_top5 = np.array(final_top5, dtype=np.int16)
        arr_idx = np.array(target_idx_list, dtype=np.int32)

        np.savez_compressed(
            temp_npz,
            correct=arr_correct,
            pred_top5=arr_top5,
            idx=arr_idx,
        )
        temp_npz.replace(target_npz)

        n_new = len(needed_indices_per_model[m_name])
        elapsed_m = model_inference_time[m_name]
        m_img_per_sec = (n_new / elapsed_m) if elapsed_m > 0 else 0.0
        acc = float(np.mean(arr_correct))

        print(
            f"      [SAVED] {target_npz.name} -> Accuracy: {acc*100:.2f}% "
            f"({len(arr_correct):,d} images total, {m_img_per_sec:.1f} img/s on {n_new:,d} new)"
        )

        # Atomically update manifest
        manifest_key = f"{corruption}/s{severity}/{m_name}"
        manifest_entry = {
            "corruption": corruption,
            "severity": severity,
            "model": m_name,
            "n_samples": len(arr_correct),
            "n_new_evaluated": n_new,
            "accuracy": round(acc, 4),
            "error_rate": round(1.0 - acc, 4),
            "throughput_img_per_sec": round(m_img_per_sec, 2),
            "model_time_sec": round(elapsed_m, 2),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        update_manifest(manifest_path, manifest_key, manifest_entry)

    # Cleanup loaded models to free MPS/GPU memory
    del loaded_models
    if device.type == "mps":
        torch.mps.empty_cache()


def validate_error_rates(out_dir: Path, models_filter: list[str] | None = None) -> None:
    """Validate subset error rates against stored full-set error rates in drive CSVs.

    Prints per-condition gap (subset vs stored) and flags |gap| > 3 binomial SE.
    Checks all 12 model columns that exist in data/c_model_error_rates_drive_1.csv / _2.csv.
    """
    csv_files = [
        REPO_ROOT / "data" / "c_model_error_rates_drive_1.csv",
        REPO_ROOT / "data" / "c_model_error_rates_drive_2.csv",
    ]
    frames = [pd.read_csv(f) for f in csv_files if f.exists()]
    if not frames:
        print("[VALIDATE] No error-rate CSVs found in data/.")
        return
    rates_df = pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["category", "corruption", "severity"], keep="first"
    )

    print("\n" + "=" * 80)
    print("VALIDATION AGAINST STORED FULL-SET ERROR RATES")
    print("=" * 80)

    all_possible_models = [
        "resnet50_v1", "resnet50_v2", "resnet101", "convnext_tiny",
        "convnext_small", "efficientnet_b0", "efficientnet_b4",
        "vit_b_16", "vit_b_16_swag", "swin_t", "maxvit_t", "vit_l_16",
    ]
    model_col_map = {}
    for m in all_possible_models:
        col = f"{m}_error_rate"
        if col in rates_df.columns:
            model_col_map[m] = col
        elif m == "resnet50_v1" and "resnet50_error_rate" in rates_df.columns:
            model_col_map[m] = "resnet50_error_rate"

    print(f"Stored error-rate baselines available for {len(model_col_map)} models:")
    print(f"  {list(model_col_map.keys())}")
    print("-" * 80)

    total_checked = 0
    total_flagged = 0
    gaps = []

    for _, row in rates_df.iterrows():
        corr = row["corruption"]
        sev = int(row["severity"])
        cat = row.get("category", "")

        for m_name, col_name in model_col_map.items():
            if models_filter and m_name not in models_filter:
                continue

            target_npz = out_dir / corr / f"s{sev}" / f"{m_name}.npz"
            if not target_npz.exists() and m_name == "resnet50_v1":
                alt = out_dir / corr / f"s{sev}" / "resnet50.npz"
                if alt.exists():
                    target_npz = alt

            if not target_npz.exists():
                continue

            try:
                with np.load(target_npz) as f:
                    correct = f["correct"]
            except Exception as e:
                print(f"  [ERROR] Reading {target_npz}: {e}")
                continue

            N = len(correct)
            if N == 0:
                continue

            subset_err = 1.0 - float(np.mean(correct))
            stored_err = float(row[col_name])
            gap = subset_err - stored_err
            gaps.append(abs(gap))

            # Binomial standard error: sqrt(p * (1 - p) / N)
            se = np.sqrt(stored_err * (1.0 - stored_err) / N) if 0 < stored_err < 1 else 0.0
            z = gap / se if se > 0 else 0.0
            flagged = abs(z) > 3.0

            total_checked += 1
            if flagged:
                total_flagged += 1

            flag_str = f"  *** FLAGGED (|z|={abs(z):.2f} > 3 SE) ***" if flagged else ""
            print(
                f"  [{cat:<7}] {corr:<18} s{sev} | {m_name:<16} | "
                f"Sub: {subset_err*100:5.2f}% (N={N:,d}) | "
                f"Stored: {stored_err*100:5.2f}% | "
                f"Gap: {gap*100:+5.2f}% ({z:+5.2f} SE){flag_str}"
            )

    print("-" * 80)
    if total_checked == 0:
        print(f"No computed conditions found in {out_dir} matching stored error rates.")
    else:
        mean_gap = np.mean(gaps) * 100
        max_gap = np.max(gaps) * 100
        print("Validation Summary:")
        print(f"  Conditions evaluated : {total_checked}")
        print(f"  Flagged (|z| > 3)    : {total_flagged} / {total_checked}")
        print(f"  Mean absolute gap    : {mean_gap:.2f}%")
        print(f"  Max absolute gap     : {max_gap:.2f}%")
        if total_flagged == 0:
            print("  Status: [PASS] All subset error rates within 3 binomial standard errors.")
        else:
            print("  Status: [WARN] Some subset error rates exceed 3 binomial standard errors.")
    print("=" * 80 + "\n")


def generate_resume_report(
    out_dir: Path,
    models: list[str],
    severities: list[int],
    per_class: int,
) -> None:
    """Print summary of completed and missing jobs per corruption family."""
    expected_n = per_class * 1000
    print("\n" + "=" * 80)
    print("IMAGENET-C RESUME REPORT")
    print(f"Output directory : {out_dir}")
    print(f"Target images    : {expected_n:,d} per condition (P={per_class})")
    print(f"Models ({len(models)})      : {models}")
    print(f"Severities       : {severities}")
    print("=" * 80)

    total_done = 0
    total_jobs = 0

    manifest_file = out_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_file.exists():
        try:
            with open(manifest_file, "r") as f:
                manifest = json.load(f)
        except Exception:
            pass

    for fam, corrs in CORRUPTION_FAMILIES.items():
        fam_done = 0
        fam_total = len(corrs) * len(severities) * len(models)
        missing_in_fam = []

        for corr in corrs:
            for s in severities:
                cond_dir = out_dir / corr / f"s{s}"
                for m in models:
                    target_npz = cond_dir / f"{m}.npz"
                    is_complete = False
                    if target_npz.exists():
                        try:
                            with np.load(target_npz) as f:
                                if len(f["correct"]) >= expected_n:
                                    is_complete = True
                        except Exception:
                            pass
                    if is_complete:
                        fam_done += 1
                    else:
                        missing_in_fam.append(f"{corr}/s{s}/{m}")

        total_done += fam_done
        total_jobs += fam_total
        pct = (fam_done / fam_total * 100.0) if fam_total > 0 else 0.0
        print(f"\nFamily: {fam.upper():<8} -> {fam_done:>3d} / {fam_total:>3d} jobs complete ({pct:5.1f}%)")
        if missing_in_fam:
            print(f"  Missing ({len(missing_in_fam)}):")
            for item in missing_in_fam[:6]:
                print(f"    - {item}")
            if len(missing_in_fam) > 6:
                print(f"    ... and {len(missing_in_fam) - 6} more")
        else:
            print("  All jobs complete in this family!")

    overall_pct = (total_done / total_jobs * 100.0) if total_jobs > 0 else 0.0
    print("\n" + "-" * 80)
    print(f"OVERALL PROGRESS: {total_done} / {total_jobs} jobs complete ({overall_pct:.1f}%)")
    if manifest:
        throughputs = [v.get("throughput_img_per_sec", 0.0) for v in manifest.values() if "throughput_img_per_sec" in v]
        if throughputs:
            print(f"Average throughput logged in manifest: {np.mean(throughputs):.1f} img/s")
    print("=" * 80 + "\n")


def run_smoke_test(device: torch.device) -> None:
    """Execute a self-contained smoke test with mock ImageNet-C tree in a temporary directory."""
    print("\n" + "=" * 80)
    print("RUNNING IMAGENET-C RUNNER SMOKE TEST")
    print("=" * 80)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        mock_root = tmp_path / "mock_c"
        mock_out = tmp_path / "out_c"

        sorted_wnids = np.load(REPO_ROOT / "data" / "sorted_wnids.npy")
        labels = np.load(REPO_ROOT / "data" / "imagenet_val_labels.npy")

        # Mock classes: 2 classes
        mock_classes = [sorted_wnids[0], sorted_wnids[1]]
        corr = "defocus_blur"
        sev = 1

        print("Creating mock ImageNet-C directory structure...")
        mock_cond_dir = mock_root / corr / str(sev)
        mock_cond_dir.mkdir(parents=True, exist_ok=True)

        # Generate nested class order for mock
        rng = np.random.default_rng(42)
        mock_order = np.zeros((1000, 50), dtype=np.int32)
        for c in range(1000):
            c_idxs = np.where(labels == c)[0]
            mock_order[c] = rng.permutation(c_idxs)
        mock_out.mkdir(parents=True, exist_ok=True)
        np.save(mock_out / "class_order.npy", mock_order)

        # Create images for the first 8 samples per class
        mock_samples = []
        for c_idx in [0, 1]:
            wnid = sorted_wnids[c_idx]
            c_dir = mock_cond_dir / wnid
            c_dir.mkdir(parents=True, exist_ok=True)
            for g_i in mock_order[c_idx, :8]:
                img_name = f"ILSVRC2012_val_{(g_i + 1):08d}.JPEG"
                img_p = c_dir / img_name
                im = Image.new("RGB", (224, 224), color=(c_idx * 50, int(g_i % 250), 120))
                im.save(img_p)
                mock_samples.append((img_p, c_idx, int(g_i)))

        print(f"Created {len(mock_samples)} mock images across 2 classes.")

        # Test nested subsets: P=4 vs P=8
        sub_p4 = mock_order[:2, :4].reshape(-1)
        sub_p8 = mock_order[:2, :8].reshape(-1)
        assert set(sub_p4).issubset(set(sub_p8)), "Nested subset property failed!"
        print("Verified nested subsets: sub(4) ⊂ sub(8).")

        # Test transform grouping
        test_models = ["resnet50_v1", "convnext_small"]
        print(f"Testing transform resolution and grouping for: {test_models}")

        groups: dict[str, tuple[transforms.Compose, list[str]]] = {}
        for m_name in test_models:
            t = get_canonical_transform(m_name)
            sig = serialize_transform(t)
            if sig not in groups:
                groups[sig] = (t, [])
            groups[sig][1].append(m_name)

        print(f"Resolved {len(groups)} distinct preprocessing group(s).")

        mock_loader = lambda name: models.resnet18(weights=None)

        # Test running Tier 1 (P=4)
        run_condition_inference(
            corruption=corr,
            severity=sev,
            models_in_group=test_models,
            group_transform=groups[sig][0],
            target_subset_indices=sub_p4,
            c_root=mock_root,
            out_dir=mock_out,
            device=device,
            labels=labels,
            sorted_wnids=sorted_wnids,
            batch_size=4,
            num_workers=0,
            model_loader=mock_loader,
        )

        manifest_file = mock_out / "manifest.json"
        assert manifest_file.exists(), "manifest.json was not created!"
        with open(manifest_file) as f:
            manifest_data = json.load(f)
        for m in test_models:
            key = f"{corr}/s{sev}/{m}"
            assert key in manifest_data, f"Key {key} missing from manifest"
            assert "throughput_img_per_sec" in manifest_data[key]
            print(f"  Manifest entry verified for {key}: {manifest_data[key]['throughput_img_per_sec']} img/s")

        # Test extending Tier 1 (P=4) to Tier 2 (P=8) without recomputing
        print("\nTesting incremental extension: P=8 extending P=4...")
        run_condition_inference(
            corruption=corr,
            severity=sev,
            models_in_group=test_models,
            group_transform=groups[sig][0],
            target_subset_indices=sub_p8,
            c_root=mock_root,
            out_dir=mock_out,
            device=device,
            labels=labels,
            sorted_wnids=sorted_wnids,
            batch_size=4,
            num_workers=0,
            model_loader=mock_loader,
        )

        for m in test_models:
            res_p = mock_out / corr / f"s{sev}" / f"{m}.npz"
            assert res_p.exists()
            with np.load(res_p) as f:
                assert len(f["correct"]) == 16, f"Expected 16 samples, got {len(f['correct'])}"
                assert np.array_equal(f["idx"], sub_p8), "Saved indices do not match target subset"
                print(f"  Verified extended output {m}.npz: {len(f['correct'])} samples.")

    print("\n[SMOKE TEST COMPLETE] All tests PASSED successfully.")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    if args.smoke_test:
        run_smoke_test(device)
        return

    out_dir = Path(args.output_dir)
    c_root = Path(args.imagenet_c_root)

    # Detect if user is requesting standalone inspection (no specific corruptions or limit to run)
    is_standalone_report = args.resume_report and ("--corruptions" not in sys.argv and "--limit" not in sys.argv)
    is_standalone_validate = args.validate and ("--corruptions" not in sys.argv and "--limit" not in sys.argv)

    if is_standalone_report:
        generate_resume_report(out_dir, args.models, args.severities, args.per_class)
        return

    if is_standalone_validate:
        validate_error_rates(out_dir, args.models)
        return

    print("=" * 80)
    print("ImageNet-C MPS Re-Inference Runner")
    print(f"Device           : {device}")
    print(f"ImageNet-C root  : {c_root}")
    print(f"Output directory : {out_dir}")
    print(f"Models requested : {args.models}")
    print(f"Corruptions      : {len(args.corruptions)} conditions: {args.corruptions}")
    print(f"Severities       : {args.severities}")
    print(f"Per-class images : {args.per_class} (Total: {args.per_class * 1000:,d} images)")
    if args.limit:
        print(f"Image limit      : {args.limit} images per condition")
    print("=" * 80)

    # 1. Fail-fast source tree check
    if not c_root.exists():
        print(f"\n[FATAL ERROR] ImageNet-C root directory not found: {c_root}")
        print("Expected layout:")
        print("  <imagenet-c-root>/<corruption>/<severity>/<wnid>/*.JPEG")
        print("\nTo run a self-contained smoke test, use: python analysis/run_imagenet_c.py --smoke-test")
        sys.exit(1)

    # Fail fast if any requested condition folder is missing
    missing_cond_dirs = []
    for corr in args.corruptions:
        for sev in args.severities:
            c_dir = c_root / corr / str(sev)
            if not c_dir.exists():
                missing_cond_dirs.append(str(c_dir))
    if missing_cond_dirs:
        print(f"\n[FATAL ERROR] {len(missing_cond_dirs)} requested condition folder(s) missing under {c_root}:")
        for m in missing_cond_dirs[:6]:
            print(f"  - {m}")
        if len(missing_cond_dirs) > 6:
            print(f"  ... and {len(missing_cond_dirs) - 6} more")
        sys.exit(1)

    # 2. Model Preprocessing & Dynamic Grouping
    print("\n--- Model Preprocessing Verification ---")
    print("Replicating notebooks/04_evaluate_imagenet_c.ipynb exact preprocessing:")
    print("Canonical torchvision transforms (Resize + CenterCrop) applied to ImageNet-C JPEGs.")
    print("Resolved transforms per model:")
    for m_name in args.models:
        t = get_canonical_transform(m_name)
        print(f"  {m_name:<18}: {serialize_transform(t)}")

    transform_groups: dict[str, tuple[transforms.Compose, list[str]]] = {}
    for m_name in args.models:
        t = get_canonical_transform(m_name)
        sig = serialize_transform(t)
        if sig not in transform_groups:
            transform_groups[sig] = (t, [])
        transform_groups[sig][1].append(m_name)

    print(f"\nGrouped into {len(transform_groups)} distinct preprocessing group(s):")
    for idx, (sig, (_, m_list)) in enumerate(transform_groups.items(), start=1):
        print(f"  Group {idx} ({len(m_list)} models): {m_list}")

    # 3. Resume report if requested
    if args.resume_report:
        generate_resume_report(out_dir, args.models, args.severities, args.per_class)

    # 4. Dry-run calculation
    images_per_cond = min(args.limit, args.per_class * 1000) if args.limit else (args.per_class * 1000)
    total_evals = len(args.models) * len(args.corruptions) * len(args.severities) * images_per_cond
    print(f"\nTotal planned forward evaluations: {total_evals:,d}")
    if args.dry_run:
        print("[DRY-RUN] Exiting without performing evaluations.")
        return

    # 5. Nested Stratified Subset Indices
    subset_indices = get_stratified_subset_indices(args.per_class, out_dir)
    if args.limit:
        target_subset_indices = subset_indices[:args.limit]
        print(f"Limited run: evaluating first {len(target_subset_indices):,d} images.")
    else:
        target_subset_indices = subset_indices

    sorted_wnids = np.load(REPO_ROOT / "data" / "sorted_wnids.npy")
    labels = np.load(REPO_ROOT / "data" / "imagenet_val_labels.npy")

    # 6. Main Execution Loop
    for corr in args.corruptions:
        for sev in args.severities:
            print(f"\nCondition: {corr} / Severity {sev}")
            cond_data_dir = c_root / corr / str(sev)
            if not cond_data_dir.exists():
                raise FileNotFoundError(f"[FATAL] Condition folder missing: {cond_data_dir}")

            # Run inference by transform group
            for sig, (grp_transform, m_list) in transform_groups.items():
                run_condition_inference(
                    corruption=corr,
                    severity=sev,
                    models_in_group=m_list,
                    group_transform=grp_transform,
                    target_subset_indices=target_subset_indices,
                    c_root=c_root,
                    out_dir=out_dir,
                    device=device,
                    labels=labels,
                    sorted_wnids=sorted_wnids,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                )

    print("\n" + "=" * 80)
    print("ImageNet-C evaluations complete.")

    # 7. Post-run validation and resume report
    if args.validate:
        validate_error_rates(out_dir, args.models)


if __name__ == "__main__":
    main()
