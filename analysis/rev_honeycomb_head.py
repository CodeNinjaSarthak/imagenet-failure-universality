#!/usr/bin/env python3
"""Extended Robustness Analysis F: Honeycomb Class (599) Linear Head & Representation Analysis.

Addresses Methodological Question F:
1. Linear Head Statistics:
   Linear head bias and weight L2 norm of the honeycomb class (index 599) versus
   the empirical distribution over all 1,000 classes (rank and z-score) for:
   - Weakly-supervised ViT-B/16 (vit_b_16_swag: ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1)
   - Supervised ViT-B/16 (vit_b_16: ViT_B_16_Weights.IMAGENET1K_V1)
   Tests whether honeycomb collapse at severity 5 is caused by an anomalous outlier head bias/weight.

2. Class 599 Logit and Rank Dynamics across Input Regimes:
   Evaluates mean logit, logit range, and rank of class 599 on:
   - Constant gray image (RGB = (128, 128, 128))
   - 500 clean ImageNet validation images
   - 500 severity-5 Gaussian noise images from ImageNet-C
   Preprocessing Protocol:
     All inputs (gray, clean, noisy) are preprocessed using the canonical SWAG evaluation
     pipeline: Resize(224, interpolation=InterpolationMode.BICUBIC) -> CenterCrop(224) ->
     ToTensor() -> Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).
   Noise Image Sourcing:
     The 500 noise images are sourced from ImageNet-C Gaussian noise severity 5
     (data/imagenet-c/extracted/gaussian_noise/5/<wnid>/ILSVRC2012_val_*.JPEG), matching the
     first 500 image IDs of the 10,000 class-stratified evaluation subset (data/revision_c/subset_idx_P10.npy).

3. Penultimate Representation Similarity:
   Cosine similarity between mean penultimate representation vectors (class token before head projection):
   - Noisy vs. Constant Gray
   - Clean vs. Constant Gray
   - Noisy vs. Clean
   Evaluated for both SWAG and Supervised models on Apple Silicon MPS / CPU.

Outputs:
  - analysis/revision_out/rev_honeycomb_head_stats.csv
  - analysis/revision_out/rev_honeycomb_condition_eval.csv
  - analysis/revision_out/rev_honeycomb_feature_similarity.csv
"""

from __future__ import annotations

import argparse
import datetime
from pathlib import Path
import sys
import tempfile
from typing import Sequence

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import models, transforms

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "analysis" / "revision_out"

# Freshness reference threshold: data/correctness_matrix_v2.npy creation time
V2_TIMESTAMP_THRESHOLD = datetime.datetime(2026, 10, 22, 20, 23, 13).timestamp()
HONEYCOMB_CLASS_IDX = 599


def check_inputs_table(required_inputs: Sequence[tuple[Path, bool, str]]) -> None:
    """Check required input files, enforce freshness ONLY on derived inputs, and print a clear table."""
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


def get_swag_canonical_transform() -> transforms.Compose:
    """Return canonical SWAG preprocessing transform: Resize(224 bicubic) -> CenterCrop(224)."""
    return transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def analyze_linear_head(model_name: str, head_module: torch.nn.Linear) -> dict[str, float | int]:
    """Compute bias and weight L2 norm statistics for class 599 vs all 1,000 classes."""
    W = head_module.weight.detach().cpu().float()  # (1000, 768)
    b = head_module.bias.detach().cpu().float()    # (1000,)

    w_norms = torch.norm(W, p=2, dim=1).numpy()
    b_vals = b.numpy()

    # Weight norm stats
    w_599 = float(w_norms[HONEYCOMB_CLASS_IDX])
    w_mean = float(np.mean(w_norms))
    w_std = float(np.std(w_norms))
    w_z = (w_599 - w_mean) / w_std if w_std > 0 else 0.0
    w_rank = int(np.sum(w_norms > w_599)) + 1  # 1-indexed (1 = largest)

    # Bias stats
    b_599 = float(b_vals[HONEYCOMB_CLASS_IDX])
    b_mean = float(np.mean(b_vals))
    b_std = float(np.std(b_vals))
    b_z = (b_599 - b_mean) / b_std if b_std > 0 else 0.0
    b_rank = int(np.sum(b_vals > b_599)) + 1  # 1-indexed (1 = largest)

    return {
        "model": model_name,
        "class_idx": HONEYCOMB_CLASS_IDX,
        "class_name": "honeycomb",
        # Weight norm
        "w_norm_599": w_599,
        "w_norm_mean": w_mean,
        "w_norm_std": w_std,
        "w_norm_zscore": w_z,
        "w_norm_rank": w_rank,
        # Bias
        "b_599": b_599,
        "b_mean": b_mean,
        "b_std": b_std,
        "b_zscore": b_z,
        "b_rank": b_rank,
    }


def extract_features_and_logits(
    model: torch.nn.Module,
    tensors: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract penultimate features (before head) and logits for a batch of images."""
    model.eval()
    all_feats: list[np.ndarray] = []
    all_logits: list[np.ndarray] = []

    # Register forward hook on head module to capture penultimate features
    hook_features: list[torch.Tensor] = []

    def hook_fn(module, input, output):
        # input[0] is the penultimate representation tensor (batch_size, 768)
        hook_features.append(input[0].detach().cpu())

    handle = model.heads.register_forward_hook(hook_fn)

    try:
        with torch.no_grad():
            n = len(tensors)
            for start in range(0, n, batch_size):
                batch = tensors[start : start + batch_size].to(device)
                hook_features.clear()
                out_logits = model(batch)
                all_logits.append(out_logits.detach().cpu().numpy())
                all_feats.append(hook_features[0].numpy())
    finally:
        handle.remove()

    return np.concatenate(all_feats, axis=0), np.concatenate(all_logits, axis=0)


def compute_condition_metrics(
    logits: np.ndarray,
    features: np.ndarray,
    condition_name: str,
    model_name: str,
) -> tuple[dict[str, float | int | str], np.ndarray]:
    """Compute honeycomb logit/rank metrics and return mean penultimate feature vector."""
    n_samples = len(logits)
    honeycomb_logits = logits[:, HONEYCOMB_CLASS_IDX]

    # Compute ranks for class 599 (1-indexed descending: 1 is top prediction)
    ranks = np.zeros(n_samples, dtype=int)
    for i in range(n_samples):
        ranks[i] = int(np.sum(logits[i] > honeycomb_logits[i])) + 1

    top1_count = int(np.sum(ranks == 1))
    top1_share = float(top1_count / n_samples * 100.0)

    mean_feature = np.mean(features, axis=0)  # shape (768,)

    metrics = {
        "model": model_name,
        "condition": condition_name,
        "n_samples": n_samples,
        "mean_logit_599": float(np.mean(honeycomb_logits)),
        "std_logit_599": float(np.std(honeycomb_logits)),
        "min_logit_599": float(np.min(honeycomb_logits)),
        "max_logit_599": float(np.max(honeycomb_logits)),
        "mean_rank_599": float(np.mean(ranks)),
        "median_rank_599": float(np.median(ranks)),
        "min_rank_599": int(np.min(ranks)),
        "max_rank_599": int(np.max(ranks)),
        "top1_count_599": top1_count,
        "top1_share_pct": top1_share,
    }
    return metrics, mean_feature


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extended Robustness Analysis F: Honeycomb Class (599) Linear Head & Representation Dynamics"
    )
    parser.add_argument("--smoke", action="store_true", help="Run in self-contained smoke test mode")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Run input checks, print data shapes, 1-condition/100-sample dry computation, and exit without writing outputs",
    )
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR), help="Output directory")
    parser.add_argument("--n-images", type=int, default=500, help="Number of images to evaluate (default: 500)")
    parser.add_argument("--batch-size", type=int, default=32, help="Inference batch size")
    args = parser.parse_args()

    print("=" * 80)
    print("EXTENDED ROBUSTNESS ANALYSIS F: HONEYCOMB LINEAR HEAD & REPRESENTATIONS")
    print(f"Timestamp: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Preflight Mode: {args.preflight} | Smoke Mode: {args.smoke}")
    print("=" * 80)

    # Required inputs specification: (Path, is_derived, description)
    required_inputs = [
        (REPO_ROOT / "data" / "correctness_matrix_v2.npy", False, "Raw clean 12-model correctness matrix v2"),
        (REPO_ROOT / "data" / "sorted_wnids.npy", False, "Raw ImageNet sorted class wnids"),
        (REPO_ROOT / "data" / "imagenet_val_labels.npy", False, "Raw validation ground truth labels"),
        (REPO_ROOT / "data" / "revision_c" / "subset_idx_P10.npy", False, "Raw 10k matched subset index"),
        (REPO_ROOT / "data" / "imagenet-c" / "extracted" / "gaussian_noise" / "5", False, "Raw ImageNet-C Gaussian noise s5 images"),
        (REPO_ROOT / "data" / "imagenet_val" / "val", False, "Raw ImageNet validation images"),
        (Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "vit_b_16_lc_swag-4e70ced5.pth", False, "Raw cached SWAG model weights"),
        (Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "vit_b_16-c867db91.pth", False, "Raw cached Supervised ViT weights"),
    ]

    if not args.smoke:
        check_inputs_table(required_inputs)

    # Device selection (Apple Silicon MPS prioritized)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Inference Device: {device}")

    if args.preflight:
        print("\n--- Running Preflight Inspection & Dry Computation ---")
        c_matrix = np.load(REPO_ROOT / "data" / "correctness_matrix_v2.npy")
        labels = np.load(REPO_ROOT / "data" / "imagenet_val_labels.npy")
        wnids = np.load(REPO_ROOT / "data" / "sorted_wnids.npy")
        sub_idx = np.load(REPO_ROOT / "data" / "revision_c" / "subset_idx_P10.npy")

        # Load models
        w_swag = models.ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1
        model_swag = models.vit_b_16(weights=w_swag).to(device).eval()
        w_sup = models.ViT_B_16_Weights.IMAGENET1K_V1
        model_sup = models.vit_b_16(weights=w_sup).to(device).eval()

        print("[PREFLIGHT] Data & model shapes successfully verified:")
        print(f"  - correctness_matrix_v2 : shape = {c_matrix.shape}, dtype = {c_matrix.dtype}")
        print(f"  - imagenet_val_labels   : shape = {labels.shape}, dtype = {labels.dtype}")
        print(f"  - sorted_wnids          : shape = {wnids.shape}, dtype = {wnids.dtype}")
        print(f"  - subset_idx_P10        : shape = {sub_idx.shape}, dtype = {sub_idx.dtype}")
        print(f"  - SWAG head weight      : shape = {model_swag.heads.head.weight.shape}")
        print(f"  - Supervised head weight: shape = {model_sup.heads.head.weight.shape}")

        # Assert reference values reproduce: clean U=0.06912 (3456)
        n_univ = int(np.sum(np.all(c_matrix == 0, axis=0)))
        u_clean = float(n_univ / c_matrix.shape[1])
        assert n_univ == 3456, f"[PREFLIGHT ASSERTION FAILED] Expected 3456 universal failures, got {n_univ}"
        assert abs(u_clean - 0.06912) < 1e-5, f"[PREFLIGHT ASSERTION FAILED] Expected clean U=0.06912, got {u_clean}"
        print(f"[PREFLIGHT ASSERTION PASS] Clean U reproduces: {u_clean:.5f} ({n_univ} / {c_matrix.shape[1]})")

        # 1-condition / dry computation: head statistics and single image forward pass
        print("\n[PREFLIGHT] Running 1-condition dry computation...")
        h_swag = analyze_linear_head("vit_b_16_swag", model_swag.heads.head)
        h_sup = analyze_linear_head("vit_b_16_supervised", model_sup.heads.head)
        print(f"[PREFLIGHT] SWAG Class 599 Head: bias={h_swag['b_599']:+.4f} (z={h_swag['b_zscore']:+.2f}, rank {h_swag['b_rank']}/1000) | norm={h_swag['w_norm_599']:.4f}")
        print(f"[PREFLIGHT] Supervised Class 599 Head: bias={h_sup['b_599']:+.4f} (z={h_sup['b_zscore']:+.2f}, rank {h_sup['b_rank']}/1000) | norm={h_sup['w_norm_599']:.4f}")

        # Dry forward pass on 1 gray image
        t = get_swag_canonical_transform()
        g_img = Image.new("RGB", (224, 224), (128, 128, 128))
        g_tensor = t(g_img).unsqueeze(0)
        f_g, l_g = extract_features_and_logits(model_swag, g_tensor, device, batch_size=1)
        sim_dry = cosine_sim(f_g[0], f_g[0])
        print(f"[PREFLIGHT] Dry representation extraction: features shape = {f_g.shape}, self-similarity = {sim_dry:.4f}")

        print("\n[PREFLIGHT PASS] All input checks, data shapes, reference values, and dry computation verified successfully.")
        print("Exiting without writing any outputs to analysis/revision_out/.")
        sys.exit(0)

    out_dir = Path(args.out_dir)
    temp_dir_obj = None

    if args.smoke:
        temp_dir_obj = tempfile.TemporaryDirectory()
        out_dir = Path(temp_dir_obj.name)
        print(f"[SMOKE] Redirecting outputs to temporary directory: {out_dir}")
        eval_n = 10
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        eval_n = args.n_images

        # Check clean U assertion in full run
        c_matrix = np.load(REPO_ROOT / "data" / "correctness_matrix_v2.npy")
        n_univ = int(np.sum(np.all(c_matrix == 0, axis=0)))
        u_clean = float(n_univ / c_matrix.shape[1])
        assert n_univ == 3456, f"[ASSERTION FAILED] Expected 3456 universal failures, got {n_univ}"
        assert abs(u_clean - 0.06912) < 1e-5, f"[ASSERTION FAILED] Expected clean U=0.06912, got {u_clean}"
        print(f"[ASSERTION PASS] Clean U reproduces: {u_clean:.5f} ({n_univ} / {c_matrix.shape[1]})")

    # =========================================================================
    # Step 1: Linear Head Bias and Weight L2 Norm Analysis
    # =========================================================================
    print("\n--- 1. Linear Head Analysis for Class 599 ('honeycomb') ---")

    # Load SWAG ViT-B/16 and Supervised ViT-B/16
    print("Loading ViT-B/16 models...")
    w_swag = models.ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1
    model_swag = models.vit_b_16(weights=w_swag).to(device).eval()

    w_sup = models.ViT_B_16_Weights.IMAGENET1K_V1
    model_sup = models.vit_b_16(weights=w_sup).to(device).eval()

    head_stats_swag = analyze_linear_head("vit_b_16_swag", model_swag.heads.head)
    head_stats_sup = analyze_linear_head("vit_b_16_supervised", model_sup.heads.head)

    df_head = pd.DataFrame([head_stats_swag, head_stats_sup])
    head_csv_path = out_dir / "rev_honeycomb_head_stats.csv"
    df_head.to_csv(head_csv_path, index=False)
    print(f"[OK] Linear head statistics saved -> {head_csv_path}")

    print("\nLinear Head Distribution Summary (Class 599 vs 1,000 classes):")
    for _, row in df_head.iterrows():
        print(f"  Model: {row['model']:<22} | "
              f"Bias: {row['b_599']:+.4f} (z={row['b_zscore']:+.2f}, rank {row['b_rank']:>4d}/1000) | "
              f"Weight Norm: {row['w_norm_599']:.4f} (z={row['w_norm_zscore']:+.2f}, rank {row['w_norm_rank']:>4d}/1000)")

    # =========================================================================
    # Step 2: Evaluation on Constant Gray, Clean Val, and Gaussian Noise s5
    # =========================================================================
    print(f"\n--- 2. Evaluating Logits & Penultimate Features across Input Conditions (n={eval_n}) ---")
    transform = get_swag_canonical_transform()

    # (a) Constant Gray Image (RGB = (128, 128, 128))
    gray_pil = Image.new("RGB", (224, 224), (128, 128, 128))
    gray_tensor = transform(gray_pil).unsqueeze(0)  # (1, 3, 224, 224)

    # (b) Prepare image tensors for Clean and Noise images
    if args.smoke:
        print("[SMOKE] Generating synthetic tensors for clean and noise image test batches...")
        clean_tensors = torch.randn(eval_n, 3, 224, 224)
        noise_tensors = torch.randn(eval_n, 3, 224, 224)
    else:
        # Load matched image indices
        subset_idx = np.load(REPO_ROOT / "data" / "revision_c" / "subset_idx_P10.npy")
        val_labels = np.load(REPO_ROOT / "data" / "imagenet_val_labels.npy")
        sorted_wnids = np.load(REPO_ROOT / "data" / "sorted_wnids.npy")

        target_indices = subset_idx[:eval_n]
        print(f"Loading {len(target_indices)} matched validation images...")

        clean_imgs = []
        noise_imgs = []

        clean_dir = REPO_ROOT / "data" / "imagenet_val" / "val"
        noise_root = REPO_ROOT / "data" / "imagenet-c" / "extracted" / "gaussian_noise" / "5"

        for idx in target_indices:
            fname = f"ILSVRC2012_val_{(idx + 1):08d}.JPEG"
            c = val_labels[idx]
            wnid = sorted_wnids[c]

            clean_path = clean_dir / fname
            noise_path = noise_root / wnid / fname

            if not clean_path.exists():
                raise FileNotFoundError(f"Clean image missing: {clean_path}")
            if not noise_path.exists():
                raise FileNotFoundError(f"Gaussian noise s5 image missing: {noise_path}")

            with Image.open(clean_path).convert("RGB") as img:
                clean_imgs.append(transform(img))
            with Image.open(noise_path).convert("RGB") as img:
                noise_imgs.append(transform(img))

        clean_tensors = torch.stack(clean_imgs, dim=0)
        noise_tensors = torch.stack(noise_imgs, dim=0)

    # Evaluate both models across the 3 regimes
    condition_records = []
    mean_features: dict[str, dict[str, np.ndarray]] = {"vit_b_16_swag": {}, "vit_b_16_supervised": {}}

    for m_name, model in [("vit_b_16_swag", model_swag), ("vit_b_16_supervised", model_sup)]:
        print(f"\nProcessing {m_name}...")

        # 1. Constant Gray
        f_gray, l_gray = extract_features_and_logits(model, gray_tensor, device, batch_size=1)
        m_gray, mf_gray = compute_condition_metrics(l_gray, f_gray, "constant_gray", m_name)
        condition_records.append(m_gray)
        mean_features[m_name]["constant_gray"] = mf_gray

        # 2. Clean Images
        f_clean, l_clean = extract_features_and_logits(model, clean_tensors, device, batch_size=args.batch_size)
        m_clean, mf_clean = compute_condition_metrics(l_clean, f_clean, "clean_val", m_name)
        condition_records.append(m_clean)
        mean_features[m_name]["clean_val"] = mf_clean

        # 3. Gaussian Noise s5 Images
        f_noise, l_noise = extract_features_and_logits(model, noise_tensors, device, batch_size=args.batch_size)
        m_noise, mf_noise = compute_condition_metrics(l_noise, f_noise, "gaussian_noise_s5", m_name)
        condition_records.append(m_noise)
        mean_features[m_name]["gaussian_noise_s5"] = mf_noise

    df_conditions = pd.DataFrame(condition_records)
    cond_csv_path = out_dir / "rev_honeycomb_condition_eval.csv"
    df_conditions.to_csv(cond_csv_path, index=False)
    print(f"\n[OK] Input condition evaluation saved -> {cond_csv_path}")

    print("\nClass 599 Performance by Input Condition:")
    for _, row in df_conditions.iterrows():
        print(f"  {row['model']:<20} | {row['condition']:<18} | "
              f"Mean Logit: {row['mean_logit_599']:+.2f} | "
              f"Mean Rank: {row['mean_rank_599']:>6.1f}/1000 | "
              f"Top-1 Share: {row['top1_share_pct']:5.1f}%")

    # =========================================================================
    # Step 3: Cosine Similarity between Mean Penultimate Features
    # =========================================================================
    print("\n--- 3. Penultimate Representation Cosine Similarity ---")
    sim_records = []

    for m_name in ["vit_b_16_swag", "vit_b_16_supervised"]:
        mf_dict = mean_features[m_name]
        sim_noisy_gray = cosine_sim(mf_dict["gaussian_noise_s5"], mf_dict["constant_gray"])
        sim_clean_gray = cosine_sim(mf_dict["clean_val"], mf_dict["constant_gray"])
        sim_noisy_clean = cosine_sim(mf_dict["gaussian_noise_s5"], mf_dict["clean_val"])

        sim_records.append({
            "model": m_name,
            "sim_noisy_vs_constant_gray": sim_noisy_gray,
            "sim_clean_vs_constant_gray": sim_clean_gray,
            "sim_noisy_vs_clean": sim_noisy_clean,
        })

    df_sim = pd.DataFrame(sim_records)
    sim_csv_path = out_dir / "rev_honeycomb_feature_similarity.csv"
    df_sim.to_csv(sim_csv_path, index=False)
    print(f"[OK] Penultimate feature similarity saved -> {sim_csv_path}")

    print("\nCosine Similarities of Mean Penultimate Class Tokens:")
    for _, row in df_sim.iterrows():
        print(f"  {row['model']:<22} | "
              f"Noisy vs. Constant Gray: {row['sim_noisy_vs_constant_gray']:.4f} | "
              f"Clean vs. Constant Gray: {row['sim_clean_vs_constant_gray']:.4f} | "
              f"Noisy vs. Clean: {row['sim_noisy_vs_clean']:.4f}")

    print("\n[SUCCESS] Module F completed.")

    if temp_dir_obj is not None:
        temp_dir_obj.cleanup()
        print("[SMOKE] Cleaned up temporary directory.")


if __name__ == "__main__":
    main()
