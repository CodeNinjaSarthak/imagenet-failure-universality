#!/usr/bin/env python3
"""ImageNet-A and ImageNet-R 200-Class Masked Evaluation and Universality for Figure 6.

Computes:
  1. Masked (200-class, official Hendrycks WNID lists) vs. Unmasked (1000-way) accuracies
     for all 12 models on ImageNet-A (N=7,500) and ImageNet-R (N=30,000).
  2. Universal failure rate U on ImageNet-A and ImageNet-R:
     - 12 models (full suite, with ResNet-50 V1)
     - 11 models (excluding ResNet-50 V1, controlling for ImageNet-A adversarial construction bias)
  3. Formats tabular outputs for manuscript Figure 6 and text.

Official 200-class references:
  - ImageNet-A: Hendrycks et al. (CVPR 2021, "Natural Adversarial Examples")
  - ImageNet-R: Hendrycks et al. (ICCV 2021, "The Many Faces of Robustness")

Run (requires external drive connected):
    python analysis/run_masked_ood_fig6.py --baseline-root <LOGITS_ROOT>
Smoke test (runs without external drive):
    python analysis/run_masked_ood_fig6.py --smoke
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Official 200 WNIDs for ImageNet-A (Hendrycks et al., CVPR 2021)
OFFICIAL_IMAGENET_A_WNIDS = [
    'n01498041', 'n01531178', 'n01534433', 'n01558993', 'n01580077',
    'n01614925', 'n01616318', 'n01631663', 'n01641577', 'n01669191',
    'n01677366', 'n01687978', 'n01694178', 'n01698640', 'n01735189',
    'n01770081', 'n01770393', 'n01774750', 'n01784675', 'n01819313',
    'n01820546', 'n01833805', 'n01843383', 'n01847000', 'n01855672',
    'n01882714', 'n01910747', 'n01914609', 'n01924916', 'n01944390',
    'n01985128', 'n01986214', 'n02007558', 'n02009912', 'n02037110',
    'n02051845', 'n02077923', 'n02085620', 'n02099601', 'n02106550',
    'n02106662', 'n02110958', 'n02119022', 'n02123394', 'n02127052',
    'n02129165', 'n02133161', 'n02137549', 'n02165456', 'n02174001',
    'n02177972', 'n02190166', 'n02206856', 'n02219486', 'n02226429',
    'n02231487', 'n02233338', 'n02236044', 'n02259212', 'n02268443',
    'n02279972', 'n02280649', 'n02281787', 'n02317335', 'n02325366',
    'n02346627', 'n02356798', 'n02361337', 'n02410509', 'n02445715',
    'n02454379', 'n02486410', 'n02492035', 'n02504458', 'n02655020',
    'n02669723', 'n02672831', 'n02676566', 'n02690373', 'n02701002',
    'n02730930', 'n02777292', 'n02782093', 'n02787622', 'n02793495',
    'n02797295', 'n02802426', 'n02814860', 'n02815834', 'n02837789',
    'n02879718', 'n02883205', 'n02895154', 'n02906734', 'n02948072',
    'n02951358', 'n02980441', 'n02992211', 'n02999410', 'n03014705',
    'n03026506', 'n03124043', 'n03125729', 'n03187595', 'n03196217',
    'n03223299', 'n03250847', 'n03255030', 'n03291819', 'n03325584',
    'n03355925', 'n03384352', 'n03388043', 'n03417042', 'n03443371',
    'n03444034', 'n03445924', 'n03452741', 'n03483316', 'n03584829',
    'n03590841', 'n03594945', 'n03617480', 'n03666591', 'n03670208',
    'n03717622', 'n03720891', 'n03721384', 'n03724870', 'n03775071',
    'n03788195', 'n03804744', 'n03837869', 'n03840681', 'n03854065',
    'n03888257', 'n03891332', 'n03935335', 'n03982430', 'n04019541',
    'n04033901', 'n04039381', 'n04067472', 'n04086273', 'n04099969',
    'n04118538', 'n04131690', 'n04133789', 'n04141076', 'n04146614',
    'n04147183', 'n04179913', 'n04208210', 'n04235860', 'n04252077',
    'n04252225', 'n04254120', 'n04270147', 'n04275548', 'n04310018',
    'n04317175', 'n04344873', 'n04347754', 'n04355338', 'n04366367',
    'n04376876', 'n04389033', 'n04399382', 'n04442312', 'n04456115',
    'n04482393', 'n04507155', 'n04509417', 'n04532670', 'n04540053',
    'n04554684', 'n04562935', 'n04591713', 'n04606251', 'n07583066',
    'n07695742', 'n07697313', 'n07697537', 'n07714990', 'n07718472',
    'n07720875', 'n07734744', 'n07749582', 'n07753592', 'n07760859',
    'n07768694', 'n07831146', 'n09229709', 'n09246464', 'n09472597',
    'n09835506', 'n11879895', 'n12057211', 'n12144580', 'n12267677'
]

# Official 200 WNIDs for ImageNet-R (Hendrycks et al., ICCV 2021)
OFFICIAL_IMAGENET_R_WNIDS = [
    'n01443537', 'n01484850', 'n01494475', 'n01498041', 'n01514859',
    'n01518878', 'n01531178', 'n01534433', 'n01614925', 'n01616318',
    'n01630670', 'n01632777', 'n01644373', 'n01677366', 'n01694178',
    'n01748264', 'n01770393', 'n01774750', 'n01784675', 'n01806143',
    'n01820546', 'n01833805', 'n01843383', 'n01847000', 'n01855672',
    'n01860187', 'n01882714', 'n01910747', 'n01944390', 'n01983481',
    'n01986214', 'n02007558', 'n02009912', 'n02051845', 'n02056570',
    'n02066245', 'n02071294', 'n02077923', 'n02085620', 'n02086240',
    'n02088094', 'n02088238', 'n02088364', 'n02088466', 'n02091032',
    'n02091134', 'n02092339', 'n02094433', 'n02096585', 'n02097298',
    'n02098286', 'n02099601', 'n02099712', 'n02102318', 'n02106030',
    'n02106166', 'n02106550', 'n02106662', 'n02108089', 'n02108915',
    'n02109525', 'n02110185', 'n02110341', 'n02110958', 'n02112018',
    'n02112137', 'n02113023', 'n02113624', 'n02113799', 'n02114367',
    'n02117135', 'n02119022', 'n02123045', 'n02128385', 'n02128757',
    'n02129165', 'n02129604', 'n02130308', 'n02134084', 'n02138441',
    'n02165456', 'n02190166', 'n02206856', 'n02219486', 'n02226429',
    'n02233338', 'n02236044', 'n02268443', 'n02279972', 'n02317335',
    'n02325366', 'n02346627', 'n02356798', 'n02363005', 'n02364673',
    'n02391049', 'n02395406', 'n02398521', 'n02410509', 'n02423022',
    'n02437616', 'n02445715', 'n02447366', 'n02480495', 'n02480855',
    'n02481823', 'n02483362', 'n02486410', 'n02510455', 'n02526121',
    'n02607072', 'n02655020', 'n02672831', 'n02701002', 'n02749479',
    'n02769748', 'n02793495', 'n02797295', 'n02802426', 'n02808440',
    'n02814860', 'n02823750', 'n02841315', 'n02843684', 'n02883205',
    'n02906734', 'n02909870', 'n02939185', 'n02948072', 'n02950826',
    'n02951358', 'n02966193', 'n02980441', 'n02992529', 'n03124170',
    'n03272010', 'n03345487', 'n03372029', 'n03424325', 'n03452741',
    'n03467068', 'n03481172', 'n03494278', 'n03495258', 'n03498962',
    'n03594945', 'n03602883', 'n03630383', 'n03649909', 'n03676483',
    'n03710193', 'n03773504', 'n03775071', 'n03888257', 'n03930630',
    'n03947888', 'n04086273', 'n04118538', 'n04133789', 'n04141076',
    'n04146614', 'n04147183', 'n04192698', 'n04254680', 'n04266014',
    'n04275548', 'n04310018', 'n04325704', 'n04347754', 'n04389033',
    'n04409515', 'n04465501', 'n04487394', 'n04522168', 'n04536866',
    'n04552348', 'n04591713', 'n07614500', 'n07693725', 'n07695742',
    'n07697313', 'n07697537', 'n07714571', 'n07714990', 'n07718472',
    'n07720875', 'n07734744', 'n07742313', 'n07745940', 'n07749582',
    'n07753275', 'n07753592', 'n07768694', 'n07873807', 'n07880968',
    'n07920052', 'n09472597', 'n09835506', 'n10565667', 'n12267677'
]

ALL_MODELS = [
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
    parser = argparse.ArgumentParser(description="ImageNet-A & ImageNet-R Masked Evaluation")
    parser.add_argument(
        "--baseline-root",
        type=str,
        default="<LOGITS_ROOT>",
        help="Root path to evaluation results (default: <LOGITS_ROOT>)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="analysis/revision_out",
        help="Directory to save outputs (default: analysis/revision_out)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast smoke test with synthetic logits without requiring external drive",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of samples evaluated per dataset (useful for rapid sanity checks)",
    )
    return parser.parse_args()


def build_mask(wnids: List[str], class_index_path: Path) -> np.ndarray:
    """Build a boolean mask of length 1000 matching standard ImageNet-1K index order."""
    with open(class_index_path, "r") as f:
        class_index = json.load(f)
    wnid_to_idx = {v[0]: int(k) for k, v in class_index.items()}
    mask = np.zeros(1000, dtype=bool)
    for w in wnids:
        if w in wnid_to_idx:
            mask[wnid_to_idx[w]] = True
    return mask


def resolve_model_logits_path(base_root: Path, dataset_name: str, prefix: str, model_name: str) -> Path | None:
    """Resolve path to logits .pt file for a given model, handling directory and filename aliases."""
    dir_candidates = [model_name]
    if model_name == "resnet50_v1":
        dir_candidates.append("resnet50")
    elif model_name == "resnet50":
        dir_candidates.append("resnet50_v1")

    for d_cand in dir_candidates:
        m_dir = base_root / dataset_name / d_cand
        if not m_dir.is_dir():
            continue
        fn_candidates = [
            f"{prefix}_logits_{model_name}.pt",
            f"{prefix}_logits_{d_cand}.pt",
            f"{dataset_name}_logits_{model_name}.pt",
            f"{dataset_name}_logits_{d_cand}.pt",
        ]
        if model_name in ("resnet50_v1", "resnet50"):
            fn_candidates.extend([
                f"{prefix}_logits_resnet50.pt",
                f"{prefix}_logits_resnet50_v1.pt",
            ])
        for fn in fn_candidates:
            p = m_dir / fn
            if p.is_file() and not p.name.startswith("._"):
                return p
    return None


def main() -> None:
    args = parse_args()
    base_root = Path(args.baseline_root)
    if not args.smoke:
        if not base_root.exists() or args.baseline_root == "<LOGITS_ROOT>":
            sys.exit("Error: Pass --baseline-root pointing to the logits tree (or use --smoke for smoke testing).")

    out_dir = REPO_ROOT / args.output_dir if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("ImageNet-A and ImageNet-R 200-Class Masked Evaluation (Fig 6 & Universality)")
    print(f"Baseline Root    : {base_root if not args.smoke else 'SYNTHETIC SMOKE MODE'}")
    print(f"Output Directory : {out_dir}")
    print(f"Models Evaluated : {len(ALL_MODELS)} architectures")
    print(f"Sample Limit     : {args.limit if args.limit is not None else 'Full dataset'}")
    print("=" * 80)

    class_index_p = REPO_ROOT / "imagenet_class_index.json"
    mask_a = build_mask(OFFICIAL_IMAGENET_A_WNIDS, class_index_p)
    mask_r = build_mask(OFFICIAL_IMAGENET_R_WNIDS, class_index_p)

    print(f"Built official masks: ImageNet-A = {np.sum(mask_a)} classes, ImageNet-R = {np.sum(mask_r)} classes.")

    rng = np.random.default_rng(42)

    # Datasets to evaluate: (name, prefix, default_N, mask)
    datasets_config = [
        ("imagenet_a", "a", 7500, mask_a),
        ("imagenet_r", "r", 30000, mask_r),
    ]

    per_model_rows = []
    universality_rows = []

    for d_name, d_prefix, d_N, d_mask in datasets_config:
        print(f"\n" + "-" * 60)
        print(f"Evaluating {d_name.upper()} (Target N={d_N:,d})...")
        print("-" * 60)

        N_eval = 200 if args.smoke else d_N
        if args.limit is not None:
            N_eval = min(N_eval, args.limit)

        # 1. Load labels or generate synthetic
        if args.smoke:
            active_classes = np.where(d_mask)[0]
            labels = rng.choice(active_classes, size=N_eval)
        else:
            # Reconstruct true labels from per-class stats exactly as revision_masked_ood.py does
            stats_p = base_root / d_name / "resnet50" / f"{d_prefix}_per_class_stats_resnet50.csv"
            if not stats_p.exists():
                stats_p = base_root / d_name / "resnet50_v1" / f"{d_prefix}_per_class_stats_resnet50_v1.csv"
            if not stats_p.exists():
                stats_p = base_root / d_name / "resnet50" / f"{d_prefix}_per_class_stats_resnet50_v1.csv"

            if stats_p.exists():
                df_stats = pd.read_csv(stats_p)
                labels = np.repeat(df_stats["imagenet_class_idx"].values, df_stats["sample_count"].values)
            else:
                for cand_lbl in [f"{d_prefix}_labels.npy", f"{d_name}_labels.npy", "labels.npy"]:
                    p_lbl = base_root / d_name / cand_lbl
                    if p_lbl.exists():
                        labels = np.load(p_lbl)
                        break
                else:
                    raise FileNotFoundError(
                        f"Could not load labels for {d_name} from per-class stats or labels.npy under {base_root / d_name}"
                    )

            if args.limit is not None:
                labels = labels[:args.limit]
            N_eval = len(labels)

        print(f"Loaded {len(labels):,d} ground truth labels for {d_name.upper()}.")

        # 2. Check logits availability for all 12 models
        available_models: List[str] = []
        missing_models: List[str] = []
        if not args.smoke:
            for m_name in ALL_MODELS:
                lp = resolve_model_logits_path(base_root, d_name, d_prefix, m_name)
                if lp is not None:
                    available_models.append(m_name)
                else:
                    missing_models.append(m_name)

            if missing_models:
                print(f"  [NOTE] {len(missing_models)} model(s) lack {d_name.upper()} logits: {', '.join(missing_models)}")
            else:
                print(f"  [INFO] All {len(ALL_MODELS)} models have {d_name.upper()} logits available.")
        else:
            print(f"  [INFO] Smoke mode: Generating synthetic logits for all {len(ALL_MODELS)} models.")

        # 3. Storage for correctness: shape (M, N)
        C_unm = np.zeros((len(ALL_MODELS), N_eval), dtype=np.uint8)
        C_mask = np.zeros((len(ALL_MODELS), N_eval), dtype=np.uint8)
        evaluated_indices: List[int] = []

        for m_idx, m_name in enumerate(ALL_MODELS):
            if args.smoke:
                fake_logits = rng.normal(0, 1, size=(N_eval, 1000)).astype(np.float32)
                preds_unm = np.argmax(fake_logits, axis=1)
                fake_masked = fake_logits.copy()
                fake_masked[:, ~d_mask] = -1e9
                preds_m = np.argmax(fake_masked, axis=1)

                c_u = (preds_unm == labels).astype(np.uint8)
                c_m = (preds_m == labels).astype(np.uint8)
                C_unm[m_idx] = c_u
                C_mask[m_idx] = c_m
                evaluated_indices.append(m_idx)

                acc_unm = float(np.mean(c_u) * 100.0)
                acc_m = float(np.mean(c_m) * 100.0)
                delta = acc_m - acc_unm
            else:
                lp = resolve_model_logits_path(base_root, d_name, d_prefix, m_name)
                if lp is None:
                    print(f"  [{m_idx + 1:2d}/12] {m_name:<18} | [SKIPPED - Logits missing]")
                    per_model_rows.append({
                        "dataset": d_name,
                        "model": m_name,
                        "acc_unmasked": np.nan,
                        "acc_masked": np.nan,
                        "delta_accuracy": np.nan,
                    })
                    continue

                logits = torch.load(lp, map_location="cpu")
                if isinstance(logits, dict) and "logits" in logits:
                    logits = logits["logits"]
                logits = logits.float()
                if args.limit is not None:
                    logits = logits[:N_eval]

                # Unmasked 1000-way argmax
                preds_unm = torch.argmax(logits, dim=1).numpy().astype(np.int32)
                c_u = (preds_unm == labels).astype(np.uint8)

                # Masked 200-class evaluation
                logits_m = logits.clone()
                logits_m[:, ~d_mask] = -float("inf")
                preds_m = torch.argmax(logits_m, dim=1).numpy().astype(np.int32)
                c_m = (preds_m == labels).astype(np.uint8)

                C_unm[m_idx] = c_u
                C_mask[m_idx] = c_m
                evaluated_indices.append(m_idx)

                acc_unm = float(np.mean(c_u) * 100.0)
                acc_m = float(np.mean(c_m) * 100.0)
                delta = acc_m - acc_unm

            print(f"  [{m_idx + 1:2d}/12] {m_name:<18} | Unmasked: {acc_unm:5.2f}% | Masked: {acc_m:5.2f}% (Delta: {delta:+5.2f}% pts)")

            per_model_rows.append({
                "dataset": d_name,
                "model": m_name,
                "acc_unmasked": acc_unm,
                "acc_masked": acc_m,
                "delta_accuracy": delta,
            })

        # 4. Universality calculations
        if len(evaluated_indices) > 0:
            C_u_eval = C_unm[evaluated_indices]
            C_m_eval = C_mask[evaluated_indices]
            u_unm_avail = int(np.sum(np.all(C_u_eval == 0, axis=0)))
            u_mask_avail = int(np.sum(np.all(C_m_eval == 0, axis=0)))
            suite_label = "all_12_models" if len(evaluated_indices) == 12 else f"{len(evaluated_indices)}_available_models"

            universality_rows.append({
                "dataset": d_name,
                "protocol": "unmasked_1000way",
                "model_suite": suite_label,
                "num_models": len(evaluated_indices),
                "sample_count": N_eval,
                "universal_failures_count": u_unm_avail,
                "universal_failure_rate": float(u_unm_avail / N_eval),
                "universal_failure_pct": float(u_unm_avail / N_eval * 100.0),
            })
            universality_rows.append({
                "dataset": d_name,
                "protocol": "masked_200way",
                "model_suite": suite_label,
                "num_models": len(evaluated_indices),
                "sample_count": N_eval,
                "universal_failures_count": u_mask_avail,
                "universal_failure_rate": float(u_mask_avail / N_eval),
                "universal_failure_pct": float(u_mask_avail / N_eval * 100.0),
            })

        # Excluding ResNet-50 V1
        no_r50_indices = [i for i in evaluated_indices if ALL_MODELS[i] not in ("resnet50_v1", "resnet50")]
        if len(no_r50_indices) > 0:
            C_u_11 = C_unm[no_r50_indices]
            C_m_11 = C_mask[no_r50_indices]
            u_unm_11 = int(np.sum(np.all(C_u_11 == 0, axis=0)))
            u_mask_11 = int(np.sum(np.all(C_m_11 == 0, axis=0)))

            universality_rows.append({
                "dataset": d_name,
                "protocol": "unmasked_1000way",
                "model_suite": f"{len(no_r50_indices)}_models_excl_resnet50_v1",
                "num_models": len(no_r50_indices),
                "sample_count": N_eval,
                "universal_failures_count": u_unm_11,
                "universal_failure_rate": float(u_unm_11 / N_eval),
                "universal_failure_pct": float(u_unm_11 / N_eval * 100.0),
            })
            universality_rows.append({
                "dataset": d_name,
                "protocol": "masked_200way",
                "model_suite": f"{len(no_r50_indices)}_models_excl_resnet50_v1",
                "num_models": len(no_r50_indices),
                "sample_count": N_eval,
                "universal_failures_count": u_mask_11,
                "universal_failure_rate": float(u_mask_11 / N_eval),
                "universal_failure_pct": float(u_mask_11 / N_eval * 100.0),
            })

    # Export tables
    df_models = pd.DataFrame(per_model_rows)
    df_univ = pd.DataFrame(universality_rows)

    out_csv_fig6 = out_dir / "masked_ood_fig6_data.csv"
    out_csv_univ = out_dir / "masked_ood_universality_summary.csv"

    df_models.to_csv(out_csv_fig6, index=False)
    df_univ.to_csv(out_csv_univ, index=False)

    print("\n" + "=" * 80)
    print("UNIVERSALITY SUMMARY (ImageNet-A & ImageNet-R):")
    print("=" * 80)
    print(df_univ[["dataset", "protocol", "model_suite", "sample_count", "universal_failures_count", "universal_failure_pct"]].to_string(index=False))
    print("=" * 80)
    print(f"\nSaved Fig 6 model accuracies -> {out_csv_fig6}")
    print(f"Saved universality summary   -> {out_csv_univ}")


if __name__ == "__main__":
    main()
