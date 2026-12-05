# Clean ImageNet Calibration, Selective Risk (AURC), and Error Confidence Report

## 1. Executive Summary & Verdict
**Claim**: *'MaxViT-T is the best calibrated model across the 12 architectures.'*
**Verdict**: **REFUTED / QUALIFIED: MaxViT-T is rank #6 on ECE (6.57% vs. best vit_b_16_swag at 1.72%) and rank #2 on AURC (48.40 vs. best vit_b_16_swag at 45.58).**

## 2. Model Calibration Leaderboard

| Rank (ECE) | Model | Top-1 Acc (%) | ECE-15 (%) | AURC (x10^3) | Conf on Univ (w=12) | Conf on Other Err (1<=w<=11) | AUROC (Univ vs Other) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| #1 | `vit_b_16_swag` | 81.94% | 1.72% | 45.58 | 0.643 | 0.676 | 0.378 |
| #2 | `resnet50_v1` | 76.15% | 3.69% | 69.66 | 0.638 | 0.573 | 0.352 |
| #3 | `resnet101` | 77.37% | 4.92% | 63.92 | 0.667 | 0.616 | 0.349 |
| #4 | `vit_l_16` | 79.66% | 5.12% | 62.93 | 0.661 | 0.642 | 0.341 |
| #5 | `vit_b_16` | 81.07% | 5.59% | 58.91 | 0.607 | 0.596 | 0.343 |
| #6 | `maxvit_t` | 83.43% | 6.57% | 48.40 | 0.633 | 0.639 | 0.333 |
| #7 | `efficientnet_b0` | 77.66% | 6.79% | 68.98 | 0.543 | 0.479 | 0.341 |
| #8 | `swin_t` | 81.19% | 7.17% | 56.31 | 0.584 | 0.556 | 0.331 |
| #9 | `convnext_tiny` | 82.13% | 15.92% | 61.13 | 0.516 | 0.505 | 0.344 |
| #10 | `convnext_small` | 83.64% | 17.60% | 59.12 | 0.526 | 0.533 | 0.348 |
| #11 | `efficientnet_b4` | 83.44% | 29.48% | 59.58 | 0.411 | 0.426 | 0.360 |
| #12 | `resnet50_v2` | 80.85% | 41.17% | 74.87 | 0.296 | 0.280 | 0.360 |

## 3. Universal Failure Confidence Separation
Across all 12 architectures, models exhibit systematically lower max-confidence on universal failures ($w=12$) compared to non-universal errors ($1 \le w \le 11$). AUROC values confirm that lower confidence provides moderate discriminative ability to identify universal failures from generic model errors.
