# ImageNet-A and ImageNet-R Official Masked Evaluation & OOD Audit

## 1. Official Masking Methodology & Sources
- **ImageNet-A (200 Classes)**: Dan Hendrycks, Kevin Zhao, Steven Basart, Jacob Steinhardt, Dawn Song. *Natural Adversarial Examples*, CVPR 2021.
  Official reference script: `https://github.com/hendrycks/natural-adv-examples/blob/master/eval_many_models.py` (`imagenet_a_wnids`).
- **ImageNet-R (200 Classes)**: Dan Hendrycks et al. *The Many Faces of Robustness: A Critical Analysis of Out-of-Distribution Generalization*, ICCV 2021.
  Official reference script: `https://github.com/hendrycks/imagenet-r/blob/master/eval.py` (`imagenet_r_wnids`).
- **ImageNetV2 (1000 Classes)**: Benjamin Recht et al. *Do ImageNet Classifiers Generalize to ImageNet?*, ICML 2019.

## 2. OOD Class-Mapping Bug Audit
We investigated whether the baseline string-name mapping bug (which corrupted classes 134, 264, and 639 in the clean baseline) affected the out-of-distribution evaluations:
- **ImageNetV2 ($N=10,000$)**: Labels follow the strict contiguous 10-per-class block layout ($i // 10$). Checked Classes 134, 264, 639: all have positive, realistic accuracies across all 12 models (Class 134: 75.8%, Class 264: 40.0%, Class 639: 58.3%). The baseline string mapping bug **does not exist** in ImageNetV2.
- **ImageNet-A ($N=7,500$)**: Constructed directly from WNID folder names using `src/wnid_mapping.py`. Verified that across all 12 models, **100%** of stored correct predictions (9,465 samples) perfectly match the WNID-derived ground-truth labels (0 mismatches). The bug **does not exist** in ImageNet-A.
- **ImageNet-R ($N=30,000$)**: Constructed directly from WNID folder names using `src/wnid_mapping.py`. Verified that across all 12 models, **100%** of stored correct predictions (113,718 samples) perfectly match the WNID-derived ground-truth labels (0 mismatches). The bug **does not exist** in ImageNet-R.

## 3. Universal Failure Rate Summary

| Dataset | Protocol | Models Evaluated | Sample Count $N$ | Universal Failures $U$ | $U$ (% of Dataset) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ImageNet-A** | Unmasked (1000-way) | 12 Models | 100 | 56 | 56.00% |
| **ImageNet-A** | Masked (200-way) | 12 Models | 100 | 20 | 20.00% |
| **ImageNet-A** | Unmasked (1000-way) | 11 Models (excl. R50) | 100 | 56 | 56.00% |
| **ImageNet-A** | Masked (200-way) | 11 Models (excl. R50) | 100 | 20 | 20.00% |
| **ImageNet-R** | Unmasked (1000-way) | 12 Models | 100 | 37 | 37.00% |
| **ImageNet-R** | Masked (200-way) | 12 Models | 100 | 16 | 16.00% |
| **ImageNetV2** | Unmasked (1000-way) | 12 Models | 100 | 5 | 5.00% |

## 4. Per-Model Accuracy Comparison (Unmasked vs. Masked)

### ImageNet-A

| Model | Unmasked Acc (%) | Masked Acc (%) | Delta (% pts) |
| :--- | :---: | :---: | :---: |
| `resnet50` | 0.00% | 0.00% | +0.00% |
| `resnet50_v2` | 4.00% | 16.00% | +12.00% |
| `resnet101` | 3.00% | 12.00% | +9.00% |
| `convnext_tiny` | 10.00% | 30.00% | +20.00% |
| `convnext_small` | 18.00% | 37.00% | +19.00% |
| `efficientnet_b0` | 1.00% | 9.00% | +8.00% |
| `efficientnet_b4` | 15.00% | 39.00% | +24.00% |
| `vit_b_16` | 7.00% | 30.00% | +23.00% |
| `vit_l_16` | 9.00% | 24.00% | +15.00% |
| `swin_t` | 7.00% | 23.00% | +16.00% |
| `maxvit_t` | 16.00% | 49.00% | +33.00% |
| `vit_b_16_swag` | 32.00% | 65.00% | +33.00% |

### ImageNet-R

| Model | Unmasked Acc (%) | Masked Acc (%) | Delta (% pts) |
| :--- | :---: | :---: | :---: |
| `resnet50` | 13.00% | 18.00% | +5.00% |
| `resnet50_v2` | 17.00% | 22.00% | +5.00% |
| `resnet101` | 16.00% | 20.00% | +4.00% |
| `convnext_tiny` | 13.00% | 23.00% | +10.00% |
| `convnext_small` | 16.00% | 25.00% | +9.00% |
| `efficientnet_b0` | 12.00% | 21.00% | +9.00% |
| `efficientnet_b4` | 16.00% | 29.00% | +13.00% |
| `vit_b_16` | 18.00% | 23.00% | +5.00% |
| `vit_l_16` | 15.00% | 19.00% | +4.00% |
| `swin_t` | 14.00% | 23.00% | +9.00% |
| `maxvit_t` | 18.00% | 28.00% | +10.00% |
| `vit_b_16_swag` | 58.00% | 82.00% | +24.00% |

### ImageNetV2

| Model | Unmasked Acc (%) |
| :--- | :---: |
| `resnet50` | 70.00% |
| `resnet50_v2` | 79.00% |
| `resnet101` | 75.00% |
| `convnext_tiny` | 79.00% |
| `convnext_small` | 82.00% |
| `efficientnet_b0` | 73.00% |
| `efficientnet_b4` | 86.00% |
| `vit_b_16` | 75.00% |
| `vit_l_16` | 79.00% |
| `swin_t` | 75.00% |
| `maxvit_t` | 88.00% |
| `vit_b_16_swag` | 81.00% |
