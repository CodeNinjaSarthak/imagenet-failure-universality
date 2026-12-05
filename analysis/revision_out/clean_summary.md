# Clean ImageNet Failure Universality: Headline Findings

**Dataset**: ImageNet-1K Validation Set ($N = 50,000$ images, 1,000 classes, 50 images/class).  
**Model Suite**: 12 diverse architectures (resnet50_v1, resnet50_v2, resnet101, convnext_tiny, convnext_small, efficientnet_b0, efficientnet_b4, vit_b_16, vit_l_16, swin_t, maxvit_t, vit_b_16_swag).  

---

## 1. Universality and Null Models
- **Observed Universal Failure Rate ($U$)**: **6.912%** (3,456 / 50,000 images) [95% CI: 6.714%, 7.124%]
- **All-Correct Fraction**: **61.68%** (30,842 / 50,000 images) [95% CI: 61.30%, 62.04%]
- **Mean Pairwise Cohen's Kappa ($\bar{\kappa}$)**: **0.6571** [95% CI: 0.6526, 0.6618]

### Statistical Null Comparisons:
1. **Naive Sample-Level Independence Null**:
   - $U_{\text{naive}} = \prod_{m=1}^{12} p_m = $ **2.423e-09**
   - Enrichment Ratio ($U / U_{\text{naive}}$): **28,528,568.7×**
2. **Class-Conditional Independence Null**:
   - $U_{\text{class}} = \sum_c \frac{N_c}{N} \prod_{m=1}^{12} p_{m,c} = $ **2.560e-04**
   - Enrichment Ratio ($U / U_{\text{class}}$): **270.0×** [95% CI: 130.4×, 304.9×]
3. **Class-Stratified Permutation Null** ($B=10,000$ replicates):
   - Mean Universal Failures: **12.78** images (2.556e-04)
   - Permutation $p$-value: **0.0000e+00**
   - Enrichment Ratio ($U / U_{\text{perm}}$): **270.4×**

*Core Finding*: Even after fully conditioning on per-class difficulty across all 1,000 classes, universal failure remains enriched by **270.0×**, proving that failure universality is driven by sample-level image characteristics rather than mere class-level hardness.

---

## 2. Wrongness Distribution Discrepancies
- **Total Variation Distance (Observed vs. Naive)**: **0.7125**
- **Total Variation Distance (Observed vs. Class-Conditional)**: **0.5143**

---

## 3. Class-Level Failure Concentration
- **Gini Coefficient of Universal Failures across Classes**: **0.5649**
- **Normalized Shannon Entropy**: **0.9167**
- **Effective Number of Failing Classes** ($\exp(H)$): **562.5** / 1,000
- **Share of Universal Failures in Top-20 Classes**: **11.46%**
- **Universal Bottom-K Classes**:
  - $K=10$: **3** universal classes (stable), **3** (inclusive)
  - $K=25$: **10** universal classes (stable), **11** (inclusive)
  - $K=50$: **20** universal classes (stable), **22** (inclusive)
  - $K=100$: **48** universal classes (stable), **52** (inclusive)

---

## 4. Higher-Order Model Subsets & Consistency Dissociation
- Evaluated all **4,083** non-trivial model subsets (sizes 2 through 12).
- **OLS Regression** ($R^2 = 0.7892$):
  $$U = -0.0029 + 0.2039 \cdot \bar{\kappa} + -0.0065 \cdot \text{size}$$
- **Partial Correlation** $\rho(U, \bar{\kappa} \mid \text{size})$: **0.6129** ($p = 0.000e+00$)
- Within-size Spearman rank correlations are statistically robust when controlling for subset size, resolving the unconditioned $p=0.12$ ambiguity.
