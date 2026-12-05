# Blind Controlled Audit: Final Adjudicated Results Summary

## 1. Pre-Adjudication Inter-Annotator Agreement
- **Total Samples Evaluated**: 300 / 300
- **Raw Agreement (Identical Labels)**: 75.67% (227 / 300)
- **4-Class Cohen's Kappa**: 0.6163
- **Binary Label-Space Artifact Kappa**: 0.5978
- **Disagreements Requiring Adjudication**: 73 (24.3%)

### Annotator 1 vs. Annotator 2 Confusion Matrix (All Samples)
| Annotator 1 \ Annotator 2 | a (Confusable) | b (Multi-label) | c (Mislabeled) | d (Hard-but-valid) | Total |
|---|---|---|---|---|---|
| **a (Confusable Pair)** | 55 | 2 | 2 | 20 | **79** |
| **b (Multi-Label)** | 3 | 26 | 2 | 28 | **59** |
| **c (Mislabeled GT)** | 1 | 2 | 17 | 1 | **21** |
| **d (Hard-but-Valid)** | 12 | 0 | 0 | 129 | **141** |
| **Total** | 71 | 30 | 21 | 178 | **300** |

### Annotator 1 vs. Annotator 2 Disagreements Only (Off-Diagonal)
| Annotator 1 \ Annotator 2 | a (Confusable) | b (Multi-label) | c (Mislabeled) | d (Hard-but-valid) | Total |
|---|---|---|---|---|---|
| **a (Confusable Pair)** | 0 | 2 | 2 | 20 | **24** |
| **b (Multi-Label)** | 3 | 0 | 2 | 28 | **33** |
| **c (Mislabeled GT)** | 1 | 2 | 0 | 1 | **4** |
| **d (Hard-but-Valid)** | 12 | 0 | 0 | 0 | **12** |
| **Total** | 16 | 4 | 4 | 49 | **73** |

## 2. Adjudication & Category Movement
- **Consensus Items**: 227 (75.7%)
- **Adjudicated Items**: 73 (24.3%)

| Category | Consensus Items (N) | Consensus (%) | Adjudicated Items (N) | Adjudicated (%) | Final Total (N) | Final Total (%) |
|---|---|---|---|---|---|---|
| a (Confusable Pair) | 55 | 24.2% | 24 | 32.9% | 79 | 26.3% |
| b (Multi-Label) | 26 | 11.5% | 9 | 12.3% | 35 | 11.7% |
| c (Mislabeled GT) | 17 | 7.5% | 5 | 6.8% | 22 | 7.3% |
| d (Hard-but-Valid) | 129 | 56.8% | 35 | 47.9% | 164 | 54.7% |
| Label-Space Artifact (a+b+c) | 98 | 43.2% | 38 | 52.1% | 136 | 45.3% |

## 3. Final Category Breakdown (Universal vs. Control)
| Category | Universal Count | Universal % | Universal 95% CI | Control Count | Control % | Control 95% CI |
|---|---|---|---|---|---|---|
| a (Confusable Pair) | 45 / 150 | 30.00% | [23.24%, 37.76%] | 34 / 150 | 22.67% | [16.70%, 30.00%] |
| b (Multi-Label) | 25 / 150 | 16.67% | [11.55%, 23.45%] | 10 / 150 | 6.67% | [3.66%, 11.84%] |
| c (Mislabeled GT) | 15 / 150 | 10.00% | [6.15%, 15.84%] | 7 / 150 | 4.67% | [2.28%, 9.32%] |
| d (Hard-but-Valid) | 65 / 150 | 43.33% | [35.67%, 51.33%] | 99 / 150 | 66.00% | [58.10%, 73.10%] |
| Label-Space Artifact (a+b+c) | 85 / 150 | 56.67% | [48.67%, 64.33%] | 51 / 150 | 34.00% | [26.90%, 41.90%] |

## 4. Statistical Significance (Label-Space Artifact Enrichment)
- **2x2 Contingency Table (Artifact vs. Hard-but-Valid)**:
  - Universal: 85 artifacts, 65 hard-but-valid (Total: 150)
  - Control: 51 artifacts, 99 hard-but-valid (Total: 150)
- **Odds Ratio**: 2.5385
- **Fisher's Exact Test p-value**: 1.2178e-04
- **Chi-Square Statistic**: 14.6476 (p = 1.2960e-04)

**Conclusion**: Statistically significant enrichment of label-space artifacts in universal failures (p < 0.05).
