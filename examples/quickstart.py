"""Quickstart: cross-model failure universality metrics on synthetic data.

Uses a made-up toy correctness matrix (not experiment data) so you can
verify the API works without touching real experiment data. Run this
directly:

    python examples/quickstart.py

Every printed number below is checked with an assert, so a silent
failure isn't possible: if the module is broken, this script raises.
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from src.universality import (
    class_universality,
    enrichment_ratio,
    independence_null,
    marginal_error_rates,
    pairwise_kappa,
    universal_failure_rate,
    wrongness_distribution,
)

# Toy example: 3 models, 10 samples. 1 = correct, 0 = incorrect.
# Worked out by hand: per-sample wrongness (models failing) is
#   [1, 1, 3, 0, 0, 1, 1, 1, 0, 3]
# so samples 2 and 9 fail all 3 models (universal failures),
# samples 3, 4, 8 are correct on all 3 models, and the rest fail
# exactly 1 model each.
correctness = np.array([
    [1, 1, 0, 1, 1, 0, 1, 1, 1, 0],
    [1, 0, 0, 1, 1, 1, 1, 0, 1, 0],
    [0, 1, 0, 1, 1, 1, 0, 1, 1, 0],
])

# --- universal-failure rate ---
rate = universal_failure_rate(correctness)
print("universal-failure rate:", rate)
assert abs(rate - 0.2) < 1e-9  # samples 2 and 9 fail all 3 models

# --- wrongness distribution ---
wd = wrongness_distribution(correctness)
print("wrongness distribution (w=0..3):", wd.tolist())
assert wd.tolist() == [3, 5, 0, 2]
assert wd.sum() == correctness.shape[1]

# --- independence null + enrichment ---
error_rates = marginal_error_rates(correctness)
print("per-model error rates:", error_rates.tolist())
# model 0 is wrong on 3/10 samples, models 1 and 2 are wrong on 4/10 each
assert np.allclose(error_rates, [0.3, 0.4, 0.4])

null = independence_null(error_rates)
print("independence null:", null)
assert abs(null - 0.3 * 0.4 * 0.4) < 1e-9  # 0.048

enrichment = enrichment_ratio(rate, null)
print("enrichment ratio:", enrichment)
assert abs(enrichment - (0.2 / 0.048)) < 1e-9  # observed / null

# enrichment_ratio returns inf when the null rate is exactly 0
assert enrichment_ratio(0.2, 0.0) == float("inf")

# --- pairwise kappa ---
kappa = pairwise_kappa(correctness)
print("pairwise kappa matrix:\n", kappa)
assert kappa.shape == (3, 3)
assert np.allclose(np.diag(kappa), 1.0)
assert np.allclose(kappa, kappa.T)  # symmetric

# --- class-level universality (separate toy example: 2 models, 5 classes) ---
# Model A's 2 lowest-accuracy classes: {0, 3}. Model B's: {3, 4}.
# Intersection should be {3}.
acc_model_a = np.array([0.10, 0.90, 0.80, 0.20, 0.95])
acc_model_b = np.array([0.85, 0.90, 0.70, 0.05, 0.15])
universal_classes = class_universality([acc_model_a, acc_model_b], k=2)
print("universally-hard classes (toy, k=2):", universal_classes)
assert universal_classes == {3}

print("\nAll synthetic checks passed.")
