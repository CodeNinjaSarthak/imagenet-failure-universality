"""Unit tests for src/nulls.py using synthetic small data.

Run with: uv run --with pytest pytest tests/test_nulls.py -v
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from src.nulls import (
    bootstrap_ci,
    bottom_k_classes,
    bottom_k_sweep,
    class_conditional_null,
    class_conditional_wrongness_pmf,
    class_failure_concentration,
    class_stratified_permutation,
    cohen_kappa,
    mean_pairwise_kappa,
    naive_null,
    poisson_binomial_pmf,
    universal_failure_rate,
    wilson_ci,
    wrongness_counts,
)

# Toy correctness matrix: 3 models, 12 samples across 3 classes (4 samples each)
# Classes: [0, 0, 0, 0,  1, 1, 1, 1,  2, 2, 2, 2]
LABELS = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=int)

# Model 0: errors on [0, 2, 4, 8] -> 4 errors (error rate = 4/12 = 1/3)
# Model 1: errors on [0, 2, 5, 8] -> 4 errors (error rate = 4/12 = 1/3)
# Model 2: errors on [0, 2, 6, 8] -> 4 errors (error rate = 4/12 = 1/3)
# Universal failures (all 3 models fail = 0): images 0, 2, 8 -> 3 universal failures (rate = 3/12 = 0.25)
C_TOY = np.array([
    [0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1],
    [0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1],
    [0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1],
], dtype=np.uint8)


def test_naive_null():
    # Marginals are all 1/3
    expected_null = (1.0 / 3.0) ** 3
    assert naive_null(C_TOY) == pytest.approx(expected_null)


def test_class_conditional_null():
    # In Class 0 (indices 0..3):
    # Model 0 errors: {0, 2} (2/4 = 0.5)
    # Model 1 errors: {0, 2} (2/4 = 0.5)
    # Model 2 errors: {0, 2} (2/4 = 0.5)
    # Prod in class 0: 0.5^3 = 0.125
    # In Class 1 (indices 4..7):
    # Model 0 errors: {4} (1/4 = 0.25)
    # Model 1 errors: {5} (1/4 = 0.25)
    # Model 2 errors: {6} (1/4 = 0.25)
    # Prod in class 1: 0.25^3 = 1/64 = 0.015625
    # In Class 2 (indices 8..11):
    # Model 0 errors: {8} (1/4 = 0.25)
    # Model 1 errors: {8} (1/4 = 0.25)
    # Model 2 errors: {8} (1/4 = 0.25)
    # Prod in class 2: 0.25^3 = 1/64 = 0.015625
    # Equal class sizes: 1/3 * (0.125 + 0.015625 + 0.015625) = (0.15625) / 3 = 5/96
    expected_cc = (0.125 + 0.015625 + 0.015625) / 3.0
    assert class_conditional_null(C_TOY, LABELS) == pytest.approx(expected_cc)


def test_class_stratified_permutation():
    # Permutations should be repeatable with seed and have correct length
    perms = class_stratified_permutation(C_TOY, LABELS, n_perm=500, seed=42, chunk_size=100)
    assert len(perms) == 500
    # Mean universal failure count under permutation should approximate N * class_conditional_null
    mean_count = float(np.mean(perms))
    expected_mean = 12 * class_conditional_null(C_TOY, LABELS)
    assert mean_count == pytest.approx(expected_mean, abs=0.1)


def test_poisson_binomial_pmf():
    # Equal probabilities p = [0.2, 0.2, 0.2] should match binomial(3, 0.2)
    p = np.array([0.2, 0.2, 0.2])
    pmf = poisson_binomial_pmf(p)
    assert len(pmf) == 4
    assert np.sum(pmf) == pytest.approx(1.0)
    # Binomial PMF:
    # P(0) = 0.8^3 = 0.512
    # P(1) = 3 * 0.2 * 0.8^2 = 0.384
    # P(2) = 3 * 0.2^2 * 0.8 = 0.096
    # P(3) = 0.2^3 = 0.008
    np.testing.assert_allclose(pmf, [0.512, 0.384, 0.096, 0.008])


def test_class_conditional_wrongness_pmf():
    pmf = class_conditional_wrongness_pmf(C_TOY, LABELS)
    assert len(pmf) == 4
    assert np.sum(pmf) == pytest.approx(1.0)
    # Expected universal failure probability (w=3) must match class_conditional_null
    assert pmf[3] == pytest.approx(class_conditional_null(C_TOY, LABELS))


def test_wilson_ci():
    # Known test case: k=0, n=100 -> low should be 0.0, high > 0
    low, high = wilson_ci(0, 100)
    assert low == 0.0
    assert 0.0 < high < 0.05

    # k=50, n=100 -> symmetric around 0.5
    low, high = wilson_ci(50, 100)
    assert (low + high) / 2.0 == pytest.approx(0.5)
    assert low < 0.5 < high


def test_cohen_kappa():
    # Perfect agreement
    a = np.array([1, 0, 1, 1, 0])
    assert cohen_kappa(a, a) == pytest.approx(1.0)

    # Perfectly opposite with balanced marginals (50% ones, 50% zeros)
    a_bal = np.array([1, 1, 0, 0])
    b_bal = np.array([0, 0, 1, 1])
    assert cohen_kappa(a_bal, b_bal) == pytest.approx(-1.0)


def test_universal_failure_rate_and_wrongness_counts():
    assert universal_failure_rate(C_TOY) == pytest.approx(3.0 / 12.0)
    wc = wrongness_counts(C_TOY)
    assert len(wc) == 4
    assert np.sum(wc) == 12
    # w=3 is universal failures: 3
    assert wc[3] == 3


def test_mean_pairwise_kappa():
    k = mean_pairwise_kappa(C_TOY)
    assert -1.0 <= k <= 1.0
    # Subset of 2 models
    k_sub = mean_pairwise_kappa(C_TOY, subset=[0, 1])
    assert k_sub == pytest.approx(cohen_kappa(C_TOY[0], C_TOY[1]))


def test_bootstrap_ci():
    def stat_u(c, _):
        return universal_failure_rate(c)

    est, low, high = bootstrap_ci(stat_u, C_TOY, labels=LABELS, B=100, seed=42)
    assert est == pytest.approx(0.25)
    assert low <= est <= high


def test_class_failure_concentration():
    conc = class_failure_concentration(C_TOY, LABELS)
    assert conc["total_universal_failures"] == 3.0
    assert 0.0 <= conc["gini"] <= 1.0
    assert 0.0 <= conc["normalized_entropy"] <= 1.0
    assert conc["effective_classes"] <= 3.0


def test_bottom_k_classes_and_sweep():
    # Test stable vs inclusive ties
    per_model, inter = bottom_k_classes(C_TOY, LABELS, K=1, ties="stable")
    assert isinstance(inter, set)
    # Class 0 has lowest accuracy for all 3 models (2/4 = 50% vs 75%)
    assert 0 in inter

    sweep = bottom_k_sweep(C_TOY, LABELS, k_list=(1, 2), ties="stable")
    assert 1 in sweep
    assert 2 in sweep
    assert sweep[1]["intersection_size"] >= 1
