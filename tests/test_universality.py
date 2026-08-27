"""Unit tests for src/universality.py, using small hand-verified matrices.

Run with: pytest tests/test_universality.py
"""

import numpy as np
import pytest

from src.universality import (
    class_universality,
    enrichment_ratio,
    independence_null,
    marginal_error_rates,
    pairwise_kappa,
    universal_failure_rate,
    wrongness_distribution,
)

# Same toy matrix as examples/quickstart.py: 3 models, 10 samples.
# Per-sample wrongness (hand-computed): [1, 1, 3, 0, 0, 1, 1, 1, 0, 3]
CORRECTNESS = np.array([
    [1, 1, 0, 1, 1, 0, 1, 1, 1, 0],
    [1, 0, 0, 1, 1, 1, 1, 0, 1, 0],
    [0, 1, 0, 1, 1, 1, 0, 1, 1, 0],
])


def test_universal_failure_rate():
    assert universal_failure_rate(CORRECTNESS) == pytest.approx(0.2)


def test_universal_failure_rate_no_universal_failures():
    all_correct = np.ones((4, 20))
    assert universal_failure_rate(all_correct) == 0.0


def test_universal_failure_rate_all_universal():
    all_wrong = np.zeros((4, 20))
    assert universal_failure_rate(all_wrong) == 1.0


def test_wrongness_distribution_matches_hand_computed_histogram():
    wd = wrongness_distribution(CORRECTNESS)
    assert wd.tolist() == [3, 5, 0, 2]


def test_wrongness_distribution_sums_to_n():
    wd = wrongness_distribution(CORRECTNESS)
    assert wd.sum() == CORRECTNESS.shape[1]


def test_marginal_error_rates():
    rates = marginal_error_rates(CORRECTNESS)
    np.testing.assert_allclose(rates, [0.3, 0.4, 0.4])


def test_independence_null_known_rates():
    assert independence_null(np.array([0.5, 0.5])) == pytest.approx(0.25)
    assert independence_null(np.array([0.3, 0.4, 0.4])) == pytest.approx(0.048)


def test_independence_null_zero_rate_gives_zero():
    assert independence_null(np.array([0.0, 0.5, 0.5])) == 0.0


def test_enrichment_ratio_matches_u_over_uind():
    observed = 0.2
    null = 0.048
    assert enrichment_ratio(observed, null) == pytest.approx(observed / null)


def test_enrichment_ratio_inf_when_null_is_zero():
    assert enrichment_ratio(0.2, 0.0) == float("inf")


def test_pairwise_kappa_symmetric_with_unit_diagonal():
    kappa = pairwise_kappa(CORRECTNESS)
    assert kappa.shape == (3, 3)
    np.testing.assert_allclose(np.diag(kappa), 1.0)
    np.testing.assert_allclose(kappa, kappa.T)


def test_pairwise_kappa_perfect_agreement():
    # Two identical models should have kappa == 1.0 off-diagonal too.
    same = np.array([[1, 0, 1, 1, 0], [1, 0, 1, 1, 0]])
    kappa = pairwise_kappa(same)
    assert kappa[0, 1] == pytest.approx(1.0)


def test_class_universality_toy_intersection():
    # Model A's bottom-2: classes {0, 3}. Model B's bottom-2: classes {3, 4}.
    acc_a = np.array([0.10, 0.90, 0.80, 0.20, 0.95])
    acc_b = np.array([0.85, 0.90, 0.70, 0.05, 0.15])
    assert class_universality([acc_a, acc_b], k=2) == {3}


def test_class_universality_no_overlap():
    acc_a = np.array([0.10, 0.20, 0.90, 0.95])
    acc_b = np.array([0.90, 0.95, 0.10, 0.20])
    # Model A's bottom-1: {0}. Model B's bottom-1: {2}. No overlap.
    assert class_universality([acc_a, acc_b], k=1) == set()
