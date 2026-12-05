"""Cross-model failure universality metrics.

Implements the metrics defined in Sec. 3 of the paper: universal-failure
rate, wrongness distribution, pairwise error consistency, class-level
universality, and the independence null. All functions operate on a
correctness matrix of shape (M, N): M models, N samples, values in {0, 1}
(1 = correct, 0 = incorrect). No model weights or retraining required —
every function here takes plain numpy arrays.

See examples/quickstart.py for a runnable synthetic example, and
README.md's "Universality Toolkit" section for a metric-to-equation
mapping and instructions for reproducing the paper's own numbers from
data/correctness_matrix_v2.npy.
"""

from __future__ import annotations

import numpy as np


def wrongness_distribution(correctness_matrix: np.ndarray) -> np.ndarray:
    """Histogram of how many models fail on each sample.

    Args:
        correctness_matrix: (M, N) array-like, 1 = correct, 0 = incorrect.
            Any integer/bool/float dtype is accepted as long as values are
            in {0, 1}.

    Returns:
        Array of length M+1 where index w gives the count of samples
        failed by exactly w models. Always sums to N.

    Edge cases:
        M=1 returns a length-2 histogram (samples correct / incorrect).
        An all-ones or all-zeros correctness_matrix is valid input.
    """
    M, N = correctness_matrix.shape
    wrongness = M - correctness_matrix.sum(axis=0)  # eq. 6
    return np.bincount(wrongness.astype(int), minlength=M + 1)


def universal_failure_rate(correctness_matrix: np.ndarray) -> float:
    """Fraction of samples misclassified by every model (eq. 5, 7).

    Args:
        correctness_matrix: (M, N) array-like, 1 = correct, 0 = incorrect.

    Returns:
        Float in [0, 1]. 0.0 if no sample fails all M models (including
        the degenerate M=0 case, which returns 0.0 rather than raising).
    """
    M, N = correctness_matrix.shape
    wrongness = M - correctness_matrix.sum(axis=0)
    return float(np.mean(wrongness == M))


def marginal_error_rates(correctness_matrix: np.ndarray) -> np.ndarray:
    """Per-model marginal error rate p_m (eq. 10).

    Args:
        correctness_matrix: (M, N) array-like, 1 = correct, 0 = incorrect.

    Returns:
        Length-M float array, p_m = 1 - mean(C[m, :]), each in [0, 1].
    """
    return 1.0 - correctness_matrix.mean(axis=1)


def independence_null(error_rates: np.ndarray) -> float:
    """Expected universal-failure rate under independence (eq. 11).

    Args:
        error_rates: Length-M array of per-model marginal error rates
            (e.g. from marginal_error_rates()), each in [0, 1].

    Returns:
        Product of all error rates: U_ind = prod_m p_m.

    Note:
        For large M with realistic (non-tiny) error rates, this product
        can underflow to exactly 0.0 in float64 — e.g. 40 models at
        p_m~0.2 gives ~1e-28, still representable, but M in the hundreds
        with typical error rates will hit the float64 underflow floor
        (~1e-308) and silently return 0.0 rather than raising. If you
        extend this to much larger model suites, compute in log-space
        (sum of log(p_m)) instead of taking the raw product.
    """
    return float(np.prod(error_rates))


def enrichment_ratio(observed: float, null: float) -> float:
    """Observed / independence-null ratio (eq. 12).

    Args:
        observed: Observed universal-failure rate, e.g. from
            universal_failure_rate().
        null: Independence-null rate, e.g. from independence_null().

    Returns:
        observed / null, or float('inf') if null == 0.0 (which can
        happen either because no independence-null failure is expected
        at all, or because of the float64 underflow described in
        independence_null()'s docstring).
    """
    return observed / null if null > 0 else float("inf")


def pairwise_kappa(correctness_matrix: np.ndarray) -> np.ndarray:
    """Cohen's kappa between every pair of models' correctness indicators.

    Args:
        correctness_matrix: (M, N) array-like, 1 = correct, 0 = incorrect.

    Returns:
        (M, M) symmetric float array; diagonal is 1.0. kappa[i, j] is
        Cohen's kappa between model i's and model j's binary correctness
        vectors: kappa = (po - pe) / (1 - pe), where po is observed
        agreement and pe is expected agreement under each model's
        marginal correct-rate. kappa[i, j] = 0.0 in the degenerate case
        pe == 1 (both models always agree by construction, e.g. both
        always correct or always wrong).

    Note:
        This is an unvectorized O(M^2) double loop over model pairs
        (with O(N) work inside each iteration). Fine for M in the
        typical 12-20 range used in the paper; not optimized for much
        larger model suites, where a vectorized pairwise implementation
        would be worth writing instead.
    """
    M = correctness_matrix.shape[0]
    kappa = np.eye(M)
    for i in range(M):
        for j in range(i + 1, M):
            a, b = correctness_matrix[i], correctness_matrix[j]
            po = np.mean(a == b)
            pa1, pb1 = a.mean(), b.mean()
            pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
            k = (po - pe) / (1 - pe) if pe < 1 else 0.0
            kappa[i, j] = kappa[j, i] = k
    return kappa


def class_bottom_k(per_class_accuracy: np.ndarray, k: int = 50) -> set[int]:
    """Indices of the K lowest-accuracy classes for one model (eq. 9, B_m^(K)).

    Args:
        per_class_accuracy: Length-C float array of per-class accuracy
            for one model, indexed by class id.
        k: Number of lowest-accuracy classes to select. Must be <= C.

    Returns:
        Set of k class indices with the lowest accuracy. Ties are broken
        by argsort's default (stable) order, i.e. by ascending class
        index among tied accuracy values.
    """
    return set(np.argsort(per_class_accuracy)[:k].tolist())


def class_universality(per_model_class_accuracy: list[np.ndarray], k: int = 50) -> set[int]:
    """Intersection of bottom-K classes across all models (eq. 9, B_univ^(K)).

    Args:
        per_model_class_accuracy: List of M length-C per-class accuracy
            arrays, one per model (all over the same C classes).
        k: Bottom-K size passed to class_bottom_k() for each model.

    Returns:
        Set of class indices present in every model's bottom-K set.
        Empty set if no class is universally hard, or if
        per_model_class_accuracy is empty (raises ValueError in that
        case instead, since set.intersection() needs at least one set).
    """
    bottom_sets = [class_bottom_k(acc, k) for acc in per_model_class_accuracy]
    return set.intersection(*bottom_sets)
