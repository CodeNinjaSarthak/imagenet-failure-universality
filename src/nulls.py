"""Statistical null models, resampling procedures, and universality metrics.

Implements the formal null models and statistical procedures for the ImageNet
failure universality audit:
  - Naive independence null
  - Class-conditional independence null
  - Class-stratified permutation null
  - Poisson-binomial failure count distributions (naive and class-conditional mixture)
  - Wilson score confidence intervals (no statsmodels)
  - Percentile bootstrap with optional class stratification
  - Pairwise Cohen's kappa (no scikit-learn)
  - Class failure concentration metrics (Gini, entropy, effective class count)
  - Bottom-K class universality sweeps with tie handling

All array inputs expect standard numpy arrays. Values in correctness matrix C
are in {0, 1} with 1 = correct, 0 = incorrect. Shape is (M, N) for M models
and N samples.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence
import numpy as np
from scipy import stats


def naive_null(C: np.ndarray) -> float:
    """Expected universal-failure rate under naive sample-level independence.

    U_naive = prod_{m=1}^M p_m, where p_m = 1 - mean(C[m, :]).

    Args:
        C: (M, N) array, 1 = correct, 0 = incorrect.

    Returns:
        Scalar probability in [0, 1].
    """
    error_rates = 1.0 - np.mean(C, axis=1)
    return float(np.prod(error_rates))


def class_conditional_null(C: np.ndarray, labels: np.ndarray) -> float:
    """Expected universal-failure rate under class-conditional independence.

    U_class = sum_{c=1}^K (N_c / N) * prod_{m=1}^M p_{m, c}
    where p_{m, c} is model m's error rate on class c, and N_c is the sample
    count of class c.

    Args:
        C: (M, N) array, 1 = correct, 0 = incorrect.
        labels: (N,) integer array of ground-truth class indices.

    Returns:
        Scalar probability in [0, 1].
    """
    M, N = C.shape
    unique_classes, counts = np.unique(labels, return_counts=True)
    num_classes = len(unique_classes)

    # Compute class sum of correct predictions per model: shape (M, num_classes)
    # Map class labels to contiguous indices 0..num_classes-1
    class_map = {cls: idx for idx, cls in enumerate(unique_classes)}
    label_idx = np.array([class_map[lbl] for lbl in labels], dtype=int)

    correct_sum = np.zeros((M, num_classes), dtype=np.float64)
    for m in range(M):
        np.add.at(correct_sum[m], label_idx, C[m])

    # Per-model, per-class error rate: 1.0 - (correct_sum / counts)
    p_mc = 1.0 - (correct_sum / counts[np.newaxis, :])
    # Product across models: shape (num_classes,)
    prod_per_class = np.prod(p_mc, axis=0)

    # Weighted average by class proportions
    weights = counts / N
    return float(np.sum(weights * prod_per_class))


def class_stratified_permutation(
    C: np.ndarray,
    labels: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42,
    chunk_size: int = 1000,
) -> np.ndarray:
    """Simulate universal-failure counts under class-stratified independent permutation.

    Within each class c, each model's error indicators are permuted independently
    across that class's images. For each permutation, the count of universal
    failures (images where all M models fail) is computed.

    Chunked over permutations to keep memory footprint bounded.

    Args:
        C: (M, N) array, 1 = correct, 0 = incorrect.
        labels: (N,) integer array of ground-truth class indices.
        n_perm: Total number of permutation replicates.
        seed: Random seed for reproducibility.
        chunk_size: Number of permutations to process simultaneously.

    Returns:
        (n_perm,) int array of universal-failure counts.
    """
    M, N = C.shape
    rng = np.random.default_rng(seed)
    unique_classes = np.unique(labels)

    # Precompute indices for each class
    class_indices = [np.where(labels == cls)[0] for cls in unique_classes]

    # Pre-extract per-class error vectors (0 = fail, 1 = correct)
    # Errors: E[m, i] = 1 if model m fails on image i, else 0
    E = (C == 0).astype(np.uint8)

    counts_out = np.zeros(n_perm, dtype=np.int32)
    start = 0

    while start < n_perm:
        current_chunk = min(chunk_size, n_perm - start)
        # We accumulate universal failure counts across all classes
        chunk_univ = np.zeros(current_chunk, dtype=np.int32)

        for idxs in class_indices:
            n_c = len(idxs)
            if n_c == 0:
                continue

            # For each model, generate independent random permutations of length n_c
            # Shape for this class: (M, current_chunk, n_c)
            # Efficient permutation: argsort of random uniform noise
            noise = rng.random((M, current_chunk, n_c))
            perm = np.argsort(noise, axis=-1)  # (M, current_chunk, n_c)

            # Gather errors for this class: shape (M, n_c)
            cls_E = E[:, idxs]  # (M, n_c)

            # Apply permutation: cls_E[m, perm[m, chunk, :]]
            # Broadcast cls_E across chunk: shape (M, current_chunk, n_c)
            # Advanced indexing:
            m_idx = np.arange(M)[:, None, None]
            permuted_E = cls_E[m_idx, perm]  # (M, current_chunk, n_c)

            # Universal failure on an image means all M models have error == 1
            # Product over models (or all):
            univ_mask = np.all(permuted_E == 1, axis=0)  # (current_chunk, n_c)
            chunk_univ += np.sum(univ_mask, axis=1)

        counts_out[start : start + current_chunk] = chunk_univ
        start += current_chunk

    return counts_out


def poisson_binomial_pmf(p: np.ndarray) -> np.ndarray:
    """Exact PMF of the Poisson-binomial distribution for failure counts 0..M.

    Given independent Bernoulli success probabilities p_1, ..., p_M,
    computes P(W = w) for w = 0, ..., M via dynamic programming convolution.

    Args:
        p: 1D array of failure probabilities [p_1, ..., p_M], each in [0, 1].

    Returns:
        Array of length M+1 with probabilities P(W = w), summing to 1.0.
    """
    pmf = np.array([1.0], dtype=np.float64)
    for prob in p:
        # Convolve current pmf with [1 - prob, prob]
        prob = float(prob)
        next_pmf = np.zeros(len(pmf) + 1, dtype=np.float64)
        next_pmf[:-1] += pmf * (1.0 - prob)
        next_pmf[1:] += pmf * prob
        pmf = next_pmf
    return pmf


def class_conditional_wrongness_pmf(C: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Expected wrongness histogram under the class-conditional Poisson-binomial mixture.

    For each class c, models fail with rates p_{m, c}. The failure count distribution
    for that class is Poisson-binomial(p_{1,c}, ..., p_{M,c}). The overall expected
    distribution is the mixture over classes weighted by N_c / N.

    Args:
        C: (M, N) array, 1 = correct, 0 = incorrect.
        labels: (N,) integer array of class labels.

    Returns:
        Length M+1 float array of expected failure count probabilities (sums to 1.0).
    """
    M, N = C.shape
    unique_classes, counts = np.unique(labels, return_counts=True)
    mixture_pmf = np.zeros(M + 1, dtype=np.float64)

    for cls, count in zip(unique_classes, counts):
        mask = (labels == cls)
        cls_C = C[:, mask]
        # Per-model error rate in class c
        cls_p = 1.0 - np.mean(cls_C, axis=1)
        cls_pmf = poisson_binomial_pmf(cls_p)
        mixture_pmf += (count / N) * cls_pmf

    return mixture_pmf


def wilson_ci(k: int | float, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion.

    Self-contained implementation (no statsmodels or scipy.stats dependency required,
    using standard normal critical value z = stats.norm.ppf(1 - alpha/2)).

    Args:
        k: Number of successes / positive events (or float count).
        n: Total number of trials.
        alpha: Significance level (default 0.05 for 95% CI).

    Returns:
        (low, high) confidence bounds in [0, 1].
    """
    if n <= 0:
        return (0.0, 0.0)

    p_hat = float(k) / float(n)
    z = stats.norm.ppf(1.0 - alpha / 2.0)
    z2 = z * z

    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    margin = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n)))

    low = 0.0 if k <= 0 else max(0.0, center - margin)
    high = 1.0 if k >= n else min(1.0, center + margin)
    return (float(low), float(high))


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa between two binary vectors (no scikit-learn dependency).

    kappa = (p_o - p_e) / (1 - p_e) where p_o is observed agreement and
    p_e is expected chance agreement under marginals.

    Args:
        a: 1D array of binary values {0, 1}.
        b: 1D array of binary values {0, 1}.

    Returns:
        Scalar kappa value in [-1, 1]. Returns 1.0 if identical, 0.0 if p_e == 1.
    """
    assert len(a) == len(b), "Arrays must be of equal length."
    p_o = np.mean(a == b)
    pa1 = np.mean(a == 1)
    pb1 = np.mean(b == 1)
    p_e = (pa1 * pb1) + ((1.0 - pa1) * (1.0 - pb1))

    if p_e >= 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return float((p_o - p_e) / (1.0 - p_e))


def universal_failure_rate(C: np.ndarray) -> float:
    """Observed universal-failure rate: fraction of samples failed by all models."""
    return float(np.mean(np.all(C == 0, axis=0)))


def wrongness_counts(C: np.ndarray) -> np.ndarray:
    """Count of samples failed by exactly w models, for w = 0..M."""
    M, N = C.shape
    wrongness = M - np.sum(C, axis=0)
    return np.bincount(wrongness.astype(int), minlength=M + 1)


def mean_pairwise_kappa(C: np.ndarray, subset: Sequence[int] | None = None) -> float:
    """Mean pairwise Cohen's kappa across models in subset (or all models).

    Args:
        C: (M, N) correctness matrix.
        subset: Optional sequence of model row indices.

    Returns:
        Mean off-diagonal Cohen's kappa.
    """
    if subset is not None:
        C_sub = C[subset]
    else:
        C_sub = C

    M = C_sub.shape[0]
    if M < 2:
        return 1.0

    kappas = []
    for i in range(M):
        for j in range(i + 1, M):
            kappas.append(cohen_kappa(C_sub[i], C_sub[j]))

    return float(np.mean(kappas))


def bootstrap_ci(
    stat_fn: Callable[[np.ndarray, np.ndarray | None], float],
    C: np.ndarray,
    labels: np.ndarray | None = None,
    B: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Percentile bootstrap confidence interval with optional class stratification.

    Resamples image indices (columns of C). If labels is provided, resampling is
    stratified within each class (resampling N_c samples with replacement from class c).

    Args:
        stat_fn: Callable taking (C_resampled, labels_resampled) -> float.
        C: (M, N) array.
        labels: Optional (N,) class labels array for stratified resampling.
        B: Number of bootstrap replicates.
        seed: Random seed.
        alpha: Significance level (default 0.05 for 95% CI).

    Returns:
        (stat_point, ci_low, ci_high)
    """
    M, N = C.shape
    rng = np.random.default_rng(seed)
    stat_point = float(stat_fn(C, labels))

    boot_stats = np.empty(B, dtype=np.float64)

    if labels is not None:
        unique_classes = np.unique(labels)
        class_idxs = [np.where(labels == cls)[0] for cls in unique_classes]

        for b in range(B):
            resampled_pieces = []
            for idxs in class_idxs:
                sample = rng.choice(idxs, size=len(idxs), replace=True)
                resampled_pieces.append(sample)
            resampled_idx = np.concatenate(resampled_pieces)
            C_b = C[:, resampled_idx]
            labels_b = labels[resampled_idx]
            boot_stats[b] = stat_fn(C_b, labels_b)
    else:
        for b in range(B):
            idx = rng.choice(N, size=N, replace=True)
            C_b = C[:, idx]
            boot_stats[b] = stat_fn(C_b, None)

    q_low = 100.0 * (alpha / 2.0)
    q_high = 100.0 * (1.0 - alpha / 2.0)
    ci_low = float(np.percentile(boot_stats, q_low))
    ci_high = float(np.percentile(boot_stats, q_high))

    return (stat_point, ci_low, ci_high)


def class_failure_concentration(C: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Concentration of universal failures across classes.

    Computes:
      - gini: Gini coefficient of per-class universal failure counts
      - normalized_entropy: Shannon entropy normalized by ln(num_classes) in [0, 1]
      - entropy: raw Shannon entropy in nats
      - effective_classes: exp(raw entropy), effective number of failing classes
      - top20_class_share: fraction of universal failures in the top-20 most failed classes

    Args:
        C: (M, N) array.
        labels: (N,) class indices.

    Returns:
        Dict of concentration statistics.
    """
    M, N = C.shape
    univ_mask = np.all(C == 0, axis=0)
    total_univ = int(np.sum(univ_mask))

    unique_classes = np.unique(labels)
    num_classes = len(unique_classes)

    if total_univ == 0:
        return {
            "total_universal_failures": 0.0,
            "gini": 0.0,
            "normalized_entropy": 1.0,
            "entropy": float(np.log(num_classes)),
            "effective_classes": float(num_classes),
            "top20_class_share": 0.0,
        }

    # Universal failures per class
    univ_labels = labels[univ_mask]
    class_map = {cls: idx for idx, cls in enumerate(unique_classes)}
    mapped_univ = np.array([class_map[l] for l in univ_labels], dtype=int)
    counts = np.bincount(mapped_univ, minlength=num_classes)

    # Gini coefficient
    sorted_counts = np.sort(counts)
    n = len(sorted_counts)
    index = np.arange(1, n + 1)
    sum_counts = np.sum(sorted_counts)
    gini = float((2 * np.sum(index * sorted_counts)) / (n * sum_counts) - (n + 1) / n)

    # Normalized Shannon entropy
    shares = counts / sum_counts
    pos_shares = shares[shares > 0]
    raw_entropy = float(-np.sum(pos_shares * np.log(pos_shares)))
    max_entropy = float(np.log(num_classes))
    norm_entropy = float(raw_entropy / max_entropy) if max_entropy > 0 else 1.0

    # Effective number of classes
    effective_classes = float(np.exp(raw_entropy))

    # Top-20 class share
    top20_share = float(np.sum(sorted_counts[-20:]) / sum_counts)

    return {
        "total_universal_failures": float(total_univ),
        "gini": gini,
        "normalized_entropy": norm_entropy,
        "entropy": raw_entropy,
        "effective_classes": effective_classes,
        "top20_class_share": top20_share,
    }


def bottom_k_classes(
    C: np.ndarray,
    labels: np.ndarray,
    K: int,
    ties: str = "stable",
) -> tuple[dict[int, set[int]], set[int]]:
    """Compute per-model bottom-K classes and universal intersection set.

    Args:
        C: (M, N) correctness matrix.
        labels: (N,) class labels.
        K: Number of lowest-accuracy classes to select.
        ties: 'stable' breaks ties by class index order (argsort default);
              'inclusive' includes all classes with accuracy <= threshold at rank K.

    Returns:
        (per_model_bottom_k_dict, universal_intersection_set)
    """
    M, N = C.shape
    unique_classes, counts = np.unique(labels, return_counts=True)
    num_classes = len(unique_classes)
    class_map = {cls: idx for idx, cls in enumerate(unique_classes)}
    label_idx = np.array([class_map[lbl] for lbl in labels], dtype=int)

    # Compute accuracy per class per model: shape (M, num_classes)
    correct_sums = np.zeros((M, num_classes), dtype=np.float64)
    for m in range(M):
        np.add.at(correct_sums[m], label_idx, C[m])
    accs = correct_sums / counts[np.newaxis, :]

    per_model_sets: dict[int, set[int]] = {}

    for m in range(M):
        model_acc = accs[m]
        if ties == "stable":
            sorted_cls_indices = np.argsort(model_acc, kind="stable")[:K]
            selected_classes = {unique_classes[idx] for idx in sorted_cls_indices}
        elif ties == "inclusive":
            sorted_accs = np.sort(model_acc)
            threshold = sorted_accs[min(K - 1, num_classes - 1)]
            selected_idx = np.where(model_acc <= threshold)[0]
            selected_classes = {unique_classes[idx] for idx in selected_idx}
        else:
            raise ValueError(f"Unknown ties option: {ties}. Choose 'stable' or 'inclusive'.")
        per_model_sets[m] = selected_classes

    universal_intersection = set.intersection(*per_model_sets.values())
    return per_model_sets, universal_intersection


def bottom_k_sweep(
    C: np.ndarray,
    labels: np.ndarray,
    k_list: tuple[int, ...] = (10, 25, 50, 100),
    ties: str = "stable",
) -> dict[int, dict]:
    """Run bottom-K class universality sweep across multiple K values.

    Returns dict mapping K -> {'intersection_size': int, 'classes': list[int], 'mean_set_size': float}.
    """
    results = {}
    for k in k_list:
        per_model_sets, intersection = bottom_k_classes(C, labels, k, ties=ties)
        mean_size = float(np.mean([len(s) for s in per_model_sets.values()]))
        results[k] = {
            "intersection_size": len(intersection),
            "classes": sorted(list(intersection)),
            "mean_set_size": mean_size,
        }
    return results
