#!/usr/bin/env python3

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIG
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "parsed.npz"

OUT_DATA = ROOT / "data" / "pairwise_high_order"
OUT_FIG = ROOT / "figures"

OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)

N_IMAGES = 50_000
N_MODELS = 12

# Number of Monte Carlo permutation trials.
N_PERMUTATIONS = 10_000

RNG_SEED = 20260809


# ============================================================
# LOAD CLEAN IMAGENET CORRECTNESS
# ============================================================

print("=" * 80)
print("IMAGENET INDEPENDENCE NULL VALIDATION")
print("=" * 80)

npz = np.load(DATA_FILE, allow_pickle=False)

keys = sorted(
    k for k in npz.files
    if k.startswith("psc__")
    and npz[k].shape == (N_IMAGES,)
    and npz[k].dtype == np.uint8
)

if len(keys) != N_MODELS:
    raise RuntimeError(
        f"Expected {N_MODELS} clean ImageNet correctness vectors, "
        f"found {len(keys)}:\n{keys}"
    )

model_names = [k.replace("psc__", "") for k in keys]

# 1 = correct, 0 = incorrect
correct = np.stack(
    [npz[k] for k in keys],
    axis=0
).astype(bool)

# 1 = error, 0 = correct
errors = ~correct

print("\nModels:")
for i, name in enumerate(model_names):
    print(
        f"{i:2d}  {name:25s} "
        f"accuracy={correct[i].mean()*100:.3f}% "
        f"error={errors[i].mean()*100:.3f}%"
    )


# ============================================================
# OBSERVED UNIVERSAL FAILURE
# ============================================================

observed_universal_mask = errors.all(axis=0)

observed_count = int(observed_universal_mask.sum())
observed_rate = observed_count / N_IMAGES


# ============================================================
# ANALYTIC INDEPENDENCE NULL
# ============================================================

error_rates = errors.mean(axis=1)

# Under independent errors:
#
# P(all M models fail)
# = product_m p_m

analytic_null_rate = float(np.prod(error_rates))

analytic_expected_count = N_IMAGES * analytic_null_rate

analytic_enrichment = (
    observed_rate / analytic_null_rate
    if analytic_null_rate > 0
    else np.inf
)

absolute_excess = observed_rate - analytic_null_rate


print()
print("=" * 80)
print("ANALYTIC INDEPENDENCE NULL")
print("=" * 80)

print(f"Observed universal failures : {observed_count:,}")
print(f"Observed universal rate     : {observed_rate:.12f}")
print(f"                            : {observed_rate*100:.6f}%")

print()
print(f"Independent null rate       : {analytic_null_rate:.12e}")
print(f"Expected null count         : {analytic_expected_count:.12e}")

print()
print(f"Absolute excess             : {absolute_excess:.12f}")
print(f"                            : {absolute_excess*100:.6f} percentage points")

print()
print(f"Enrichment                  : {analytic_enrichment:.6e}")


# ============================================================
# PER-MODEL ERROR TABLE
# ============================================================

model_df = pd.DataFrame({
    "model": model_names,
    "accuracy": correct.mean(axis=1),
    "error_rate": error_rates,
})

model_df.to_csv(
    OUT_DATA / "imagenet_model_error_rates_for_null.csv",
    index=False
)


# ============================================================
# MONTE CARLO PERMUTATION NULL
# ============================================================
#
# For each model:
#   - preserve exactly its observed number of errors
#   - randomly permute which images contain those errors
#
# This destroys image-level alignment while preserving each
# model's empirical marginal error rate exactly.
#
# We calculate the number of images on which ALL models fail.
#
# NOTE:
# The loop is intentionally straightforward and reproducible.
# 10,000 x 50,000 boolean operations is feasible on a local
# machine, but we process the trials in batches.
# ============================================================

print()
print("=" * 80)
print("MONTE CARLO PERMUTATION NULL")
print("=" * 80)

print(f"Permutations: {N_PERMUTATIONS:,}")
print(f"Images:       {N_IMAGES:,}")
print(f"Models:       {N_MODELS}")

# We only need the number of errors per model.
error_counts = errors.sum(axis=1).astype(int)

print("\nObserved error counts:")
for name, count in zip(model_names, error_counts):
    print(f"  {name:25s}: {count:,}")


# ------------------------------------------------------------
# Efficient permutation strategy
# ------------------------------------------------------------
#
# Rather than constructing 12 full shuffled arrays for every
# iteration using np.random.permutation, we sample the exact
# number of error positions for each model.
#
# Because the null is exchangeable over images, selecting
# error positions uniformly without replacement is equivalent
# to randomly permuting each model's error vector.
# ------------------------------------------------------------

rng = np.random.default_rng(RNG_SEED)

permutation_counts = np.zeros(
    N_PERMUTATIONS,
    dtype=np.int32
)

# Batch size controls memory.
BATCH_SIZE = 100

for start in range(0, N_PERMUTATIONS, BATCH_SIZE):

    end = min(
        start + BATCH_SIZE,
        N_PERMUTATIONS
    )

    batch_n = end - start

    # batch_all_fail[b, i] indicates whether image i is a
    # universal failure in permutation b.
    batch_all_fail = np.ones(
        (batch_n, N_IMAGES),
        dtype=bool
    )

    for m in range(N_MODELS):

        k = error_counts[m]

        # For each permutation in this batch, sample k unique
        # image indices to receive errors.
        #
        # We generate a random matrix and use argpartition.
        # This avoids Python-level sampling loops.
        random_scores = rng.random(
            (batch_n, N_IMAGES)
        )

        indices = np.argpartition(
            random_scores,
            kth=k - 1,
            axis=1
        )[:, :k]

        # Convert selected indices into boolean masks.
        model_mask = np.zeros(
            (batch_n, N_IMAGES),
            dtype=bool
        )

        rows = np.arange(batch_n)[:, None]

        model_mask[rows, indices] = True

        batch_all_fail &= model_mask

        del random_scores
        del indices
        del model_mask

    permutation_counts[start:end] = (
        batch_all_fail.sum(axis=1)
    )

    del batch_all_fail

    if end % 500 == 0 or end == N_PERMUTATIONS:
        print(
            f"  completed {end:,}/{N_PERMUTATIONS:,}"
        )


# ============================================================
# PERMUTATION SUMMARY
# ============================================================

permutation_rates = (
    permutation_counts / N_IMAGES
)

perm_mean_count = permutation_counts.mean()
perm_std_count = permutation_counts.std(ddof=1)

perm_mean_rate = permutation_rates.mean()
perm_std_rate = permutation_rates.std(ddof=1)

perm_q025_count = np.quantile(
    permutation_counts,
    0.025
)

perm_q975_count = np.quantile(
    permutation_counts,
    0.975
)

perm_q025_rate = np.quantile(
    permutation_rates,
    0.025
)

perm_q975_rate = np.quantile(
    permutation_rates,
    0.975
)


print()
print("=" * 80)
print("PERMUTATION NULL SUMMARY")
print("=" * 80)

print(
    f"Permutation mean count     : "
    f"{perm_mean_count:.8f}"
)

print(
    f"Permutation SD count       : "
    f"{perm_std_count:.8f}"
)

print(
    f"Permutation 95% interval   : "
    f"[{perm_q025_count:.8f}, {perm_q975_count:.8f}]"
)

print()

print(
    f"Permutation mean rate      : "
    f"{perm_mean_rate:.12e}"
)

print(
    f"Permutation SD rate        : "
    f"{perm_std_rate:.12e}"
)

print(
    f"Permutation 95% interval   : "
    f"[{perm_q025_rate:.12e}, "
    f"{perm_q975_rate:.12e}]"
)

print()
print(
    f"Analytic expected count    : "
    f"{analytic_expected_count:.8f}"
)

print(
    f"Difference (perm - analytic): "
    f"{perm_mean_count - analytic_expected_count:.8f}"
)


# ============================================================
# EMPIRICAL P-VALUE
# ============================================================
#
# Since the observed universal count is enormously larger than
# the permutation null, the ordinary Monte Carlo p-value will
# almost certainly be <= 1/(N_PERMUTATIONS+1).
#
# We report this conservatively rather than printing p=0.
# ============================================================

n_perm_at_least_observed = int(
    np.sum(
        permutation_counts >= observed_count
    )
)

empirical_p = (
    (n_perm_at_least_observed + 1)
    / (N_PERMUTATIONS + 1)
)

print()
print("=" * 80)
print("EMPIRICAL TEST")
print("=" * 80)

print(
    "Permutation trials >= observed: "
    f"{n_perm_at_least_observed}"
)

print(
    f"Monte Carlo p-value: {empirical_p:.6e}"
)


# ============================================================
# NULL COMPARISON TABLE
# ============================================================

summary_df = pd.DataFrame([{
    "observed_count": observed_count,
    "observed_rate": observed_rate,

    "analytic_null_rate": analytic_null_rate,
    "analytic_expected_count": analytic_expected_count,

    "permutation_mean_rate": perm_mean_rate,
    "permutation_mean_count": perm_mean_count,

    "permutation_std_rate": perm_std_rate,
    "permutation_std_count": perm_std_count,

    "permutation_q025_rate": perm_q025_rate,
    "permutation_q975_rate": perm_q975_rate,

    "permutation_q025_count": perm_q025_count,
    "permutation_q975_count": perm_q975_count,

    "absolute_excess_rate":
        absolute_excess,

    "analytic_enrichment":
        analytic_enrichment,

    "permutation_trials_at_least_observed":
        n_perm_at_least_observed,

    "monte_carlo_p_value":
        empirical_p,

    "n_models": N_MODELS,
    "n_images": N_IMAGES,
    "n_permutations": N_PERMUTATIONS,
}])

summary_df.to_csv(
    OUT_DATA / "imagenet_independence_null_summary.csv",
    index=False
)


# ============================================================
# SAVE RAW PERMUTATION RESULTS
# ============================================================

permutation_df = pd.DataFrame({
    "permutation": np.arange(
        1,
        N_PERMUTATIONS + 1
    ),
    "universal_failure_count":
        permutation_counts,
    "universal_failure_rate":
        permutation_rates,
})

permutation_df.to_csv(
    OUT_DATA / "imagenet_permutation_null.csv",
    index=False
)


# ============================================================
# FIGURE: OBSERVED VS NULL
# ============================================================

fig, ax = plt.subplots(figsize=(7, 5))

ax.hist(
    permutation_counts,
    bins=30,
)

ax.axvline(
    observed_count,
    linestyle="--",
    linewidth=2,
    label=f"Observed = {observed_count:,}"
)

ax.axvline(
    analytic_expected_count,
    linestyle=":",
    linewidth=2,
    label=(
        "Analytic null = "
        f"{analytic_expected_count:.6f}"
    )
)

ax.set_xlabel(
    "Number of universal failures"
)

ax.set_ylabel(
    "Permutation count"
)

ax.set_title(
    "ImageNet Universal Failures: "
    "Observed vs Independence Null"
)

ax.legend()

plt.tight_layout()

fig.savefig(
    OUT_FIG / "imagenet_observed_vs_independence_null.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# LOG-SCALE VISUALIZATION
# ============================================================
#
# Useful because the observed value is many orders of magnitude
# away from the null.
# ============================================================

fig, ax = plt.subplots(figsize=(7, 5))

ax.hist(
    permutation_counts + 1e-6,
    bins=30,
)

ax.axvline(
    observed_count,
    linestyle="--",
    linewidth=2,
    label=f"Observed = {observed_count:,}"
)

ax.axvline(
    analytic_expected_count + 1e-6,
    linestyle=":",
    linewidth=2,
    label=(
        "Analytic null = "
        f"{analytic_expected_count:.6f}"
    )
)

ax.set_xscale("log")

ax.set_xlabel(
    "Universal-failure count (log scale)"
)

ax.set_ylabel(
    "Permutation count"
)

ax.set_title(
    "ImageNet Independence Null (Log Scale)"
)

ax.legend()

plt.tight_layout()

fig.savefig(
    OUT_FIG / "imagenet_independence_null_logscale.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FINAL CHECKS
# ============================================================

print()
print("=" * 80)
print("SANITY CHECKS")
print("=" * 80)

print(
    "Observed universal rate: "
    f"{observed_rate:.12f}"
)

print(
    "Analytic null rate:      "
    f"{analytic_null_rate:.12e}"
)

print(
    "Permutation mean rate:   "
    f"{perm_mean_rate:.12e}"
)

relative_difference = (
    abs(
        perm_mean_rate -
        analytic_null_rate
    )
    / analytic_null_rate
    if analytic_null_rate > 0
    else np.nan
)

print(
    "Relative difference between "
    "permutation and analytic null: "
    f"{relative_difference:.3%}"
)

print()
print("Outputs written to:")
print(OUT_DATA)
print(OUT_FIG)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
