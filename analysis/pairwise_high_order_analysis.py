#!/usr/bin/env python3

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ============================================================
# CONFIG
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "parsed.npz"
OUT_DATA = ROOT / "data" / "pairwise_high_order"
OUT_FIG = ROOT / "figures"

OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(20260809)

N_MODELS_EXPECTED = 12
N_IMAGES_EXPECTED = 50000

# Number of random subsets for each subset size.
N_SUBSETS_PER_SIZE = 1000


# ============================================================
# HELPERS
# ============================================================

def is_binary_array(a):
    """Check whether an array is effectively binary."""
    if not np.issubdtype(a.dtype, np.number):
        return False

    if a.size == 0:
        return False

    # Sample for very large arrays.
    if a.size > 2_000_000:
        flat = a.reshape(-1)
        idx = np.linspace(0, len(flat) - 1, 10000).astype(int)
        vals = np.unique(flat[idx])
    else:
        vals = np.unique(a)

    return np.all(np.isin(vals, [0, 1]))


def find_error_matrix(npz):
    """
    Find a likely 12 x 50000 binary correctness/error matrix.

    We print all candidates and then select the best match.
    """

    candidates = []

    print("=" * 80)
    print("NPZ CONTENTS")
    print("=" * 80)

    for key in npz.files:
        a = npz[key]

        print(
            f"{key:35s} "
            f"shape={str(a.shape):18s} "
            f"dtype={str(a.dtype):10s} "
            f"binary={is_binary_array(a)}"
        )

        # Exact expected shape.
        if a.ndim == 2:
            shape = tuple(a.shape)

            if shape == (N_MODELS_EXPECTED, N_IMAGES_EXPECTED):
                candidates.append((key, a, "exact"))

            elif shape == (N_IMAGES_EXPECTED, N_MODELS_EXPECTED):
                candidates.append((key, a.T, "transposed"))

    if not candidates:
        raise RuntimeError(
            "\nCould not automatically find a 12 x 50,000 array.\n"
            "Inspect the printed NPZ contents and set MATRIX_KEY manually."
        )

    # Prefer exact orientation.
    exact = [x for x in candidates if x[2] == "exact"]

    if exact:
        key, matrix, orientation = exact[0]
    else:
        key, matrix, orientation = candidates[0]

    if not is_binary_array(matrix):
        raise RuntimeError(
            f"Candidate '{key}' has the right shape but is not binary."
        )

    print()
    print("Selected matrix:")
    print("  key:", key)
    print("  original/normalized orientation:", orientation)
    print("  final shape:", matrix.shape)

    return matrix.astype(np.uint8), key


def normalize_to_error_matrix(matrix):
    """
    Determine whether the binary matrix is correctness or error.

    We cannot know from values alone, so use the key name where possible.
    If the key contains 'correct', assume 1=correct and convert.
    If it contains 'error', 'wrong', or 'failure', assume 1=error.
    Otherwise, use the mean: because ImageNet models are generally
    substantially more correct than incorrect, a matrix with mean > 0.5
    is probably correctness.
    """

    return matrix


# ============================================================
# LOAD DATA
# ============================================================

print()
print("=" * 80)
print("LOADING IMAGENET CORRECTNESS MATRIX")
print("=" * 80)

if not DATA_FILE.exists():
    raise FileNotFoundError(DATA_FILE)

npz = np.load(DATA_FILE, allow_pickle=False)

# parsed.npz stores the clean ImageNet correctness vector
# separately for each model under psc__<model_name>.
psc_keys = sorted(
    key for key in npz.files
    if key.startswith("psc__")
    and npz[key].ndim == 1
    and npz[key].shape[0] == N_IMAGES_EXPECTED
    and npz[key].dtype == np.uint8
)

print(f"Found {len(psc_keys)} clean ImageNet correctness vectors:")

for key in psc_keys:
    a = npz[key]
    print(
        f"  {key:35s} "
        f"shape={a.shape} "
        f"mean={a.mean():.6f} "
        f"unique={np.unique(a)}"
    )

if len(psc_keys) != N_MODELS_EXPECTED:
    raise RuntimeError(
        f"Expected {N_MODELS_EXPECTED} psc vectors, "
        f"found {len(psc_keys)}."
    )

# Stack into:
#   correctness.shape = (12, 50000)
#
# psc means 1=correct, 0=incorrect.
correctness = np.stack(
    [npz[key] for key in psc_keys],
    axis=0
).astype(np.uint8)

errors = 1 - correctness

M, N = errors.shape

print()
print("Constructed matrices:")
print("  correctness shape:", correctness.shape)
print("  errors shape:", errors.shape)

print()
print("Model error rates:")

for key, error_rate in zip(psc_keys, errors.mean(axis=1)):
    model_name = key.replace("psc__", "")
    print(f"  {model_name:25s}: {100 * error_rate:.3f}%")

if M != N_MODELS_EXPECTED or N != N_IMAGES_EXPECTED:
    raise RuntimeError(
        f"Expected ({N_MODELS_EXPECTED}, {N_IMAGES_EXPECTED}), "
        f"got ({M}, {N})."
    )

# Use the model names from the NPZ keys throughout the analysis.
MODEL_NAMES = [
    key.replace("psc__", "")
    for key in psc_keys
]


# ============================================================
# MODEL ERROR RATES
# ============================================================

error_rates = errors.mean(axis=1)

print()
print("=" * 80)
print("MODEL ERROR RATES")
print("=" * 80)

for m, p in enumerate(error_rates):
    print(
        f"Model {m:2d} ({MODEL_NAMES[m]:25s}): "
        f"{p * 100:.3f}%"
    )


pd.DataFrame({
    "model_index": np.arange(M),
    "error_rate": error_rates,
}).to_csv(
    OUT_DATA / "model_error_rates.csv",
    index=False
)


# ============================================================
# PAIRWISE FAILURE OVERLAP
# ============================================================

print()
print("=" * 80)
print("PAIRWISE FAILURE OVERLAP")
print("=" * 80)

pair_rows = []

jaccard = np.zeros((M, M))
joint_failure = np.zeros((M, M))
conditional = np.zeros((M, M))

for i, j in combinations(range(M), 2):

    ei = errors[i].astype(bool)
    ej = errors[j].astype(bool)

    intersection = np.logical_and(ei, ej).sum()
    union = np.logical_or(ei, ej).sum()

    joint = intersection / N
    jac = intersection / union if union > 0 else np.nan

    # P(model j fails | model i fails)
    cond_ij = (
        intersection / ei.sum()
        if ei.sum() > 0 else np.nan
    )

    # P(model i fails | model j fails)
    cond_ji = (
        intersection / ej.sum()
        if ej.sum() > 0 else np.nan
    )

    # Independence expectation for pair.
    expected_ind = error_rates[i] * error_rates[j]

    # Pairwise enrichment over independence.
    pair_enrichment = (
        joint / expected_ind
        if expected_ind > 0 else np.nan
    )

    jaccard[i, j] = jac
    jaccard[j, i] = jac

    joint_failure[i, j] = joint
    joint_failure[j, i] = joint

    conditional[i, j] = cond_ij
    conditional[j, i] = cond_ji

    pair_rows.append({
        "model_i": i,
        "model_j": j,
        "model_i_name": MODEL_NAMES[i],
        "model_j_name": MODEL_NAMES[j],
        "error_i": error_rates[i],
        "error_j": error_rates[j],
        "joint_failure": joint,
        "jaccard_failure_overlap": jac,
        "p_j_fail_given_i_fail": cond_ij,
        "p_i_fail_given_j_fail": cond_ji,
        "independent_joint_failure": expected_ind,
        "pairwise_enrichment": pair_enrichment,
    })

pairs_df = pd.DataFrame(pair_rows)

pairs_df.to_csv(
    OUT_DATA / "pairwise_failure_overlap.csv",
    index=False
)

print(
    f"\nComputed {len(pairs_df)} model pairs "
    f"(expected {M*(M-1)//2})."
)

print("\nJaccard failure overlap:")
print(
    f"  mean   = {pairs_df.jaccard_failure_overlap.mean():.4f}"
)
print(
    f"  median = {pairs_df.jaccard_failure_overlap.median():.4f}"
)
print(
    f"  min    = {pairs_df.jaccard_failure_overlap.min():.4f}"
)
print(
    f"  max    = {pairs_df.jaccard_failure_overlap.max():.4f}"
)


# ============================================================
# PAIRWISE MATRICES
# ============================================================

np.savetxt(
    OUT_DATA / "pairwise_jaccard_matrix.csv",
    jaccard,
    delimiter=","
)

np.savetxt(
    OUT_DATA / "pairwise_joint_failure_matrix.csv",
    joint_failure,
    delimiter=","
)

np.savetxt(
    OUT_DATA / "pairwise_conditional_failure_matrix.csv",
    conditional,
    delimiter=","
)


# ============================================================
# FULL 12-MODEL UNIVERSAL FAILURE
# ============================================================

full_universal = errors.astype(bool).all(axis=0)

full_U = full_universal.mean()

wrongness = errors.sum(axis=0)

print()
print("=" * 80)
print("FULL-SUITE RESULT")
print("=" * 80)

print(
    f"12-model universal failure: "
    f"{full_U * 100:.6f}% "
    f"({full_universal.sum()}/{N})"
)

print(
    "Expected paper value: 7.102%"
)

print(
    f"Absolute difference: "
    f"{abs(full_U - 0.07102) * 100:.6f} percentage points"
)


# ============================================================
# WRONGNESS DISTRIBUTION
# ============================================================

wrongness_rows = []

for k in range(M + 1):

    count = int((wrongness == k).sum())

    wrongness_rows.append({
        "models_failing": k,
        "count": count,
        "fraction": count / N,
        "percent": 100 * count / N,
    })

wrongness_df = pd.DataFrame(wrongness_rows)

wrongness_df.to_csv(
    OUT_DATA / "wrongness_distribution.csv",
    index=False
)

print()
print("Wrongness distribution:")
print(wrongness_df.to_string(index=False))


# ============================================================
# RANDOM SUBSET ANALYSIS
# ============================================================

print()
print("=" * 80)
print("PAIRWISE VS HIGH-ORDER SUBSET ANALYSIS")
print("=" * 80)

subset_rows = []

for k in range(2, M + 1):

    # Number of possible combinations.
    # For small k, enumerate all combinations if feasible.
    from math import comb

    total_combinations = comb(M, k)

    if total_combinations <= N_SUBSETS_PER_SIZE:

        subsets = list(combinations(range(M), k))

    else:

        subsets = []

        seen = set()

        while len(subsets) < N_SUBSETS_PER_SIZE:

            subset = tuple(
                sorted(
                    RNG.choice(
                        M,
                        size=k,
                        replace=False
                    )
                )
            )

            if subset not in seen:
                seen.add(subset)
                subsets.append(subset)

    for subset in subsets:

        subset = tuple(subset)

        subset_errors = errors[list(subset)].astype(bool)

        # M-way universal failure within this subset.
        U = subset_errors.all(axis=0).mean()

        # Mean pairwise Jaccard within subset.
        pair_jaccards = []

        for i, j in combinations(subset, 2):

            ei = errors[i].astype(bool)
            ej = errors[j].astype(bool)

            inter = np.logical_and(ei, ej).sum()
            union = np.logical_or(ei, ej).sum()

            if union > 0:
                pair_jaccards.append(inter / union)

        mean_pairwise_jaccard = np.mean(pair_jaccards)

        # Mean pairwise joint failure.
        pair_joint = []

        for i, j in combinations(subset, 2):

            pair_joint.append(
                np.logical_and(
                    errors[i].astype(bool),
                    errors[j].astype(bool)
                ).mean()
            )

        mean_pairwise_joint = np.mean(pair_joint)

        subset_rows.append({
            "subset_size": k,
            "models": ",".join(map(str, subset)),
            "universal_failure": U,
            "mean_pairwise_jaccard": mean_pairwise_jaccard,
            "mean_pairwise_joint_failure": mean_pairwise_joint,
        })

subset_df = pd.DataFrame(subset_rows)

subset_df.to_csv(
    OUT_DATA / "subset_pairwise_vs_high_order.csv",
    index=False
)

print(
    f"Generated {len(subset_df)} subset-level observations."
)


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

print()
print("=" * 80)
print("PAIRWISE VS HIGH-ORDER CORRELATION")
print("=" * 80)

corr_rows = []

for k in sorted(subset_df.subset_size.unique()):

    sub = subset_df[
        subset_df.subset_size == k
    ]

    if len(sub) < 3:
        continue

    pearson_jaccard = (
        sub["mean_pairwise_jaccard"]
        .corr(sub["universal_failure"], method="pearson")
    )

    spearman_jaccard = (
        sub["mean_pairwise_jaccard"]
        .corr(sub["universal_failure"], method="spearman")
    )

    pearson_joint = (
        sub["mean_pairwise_joint_failure"]
        .corr(sub["universal_failure"], method="pearson")
    )

    spearman_joint = (
        sub["mean_pairwise_joint_failure"]
        .corr(sub["universal_failure"], method="spearman")
    )

    corr_rows.append({
        "subset_size": k,
        "n_subsets": len(sub),
        "pearson_pairwise_jaccard_vs_universal":
            pearson_jaccard,
        "spearman_pairwise_jaccard_vs_universal":
            spearman_jaccard,
        "pearson_pairwise_joint_vs_universal":
            pearson_joint,
        "spearman_pairwise_joint_vs_universal":
            spearman_joint,
    })

corr_df = pd.DataFrame(corr_rows)

corr_df.to_csv(
    OUT_DATA / "pairwise_high_order_correlations.csv",
    index=False
)

print(corr_df.to_string(index=False))


# ============================================================
# FIGURE 1: PAIRWISE JACCARD MATRIX
# ============================================================

fig, ax = plt.subplots(figsize=(7, 6))

im = ax.imshow(jaccard)

ax.set_xlabel("Model")
ax.set_ylabel("Model")
ax.set_title("Pairwise Failure Jaccard Overlap")

ax.set_xticks(range(M))
ax.set_yticks(range(M))

plt.colorbar(im, ax=ax, label="Jaccard overlap")

plt.tight_layout()

fig.savefig(
    OUT_FIG / "pairwise_failure_jaccard_matrix.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FIGURE 2: PAIRWISE OVERLAP VS UNIVERSAL FAILURE
# ============================================================

fig, ax = plt.subplots(figsize=(7, 5))

for k in sorted(subset_df.subset_size.unique()):

    sub = subset_df[
        subset_df.subset_size == k
    ]

    ax.scatter(
        sub["mean_pairwise_jaccard"],
        100 * sub["universal_failure"],
        s=12,
        alpha=0.35,
        label=f"M={k}"
    )

ax.set_xlabel("Mean pairwise failure Jaccard")
ax.set_ylabel("Universal-failure rate (%)")
ax.set_title(
    "Pairwise Failure Overlap vs High-Order Universal Failure"
)

# Avoid an enormous legend.
if M <= 8:
    ax.legend()

plt.tight_layout()

fig.savefig(
    OUT_FIG / "pairwise_vs_universal_failure.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FIGURE 3: SUBSET SIZE VS UNIVERSAL FAILURE
# ============================================================

summary_rows = []

for k in sorted(subset_df.subset_size.unique()):

    sub = subset_df[
        subset_df.subset_size == k
    ]

    summary_rows.append({
        "subset_size": k,
        "mean_universal_failure": sub.universal_failure.mean(),
        "median_universal_failure": sub.universal_failure.median(),
        "std_universal_failure": sub.universal_failure.std(),
        "min_universal_failure": sub.universal_failure.min(),
        "max_universal_failure": sub.universal_failure.max(),
        "mean_pairwise_jaccard":
            sub.mean_pairwise_jaccard.mean(),
    })

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    OUT_DATA / "subset_summary.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(7, 5))

x = summary_df["subset_size"]
y = 100 * summary_df["mean_universal_failure"]
yerr = 100 * summary_df["std_universal_failure"]

ax.errorbar(
    x,
    y,
    yerr=yerr,
    marker="o",
    capsize=3
)

ax.set_xlabel("Number of models in subset")
ax.set_ylabel("Universal-failure rate (%)")
ax.set_title("Universal Failure vs Model-Suite Size")

ax.set_xticks(x)

plt.tight_layout()

fig.savefig(
    OUT_FIG / "universal_failure_vs_subset_size_reanalysis.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FIGURE 4: PAIRWISE JACCARD DISTRIBUTION
# ============================================================

fig, ax = plt.subplots(figsize=(7, 5))

ax.hist(
    pairs_df["jaccard_failure_overlap"],
    bins=15
)

ax.set_xlabel("Pairwise failure Jaccard overlap")
ax.set_ylabel("Number of model pairs")
ax.set_title("Distribution of Pairwise Failure Overlap")

plt.tight_layout()

fig.savefig(
    OUT_FIG / "pairwise_failure_jaccard_distribution.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# TOP / BOTTOM PAIRS
# ============================================================

print()
print("=" * 80)
print("MOST SIMILAR MODEL PAIRS BY FAILURE JACCARD")
print("=" * 80)

print(
    pairs_df.sort_values(
        "jaccard_failure_overlap",
        ascending=False
    ).head(10).to_string(index=False)
)

print()
print("=" * 80)
print("LEAST SIMILAR MODEL PAIRS BY FAILURE JACCARD")
print("=" * 80)

print(
    pairs_df.sort_values(
        "jaccard_failure_overlap",
        ascending=True
    ).head(10).to_string(index=False)
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)

print()
print("Data outputs:")
for p in sorted(OUT_DATA.iterdir()):
    print(" ", p)

print()
print("Figure outputs:")
for p in sorted(OUT_FIG.glob("*pairwise*")):
    print(" ", p)

print()
print("Key result:")
print(f"  Full 12-model universal failure = {full_U * 100:.6f}%")

print()
print("IMPORTANT:")
print(
    "This analysis uses existing stored predictions/correctness only. "
    "No model inference was performed."
)
