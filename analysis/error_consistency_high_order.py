from pathlib import Path
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "parsed.npz"

OUT_DATA = ROOT / "data" / "pairwise_high_order"
OUT_FIG = ROOT / "figures"

OUT_DATA.mkdir(exist_ok=True)
OUT_FIG.mkdir(exist_ok=True)

rng = np.random.default_rng(20260809)

N = 50000
M = 12
N_SUBSETS = 1000


# ============================================================
# LOAD CLEAN IMAGENET CORRECTNESS
# ============================================================

npz = np.load(DATA, allow_pickle=False)

keys = sorted(
    k for k in npz.files
    if k.startswith("psc__")
    and npz[k].shape == (N,)
    and npz[k].dtype == np.uint8
)

assert len(keys) == M, keys

model_names = [k.replace("psc__", "") for k in keys]

correct = np.stack(
    [npz[k] for k in keys],
    axis=0
).astype(bool)

errors = ~correct

print("=" * 80)
print("GEIRHOS-STYLE ERROR CONSISTENCY VS HIGH-ORDER UNIVERSAL FAILURE")
print("=" * 80)

print("\nModels:")
for i, name in enumerate(model_names):
    print(i, name)


# ============================================================
# PAIRWISE COHEN'S KAPPA / ERROR CONSISTENCY
# ============================================================

rows = []

kappa_matrix = np.eye(M)

for i, j in combinations(range(M), 2):

    # Same correctness status:
    # both correct OR both wrong.
    observed = np.mean(
        correct[i] == correct[j]
    )

    acc_i = correct[i].mean()
    acc_j = correct[j].mean()

    # Expected agreement by chance.
    expected = (
        acc_i * acc_j
        + (1 - acc_i) * (1 - acc_j)
    )

    kappa = (
        (observed - expected)
        / (1 - expected)
    )

    kappa_matrix[i, j] = kappa
    kappa_matrix[j, i] = kappa

    # Also retain error-only quantities.
    joint_error = np.mean(
        errors[i] & errors[j]
    )

    error_i = errors[i].mean()
    error_j = errors[j].mean()

    error_independent = error_i * error_j

    rows.append({
        "model_i": i,
        "model_j": j,
        "model_i_name": model_names[i],
        "model_j_name": model_names[j],
        "accuracy_i": acc_i,
        "accuracy_j": acc_j,
        "error_i": error_i,
        "error_j": error_j,
        "observed_agreement": observed,
        "expected_agreement": expected,
        "error_consistency_kappa": kappa,
        "joint_error": joint_error,
        "independent_joint_error": error_independent,
        "error_enrichment":
            joint_error / error_independent,
    })


pairs = pd.DataFrame(rows)

pairs.to_csv(
    OUT_DATA / "geirhos_error_consistency_pairs.csv",
    index=False
)

np.savetxt(
    OUT_DATA / "geirhos_error_consistency_matrix.csv",
    kappa_matrix,
    delimiter=","
)


print("\nPairwise error consistency:")
print(
    f"mean   = {pairs.error_consistency_kappa.mean():.4f}"
)
print(
    f"median = {pairs.error_consistency_kappa.median():.4f}"
)
print(
    f"min    = {pairs.error_consistency_kappa.min():.4f}"
)
print(
    f"max    = {pairs.error_consistency_kappa.max():.4f}"
)


# ============================================================
# SUBSET ANALYSIS
# ============================================================

subset_rows = []

for k in range(2, M + 1):

    total = comb(M, k)

    if total <= N_SUBSETS:
        subsets = list(combinations(range(M), k))
    else:

        subsets = []
        seen = set()

        while len(subsets) < N_SUBSETS:

            s = tuple(
                sorted(
                    rng.choice(
                        M,
                        size=k,
                        replace=False
                    )
                )
            )

            if s not in seen:
                seen.add(s)
                subsets.append(s)

    for subset in subsets:

        # ----------------------------------------------------
        # Universal failure
        # ----------------------------------------------------

        U = errors[list(subset)].all(axis=0).mean()

        # ----------------------------------------------------
        # Mean pairwise Geirhos error consistency
        # ----------------------------------------------------

        kappas = []

        for i, j in combinations(subset, 2):

            kappas.append(
                kappa_matrix[i, j]
            )

        mean_kappa = np.mean(kappas)

        # ----------------------------------------------------
        # Mean pairwise error overlap
        # ----------------------------------------------------

        joint_errors = []

        for i, j in combinations(subset, 2):

            joint_errors.append(
                np.mean(errors[i] & errors[j])
            )

        mean_joint_error = np.mean(joint_errors)

        subset_rows.append({
            "subset_size": k,
            "models": ",".join(map(str, subset)),
            "universal_failure": U,
            "mean_error_consistency_kappa": mean_kappa,
            "mean_pairwise_joint_error": mean_joint_error,
        })


subsets_df = pd.DataFrame(subset_rows)

subsets_df.to_csv(
    OUT_DATA / "geirhos_kappa_vs_universal_subsets.csv",
    index=False
)


# ============================================================
# CORRELATIONS BY SUBSET SIZE
# ============================================================

results = []

for k in sorted(subsets_df.subset_size.unique()):

    df = subsets_df[
        subsets_df.subset_size == k
    ]

    results.append({
        "subset_size": k,
        "n_subsets": len(df),

        "pearson_kappa_vs_universal":
            df["mean_error_consistency_kappa"]
            .corr(
                df["universal_failure"],
                method="pearson"
            ),

        "spearman_kappa_vs_universal":
            df["mean_error_consistency_kappa"]
            .corr(
                df["universal_failure"],
                method="spearman"
            ),

        "pearson_joint_error_vs_universal":
            df["mean_pairwise_joint_error"]
            .corr(
                df["universal_failure"],
                method="pearson"
            ),

        "spearman_joint_error_vs_universal":
            df["mean_pairwise_joint_error"]
            .corr(
                df["universal_failure"],
                method="spearman"
            ),
    })


corr = pd.DataFrame(results)

corr.to_csv(
    OUT_DATA / "geirhos_kappa_high_order_correlations.csv",
    index=False
)

print()
print("=" * 80)
print("KAPPA VS HIGH-ORDER UNIVERSAL FAILURE")
print("=" * 80)

print(
    corr.to_string(index=False)
)


# ============================================================
# SCATTER PLOT
# ============================================================

fig, ax = plt.subplots(figsize=(7, 5))

for k in sorted(subsets_df.subset_size.unique()):

    df = subsets_df[
        subsets_df.subset_size == k
    ]

    ax.scatter(
        df["mean_error_consistency_kappa"],
        100 * df["universal_failure"],
        s=12,
        alpha=0.35,
        label=f"M={k}"
    )

ax.set_xlabel(
    "Mean pairwise error consistency ($\\kappa$)"
)

ax.set_ylabel(
    "Universal-failure rate (%)"
)

ax.set_title(
    "Pairwise Error Consistency vs High-Order Failure"
)

plt.tight_layout()

fig.savefig(
    OUT_FIG / "error_consistency_vs_universal_failure.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# SUMMARY BY SUBSET SIZE
# ============================================================

summary = (
    subsets_df
    .groupby("subset_size")
    .agg(
        mean_kappa=(
            "mean_error_consistency_kappa",
            "mean"
        ),
        mean_universal=(
            "universal_failure",
            "mean"
        ),
        median_universal=(
            "universal_failure",
            "median"
        ),
        std_universal=(
            "universal_failure",
            "std"
        ),
    )
    .reset_index()
)

summary.to_csv(
    OUT_DATA / "geirhos_kappa_subset_summary.csv",
    index=False
)

print()
print("=" * 80)
print("SUMMARY")
print("=" * 80)

print(
    summary.to_string(index=False)
)

print()
print("Done.")
