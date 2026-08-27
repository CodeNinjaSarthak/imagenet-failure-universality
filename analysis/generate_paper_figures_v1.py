"""
Generate first batch of publication figures for the WACV paper.

Figures generated:
    Fig 1: Model-count sensitivity
    Fig 2: ImageNet-C universal wrongness vs severity
    Fig 3: Observed universal failure vs independence null
    Fig 4: Enrichment over independence null

All inputs are read from the repository's data/ directory.
No external drives or absolute local paths are used.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ============================================================
# Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)


# ============================================================
# Publication plotting style
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7,
    "figure.titlesize": 9,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ============================================================
# Helpers
# ============================================================

def savefig(fig, filename):
    path = FIGURES / filename
    fig.savefig(
        path,
        bbox_inches="tight",
        pad_inches=0.03,
    )
    plt.close(fig)
    print(f"Saved: {path}")


def check_columns(df, required, name):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"{name} is missing columns: {missing}\n"
            f"Available columns:\n{list(df.columns)}"
        )


# ============================================================
# Load data
# ============================================================

print("=" * 70)
print("LOADING DATA")
print("=" * 70)

model_count_path = DATA / "model_count_sensitivity.csv"
wrongness_path = DATA / "c_wrongness.csv"
null_path = DATA / "imagenet_c_independence_null.csv"

model_count = pd.read_csv(model_count_path)
wrongness = pd.read_csv(wrongness_path)
null_df = pd.read_csv(null_path)

print("\nModel-count sensitivity:")
print("  shape:", model_count.shape)
print("  columns:", list(model_count.columns))

print("\nWrongness:")
print("  shape:", wrongness.shape)
print("  columns:", list(wrongness.columns))

print("\nIndependence null:")
print("  shape:", null_df.shape)
print("  columns:", list(null_df.columns))


# ============================================================
# Figure 1
# Model-count sensitivity
# ============================================================

print("\n" + "=" * 70)
print("FIGURE 1 — MODEL COUNT SENSITIVITY")
print("=" * 70)

check_columns(
    model_count,
    ["num_models", "mean_percent", "median_percent",
     "min_percent", "max_percent"],
    "model_count_sensitivity.csv",
)

fig, ax = plt.subplots(figsize=(3.35, 2.55))

x = model_count["num_models"].to_numpy()
mean = model_count["mean_percent"].to_numpy()
median = model_count["median_percent"].to_numpy()
lower = model_count["min_percent"].to_numpy()
upper = model_count["max_percent"].to_numpy()

# Range across subsets
ax.fill_between(
    x,
    lower,
    upper,
    alpha=0.15,
    label="subset range",
)

ax.plot(
    x,
    mean,
    marker="o",
    markersize=3.5,
    label="mean",
)

ax.plot(
    x,
    median,
    marker="s",
    markersize=3,
    linestyle="--",
    label="median",
)

# Highlight full 12-model result
full_row = model_count[model_count["num_models"] == 12]

if len(full_row) == 1:
    y = float(full_row["mean_percent"].iloc[0])
    ax.scatter(
        [12],
        [y],
        s=35,
        zorder=5,
    )
    ax.annotate(
        f"{y:.2f}%",
        xy=(12, y),
        xytext=(-2, 10),
        textcoords="offset points",
        ha="right",
        fontsize=7,
    )

ax.set_xlabel("Number of models")
ax.set_ylabel("Universal failure (%)")
ax.set_xticks(x)

ax.grid(
    axis="y",
    alpha=0.25,
    linewidth=0.6,
)

ax.legend(
    frameon=False,
    loc="upper right",
)

ax.set_title("Universal failure remains substantial as model count varies")

savefig(
    fig,
    "fig1_model_count_sensitivity.pdf",
)


# ============================================================
# Figure 2
# Universal wrongness vs ImageNet-C severity
# ============================================================

print("\n" + "=" * 70)
print("FIGURE 2 — UNIVERSAL WRONGNESS VS SEVERITY")
print("=" * 70)

check_columns(
    wrongness,
    [
        "category",
        "corruption",
        "severity",
        "frac_universal_wrong",
        "frac_universal_correct",
    ],
    "c_wrongness.csv",
)

# Convert to percentages
wrongness = wrongness.copy()
wrongness["universal_wrong_percent"] = (
    wrongness["frac_universal_wrong"] * 100
)

wrongness["universal_correct_percent"] = (
    wrongness["frac_universal_correct"] * 100
)

print("\nRows by category:")
print(wrongness["category"].value_counts())

print("\nMean universal-wrong fraction by category/severity:")

summary = (
    wrongness
    .groupby(["category", "severity"])["universal_wrong_percent"]
    .agg(["mean", "min", "max"])
    .reset_index()
)

print(summary.to_string(index=False))


fig, ax = plt.subplots(figsize=(3.35, 2.55))

categories = sorted(wrongness["category"].unique())

# Slight offsets so category curves remain visible
offsets = np.linspace(-0.08, 0.08, len(categories))

for category, offset in zip(categories, offsets):

    sub = (
        wrongness[wrongness["category"] == category]
        .groupby("severity")["universal_wrong_percent"]
        .mean()
        .reset_index()
        .sort_values("severity")
    )

    ax.plot(
        sub["severity"] + offset,
        sub["universal_wrong_percent"],
        marker="o",
        markersize=3.5,
        label=category.capitalize(),
    )

ax.set_xlabel("ImageNet-C severity")
ax.set_ylabel("Universal wrongness (%)")
ax.set_xticks([1, 3, 5])

ax.grid(
    axis="y",
    alpha=0.25,
    linewidth=0.6,
)

ax.legend(
    frameon=False,
    loc="upper left",
)

ax.set_title("Universal failures increase with corruption severity")

savefig(
    fig,
    "fig2_c_universal_wrongness_severity.pdf",
)


# ============================================================
# Figure 3
# Observed universal failure vs independence null
# ============================================================

print("\n" + "=" * 70)
print("FIGURE 3 — OBSERVED VS INDEPENDENCE NULL")
print("=" * 70)

check_columns(
    null_df,
    [
        "category",
        "corruption",
        "severity",
        "observed_universal_percent",
        "independent_null_percent",
    ],
    "imagenet_c_independence_null.csv",
)

null_df = null_df.copy()

# Remove impossible/non-positive values before log plotting
plot_null = null_df[
    (null_df["observed_universal_percent"] > 0)
    & (null_df["independent_null_percent"] > 0)
].copy()

print("\nConditions available for plot:", len(plot_null))

print("\nCategories:")
print(plot_null["category"].value_counts())

fig, ax = plt.subplots(figsize=(3.35, 2.75))

categories = sorted(plot_null["category"].unique())

for category in categories:

    sub = plot_null[
        plot_null["category"] == category
    ]

    ax.scatter(
        sub["independent_null_percent"],
        sub["observed_universal_percent"],
        s=18,
        alpha=0.8,
        label=category.capitalize(),
    )

# Identity line
lo = min(
    plot_null["independent_null_percent"].min(),
    plot_null["observed_universal_percent"].min(),
)

hi = max(
    plot_null["independent_null_percent"].max(),
    plot_null["observed_universal_percent"].max(),
)

ax.plot(
    [lo, hi],
    [lo, hi],
    linestyle="--",
    linewidth=1,
    label="independence",
)

ax.set_xscale("log")
ax.set_yscale("log")

ax.set_xlabel("Independent-null universal failure (%)")
ax.set_ylabel("Observed universal failure (%)")

ax.legend(
    frameon=False,
    loc="lower right",
)

ax.grid(
    which="both",
    alpha=0.18,
    linewidth=0.5,
)

ax.set_title("Observed universal failures exceed independence expectations")

savefig(
    fig,
    "fig3_c_observed_vs_independence_null.pdf",
)


# ============================================================
# Figure 4
# Enrichment ratio vs severity
# ============================================================

print("\n" + "=" * 70)
print("FIGURE 4 — ENRICHMENT VS SEVERITY")
print("=" * 70)

check_columns(
    null_df,
    [
        "category",
        "corruption",
        "severity",
        "enrichment_ratio",
    ],
    "imagenet_c_independence_null.csv",
)

fig, ax = plt.subplots(figsize=(3.35, 2.55))

categories = sorted(null_df["category"].unique())

offsets = np.linspace(-0.08, 0.08, len(categories))

for category, offset in zip(categories, offsets):

    sub = (
        null_df[
            (null_df["category"] == category)
            & (null_df["enrichment_ratio"] > 0)
        ]
        .groupby("severity")["enrichment_ratio"]
        .median()
        .reset_index()
        .sort_values("severity")
    )

    ax.plot(
        sub["severity"] + offset,
        sub["enrichment_ratio"],
        marker="o",
        markersize=3.5,
        label=category.capitalize(),
    )

ax.set_yscale("log")

ax.set_xlabel("ImageNet-C severity")
ax.set_ylabel("Median enrichment ratio")
ax.set_xticks([1, 3, 5])

ax.grid(
    which="both",
    axis="y",
    alpha=0.2,
    linewidth=0.5,
)

ax.legend(
    frameon=False,
    loc="upper right",
)

ax.set_title("Universal failures remain enriched over the null")

savefig(
    fig,
    "fig4_c_enrichment_vs_severity.pdf",
)


# ============================================================
# Final diagnostic output
# ============================================================

print("\n" + "=" * 70)
print("FIGURE GENERATION COMPLETE")
print("=" * 70)

print("\nGenerated files:")

for filename in [
    "fig1_model_count_sensitivity.pdf",
    "fig2_c_universal_wrongness_severity.pdf",
    "fig3_c_observed_vs_independence_null.pdf",
    "fig4_c_enrichment_vs_severity.pdf",
]:
    path = FIGURES / filename
    print(
        f"  {'OK' if path.exists() else 'MISSING'}  {path}"
    )

print("\nDone.")