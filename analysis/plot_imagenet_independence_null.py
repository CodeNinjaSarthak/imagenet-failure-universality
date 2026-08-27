#!/usr/bin/env python3

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SUMMARY_FILE = (
    ROOT
    / "data"
    / "pairwise_high_order"
    / "imagenet_independence_null_summary.csv"
)

OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FILE = (
    OUT_DIR
    / "imagenet_observed_vs_independence_null.pdf"
)


# ============================================================
# LOAD RESULTS
# ============================================================

df = pd.read_csv(SUMMARY_FILE)

row = df.iloc[0]

observed_rate = row["observed_rate"]
null_rate = row["analytic_null_rate"]

observed_count = row["observed_count"]
null_count = row["analytic_expected_count"]

enrichment = row["analytic_enrichment"]


print("=" * 80)
print("IMAGENET OBSERVED VS INDEPENDENCE NULL FIGURE")
print("=" * 80)

print(f"Observed universal failures : {observed_count:,.0f}")
print(f"Observed universal rate     : {observed_rate:.6%}")

print(f"Independent null count     : {null_count:.8f}")
print(f"Independent null rate      : {null_rate:.6e}")

print(f"Enrichment                  : {enrichment:.6e}")


# ============================================================
# FIGURE
# ============================================================
#
# Because the two quantities differ by ~7 orders of magnitude,
# a linear y-axis is not useful.
#
# We therefore plot the two rates on a logarithmic axis.
#
# The figure emphasizes the analytic independence expectation,
# not the finite Monte Carlo permutation histogram.
# ============================================================

fig, ax = plt.subplots(figsize=(6.2, 4.6))

labels = [
    "Observed",
    "Independence\nnull",
]

values = [
    observed_rate,
    null_rate,
]

bars = ax.bar(
    labels,
    values,
    width=0.55,
)

ax.set_yscale("log")

ax.set_ylabel(
    "Universal-failure rate"
)

ax.set_title(
    "Clean ImageNet: Observed vs. Independence Null"
)

# ------------------------------------------------------------
# Labels above bars
# ------------------------------------------------------------

ax.text(
    0,
    observed_rate * 1.35,
    f"{observed_rate * 100:.3f}%",
    ha="center",
    va="bottom",
)

ax.text(
    1,
    null_rate * 1.7,
    f"{null_rate:.2e}",
    ha="center",
    va="bottom",
)

# ------------------------------------------------------------
# Annotation showing enrichment
# ------------------------------------------------------------

ax.text(
    0.5,
    0.025,
    f"Enrichment = {enrichment:.2e}×",
    transform=ax.transAxes,
    ha="center",
    va="bottom",
)

# ------------------------------------------------------------
# Grid
# ------------------------------------------------------------

ax.grid(
    axis="y",
    which="major",
    linestyle="--",
    linewidth=0.6,
    alpha=0.5,
)

ax.set_axisbelow(True)

# ------------------------------------------------------------
# Clean up spines
# ------------------------------------------------------------

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

fig.savefig(
    OUT_FILE,
    bbox_inches="tight",
)

plt.close(fig)


print()
print(f"Saved: {OUT_FILE}")
print("=" * 80)
