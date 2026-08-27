#!/usr/bin/env python3

"""
Generate the second batch of figures for the WACV paper.

Figures:
    fig5_pairwise_failure_overlap.pdf
    fig6_sample_vs_class_universality.pdf
    fig7_model_robustness_comparison.pdf
    fig8_clean_accuracy_vs_corruption_error.pdf

This script is intentionally self-contained and uses only repository data.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"

FIG.mkdir(exist_ok=True)


# ============================================================
# Common plotting configuration
# ============================================================

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})


# ============================================================
# FIGURE 5
# Pairwise failure overlap on clean ImageNet
# ============================================================

def find_clean_correctness_matrix():
    """
    Load the clean ImageNet per-sample correctness vectors from parsed.npz.

    parsed.npz stores one uint8 vector per model:
        psc__<model>

    Each vector has shape (50000,), with:
        1 = correct
        0 = incorrect

    Returns
    -------
    D : np.ndarray
        Shape (12, 50000), ordered according to MODEL_ORDER.
    """

    z = np.load("data/parsed.npz", allow_pickle=True)

    MODEL_ORDER = [
        "resnet50_v1",
        "resnet50_v2",
        "resnet101",
        "convnext_tiny",
        "convnext_small",
        "efficientnet_b0",
        "efficientnet_b4",
        "vit_b_16",
        "vit_l_16",
        "swin_t",
        "maxvit_t",
        "vit_b_16_swag",
    ]

    rows = []

    for model in MODEL_ORDER:
        key = f"psc__{model}"

        if key not in z.files:
            raise KeyError(
                f"Missing {key} in data/parsed.npz"
            )

        arr = np.asarray(z[key])

        if arr.shape != (50000,):
            raise ValueError(
                f"{key} has shape {arr.shape}, expected (50000,)"
            )

        # Verify correctness encoding.
        unique = np.unique(arr)
        if not np.all(np.isin(unique, [0, 1])):
            raise ValueError(
                f"{key} contains values other than 0/1: {unique}"
            )

        rows.append(arr.astype(np.uint8))

    D = np.stack(rows, axis=0)

    print("\nClean correctness matrix:")
    print("shape:", D.shape)
    print("models:", len(MODEL_ORDER))
    print("samples:", D.shape[1])

    print("\nModel order:")
    for i, model in enumerate(MODEL_ORDER):
        print(f"  {i}: {model}")

    return D

def figure5_pairwise_overlap():

    D = find_clean_correctness_matrix()

    # Expected representation:
    # rows = models
    # columns = samples
    if D.shape[0] > D.shape[1]:
        D = D.T

    print("\nCorrectness matrix for pairwise analysis:", D.shape)

    # Convert correctness -> failure.
    failures = ~D.astype(bool)

    n_models = failures.shape[0]

    # Pairwise Jaccard overlap of failure sets.
    J = np.zeros((n_models, n_models))

    for i in range(n_models):
        for j in range(n_models):
            a = failures[i]
            b = failures[j]

            union = np.logical_or(a, b).sum()

            if union == 0:
                J[i, j] = 1.0
            else:
                J[i, j] = np.logical_and(a, b).sum() / union

    names = [
        "R50-V1",
        "R50-V2",
        "R101",
        "ConvNeXt-T",
        "ConvNeXt-S",
        "EffNet-B0",
        "EffNet-B4",
        "ViT-B",
        "ViT-L",
        "Swin-T",
        "MaxViT-T",
        "ViT-B SWAG",
    ]

    names = names[:n_models]

    fig, ax = plt.subplots(figsize=(5.2, 4.5))

    im = ax.imshow(J, vmin=0, vmax=1, aspect="equal")

    ax.set_xticks(range(n_models))
    ax.set_yticks(range(n_models))
    ax.set_xticklabels(names, rotation=60, ha="right")
    ax.set_yticklabels(names)

    ax.set_xlabel("Model")
    ax.set_ylabel("Model")
    ax.set_title("Pairwise overlap of model failure sets")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Failure-set Jaccard overlap")

    fig.tight_layout()

    out = FIG / "fig5_pairwise_failure_overlap.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", out)


# ============================================================
# FIGURE 6
# Sample-level vs class-level universality
# ============================================================

def figure6_sample_vs_class():

    wrong = pd.read_csv(DATA / "c_wrongness.csv")

    class_path = DATA / "c_class_universality.csv"

    if not class_path.exists():
        print(
            "\nWARNING: c_class_universality.csv not found."
        )
        print(
            "Skipping Fig. 6."
        )
        return

    cls = pd.read_csv(class_path)

    print("\nClass universality columns:")
    print(cls.columns.tolist())

    # Identify the universal-class column.
    possible_class_cols = [
        c for c in cls.columns
        if "universal" in c.lower()
        and "bottom" in c.lower()
    ]

    if not possible_class_cols:
        print("Could not identify universal class column.")
        return

    class_col = possible_class_cols[0]

    # Merge at category/corruption/severity.
    sample = (
        wrong
        .groupby(["category", "corruption", "severity"])
        ["frac_universal_wrong"]
        .mean()
        .reset_index()
    )

    merged = sample.merge(
        cls[
            ["category", "corruption", "severity", class_col]
        ],
        on=["category", "corruption", "severity"],
        how="inner",
    )

    print("\nMerged sample/class rows:", len(merged))

    if len(merged) == 0:
        print("No overlapping rows; skipping Fig. 6.")
        return

    # Normalize class universality as percentage of the 50-class
    # bottom set, when the column represents a count.
    class_values = merged[class_col].astype(float)

    # The universal-bottom-50 metric is a count from 0--50.
    class_percent = class_values / 50.0 * 100.0

    sample_percent = (
        merged["frac_universal_wrong"].astype(float) * 100.0
    )

    fig, ax = plt.subplots(figsize=(5.0, 4.0))

    ax.scatter(
        class_percent,
        sample_percent,
        alpha=0.65,
        s=28,
    )

    lo = min(class_percent.min(), sample_percent.min())
    hi = max(class_percent.max(), sample_percent.max())

    ax.plot(
        [lo, hi],
        [lo, hi],
        linestyle="--",
        linewidth=1,
        label="equal prevalence",
    )

    ax.set_xlabel(
        "Universal bottom-50 classes (%)"
    )
    ax.set_ylabel(
        "Universal wrong samples (%)"
    )
    ax.set_title(
        "Sample- and class-level universality are distinct"
    )

    ax.legend(frameon=False)

    fig.tight_layout()

    out = FIG / "fig6_sample_vs_class_universality.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", out)


# ============================================================
# FIGURE 7
# Model-wise robustness comparison
# ============================================================

def figure7_model_robustness():

    candidates = [
        DATA / "c_leaderboard.csv",
        DATA / "c_model_error_rates_drive_1.csv",
        DATA / "c_model_error_rates_drive_2.csv",
    ]

    leaderboard = DATA / "c_leaderboard.csv"

    if leaderboard.exists():

        df = pd.read_csv(leaderboard)

        print("\nLeaderboard columns:")
        print(df.columns.tolist())

        # Try to identify model and aggregate error columns.
        model_col = None

        for c in df.columns:
            if c.lower() in ["model", "models", "name"]:
                model_col = c
                break

        numeric_cols = df.select_dtypes(
            include=[np.number]
        ).columns.tolist()

        if model_col is not None and numeric_cols:

            # Select a likely robustness/error metric.
            metric = None

            for c in numeric_cols:
                low = c.lower()

                if (
                    "mce" in low
                    or "error" in low
                    or "mean" in low
                    or "ce" == low
                ):
                    metric = c
                    break

            if metric is not None:

                plot_df = df[
                    [model_col, metric]
                ].dropna()

                if len(plot_df) > 0:

                    plot_df = plot_df.sort_values(
                        metric,
                        ascending=True,
                    )

                    fig, ax = plt.subplots(
                        figsize=(5.4, 4.0)
                    )

                    ax.barh(
                        plot_df[model_col].astype(str),
                        plot_df[metric],
                    )

                    ax.set_xlabel(metric)
                    ax.set_ylabel("Model")
                    ax.set_title(
                        "Model-wise ImageNet-C robustness"
                    )

                    fig.tight_layout()

                    out = (
                        FIG
                        / "fig7_model_robustness_comparison.pdf"
                    )

                    fig.savefig(
                        out,
                        bbox_inches="tight",
                    )

                    plt.close(fig)

                    print("Saved:", out)
                    return

    # --------------------------------------------------------
    # Fallback: calculate mean corruption error from the
    # available drive-specific model-error tables.
    # --------------------------------------------------------

    frames = []

    for path in [
        DATA / "c_model_error_rates_drive_1.csv",
        DATA / "c_model_error_rates_drive_2.csv",
    ]:

        if path.exists():
            frames.append(pd.read_csv(path))

    if not frames:
        print(
            "No model error-rate tables available; "
            "skipping Fig. 7."
        )
        return

    df = pd.concat(frames, ignore_index=True)

    error_cols = [
        c for c in df.columns
        if c.endswith("_error_rate")
    ]

    means = df[error_cols].mean().sort_values()

    labels = [
        c.replace("_error_rate", "")
        for c in means.index
    ]

    fig, ax = plt.subplots(figsize=(5.4, 4.0))

    ax.barh(labels, means.values)

    ax.set_xlabel("Mean ImageNet-C error")
    ax.set_ylabel("Model")
    ax.set_title(
        "Model-wise mean corruption error"
    )

    fig.tight_layout()

    out = FIG / "fig7_model_robustness_comparison.pdf"

    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", out)


# ============================================================
# FIGURE 8
# Clean accuracy vs corruption error
# ============================================================

def figure8_accuracy_vs_error():

    # Clean ImageNet leaderboard is available in the repository.
    leaderboard = DATA / "c_leaderboard.csv"

    if not leaderboard.exists():
        print(
            "\nWARNING: c_leaderboard.csv not found."
        )
        print("Skipping Fig. 8.")
        return

    df = pd.read_csv(leaderboard)

    print("\nLeaderboard:")
    print(df.to_string(index=False))

    # Search for likely clean accuracy / corruption error columns.
    model_col = None

    for c in df.columns:
        if c.lower() in ["model", "models", "name"]:
            model_col = c
            break

    if model_col is None:
        print("No model column found.")
        return

    clean_candidates = [
        c for c in df.columns
        if any(
            x in c.lower()
            for x in [
                "clean_acc",
                "imagenet_acc",
                "accuracy",
                "acc",
            ]
        )
    ]

    error_candidates = [
        c for c in df.columns
        if any(
            x in c.lower()
            for x in [
                "mce",
                "mean_error",
                "error",
            ]
        )
    ]

    print("Possible accuracy columns:", clean_candidates)
    print("Possible error columns:", error_candidates)

    if not clean_candidates or not error_candidates:
        print(
            "Could not identify both accuracy and "
            "corruption-error columns."
        )
        print(
            "Fig. 8 will be generated in a later pass "
            "once the leaderboard schema is confirmed."
        )
        return

    xcol = clean_candidates[0]
    ycol = error_candidates[0]

    plot_df = df[
        [model_col, xcol, ycol]
    ].dropna()

    if len(plot_df) < 3:
        print("Insufficient rows for Fig. 8.")
        return

    fig, ax = plt.subplots(figsize=(5.0, 4.0))

    ax.scatter(
        plot_df[xcol],
        plot_df[ycol],
        s=35,
    )

    for _, row in plot_df.iterrows():
        ax.annotate(
            str(row[model_col]),
            (row[xcol], row[ycol]),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=7,
        )

    ax.set_xlabel("Clean ImageNet accuracy")
    ax.set_ylabel("ImageNet-C error")
    ax.set_title(
        "Clean accuracy does not determine corruption robustness"
    )

    fig.tight_layout()

    out = FIG / "fig8_clean_accuracy_vs_corruption_error.pdf"

    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", out)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("GENERATING PAPER FIGURES — V2")
    print("=" * 70)

    figure5_pairwise_overlap()
    figure6_sample_vs_class()
    figure7_model_robustness()
    figure8_accuracy_vs_error()

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)