from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# Configuration
# ============================================================

INPUT = Path("/Volumes/SANDISK/Robust_analysis/rebuttal_all_correctness.npy")
OUTPUT_CSV = INPUT.parent / "model_count_sensitivity.csv"
OUTPUT_PNG = INPUT.parent / "model_count_sensitivity.png"

N_SUBSETS = 1000
SEED = 42

MODEL_NAMES = [
    "ResNet-50 V1",
    "ResNet-50 V2",
    "ResNet-101",
    "ConvNeXt-Tiny",
    "ConvNeXt-Small",
    "EfficientNet-B0",
    "EfficientNet-B4",
    "ViT-B/16",
    "ViT-L/16",
    "Swin-T",
    "MaxViT-T",
    "ViT-B/16 SWAG",
]

# ============================================================
# Load data
# ============================================================

correctness = np.load(INPUT)

if correctness.shape != (12, 50000):
    raise ValueError(
        f"Expected correctness matrix of shape (12, 50000), "
        f"got {correctness.shape}"
    )

correctness = correctness.astype(bool)

n_models, n_images = correctness.shape

print(f"Loaded correctness matrix: {correctness.shape}")
print("Model order:")
for i, name in enumerate(MODEL_NAMES):
    print(f"  {i}: {name}")

# ============================================================
# Reproduce the known 12-model result
# ============================================================

all_wrong = (~correctness).all(axis=0)
u_12 = all_wrong.mean()

print(f"\nKnown 12-model universal failure: {u_12:.6%}")

# ============================================================
# Random subset analysis
# ============================================================

rng = np.random.default_rng(SEED)

records = []

for m in range(2, n_models + 1):

    # There is only one possible subset for M=12.
    if m == n_models:
        subsets = [np.arange(n_models)]
    else:
        subsets = [
            rng.choice(n_models, size=m, replace=False)
            for _ in range(N_SUBSETS)
        ]

    for subset_id, subset in enumerate(subsets):

        # Image is universally failed if every selected model is wrong.
        universal_failure = (~correctness[subset]).all(axis=0)

        records.append({
            "num_models": m,
            "subset_id": subset_id,
            "universal_failure_fraction": universal_failure.mean(),
            "universal_failure_count": int(universal_failure.sum()),
            "models": ",".join(MODEL_NAMES[i] for i in subset),
        })

    print(f"Completed M={m}")

df = pd.DataFrame(records)

# ============================================================
# Summary statistics
# ============================================================

summary = (
    df.groupby("num_models")["universal_failure_fraction"]
    .agg(
        mean="mean",
        median="median",
        std="std",
        min="min",
        max="max",
    )
    .reset_index()
)

summary["mean_percent"] = 100 * summary["mean"]
summary["median_percent"] = 100 * summary["median"]
summary["std_percent"] = 100 * summary["std"]
summary["min_percent"] = 100 * summary["min"]
summary["max_percent"] = 100 * summary["max"]

print("\nSummary:")
print(summary.to_string(index=False))

# ============================================================
# Save CSV
# ============================================================

summary.to_csv(OUTPUT_CSV, index=False)
df.to_csv(
    OUTPUT_CSV.parent / "model_count_sensitivity_all_subsets.csv",
    index=False
)

print(f"\nSaved summary: {OUTPUT_CSV}")
print(
    f"Saved all subset results: "
    f"{OUTPUT_CSV.parent / 'model_count_sensitivity_all_subsets.csv'}"
)

# ============================================================
# Plot
# ============================================================

import matplotlib.pyplot as plt

plt.figure(figsize=(7, 4.5))

x = summary["num_models"]
y = summary["mean_percent"]
yerr = summary["std_percent"]

plt.errorbar(
    x,
    y,
    yerr=yerr,
    marker="o",
    capsize=3,
    linewidth=1.8,
)

plt.xlabel("Number of models required to fail")
plt.ylabel("Universal-failure fraction (%)")
plt.xticks(range(2, 13))
plt.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")
plt.close()

print(f"Saved plot: {OUTPUT_PNG}")
