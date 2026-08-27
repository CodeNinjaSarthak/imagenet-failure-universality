#!/usr/bin/env python3
"""
Empirical permutation null for ImageNet-C universal wrongness.

For each ImageNet-C condition:

1. Load the exact participating model set from the Tier-3 JSON.
2. Load each model's per-image correctness vector.
3. Compute the observed number of images on which ALL models are wrong.
4. Independently permute each model's correctness vector across images.
5. Recompute the all-wrong count.
6. Repeat for N permutations.
7. Compare observed universal wrongness against the empirical null.

IMPORTANT:
This script requires the ORIGINAL per-image correctness arrays for the
ImageNet-C conditions. It does not reconstruct them from c_wrongness.csv.

Expected correctness array:
    1 = model correct
    0 = model wrong

The script deliberately skips conditions for which the required raw
correctness arrays cannot be found.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

# =====================================================================
# CONFIGURATION
# =====================================================================

ROOT = Path(__file__).resolve().parents[1]

TIER3_FILES = [
    ROOT / "data" / "c_slim_tier3_wrongness.json",
    ROOT / "data" / "c_slim_tier3_wrongness_drive2.json",
]

# ---------------------------------------------------------------------
# IMPORTANT:
# Set this to the directory containing the raw ImageNet-C correctness
# arrays.
#
# If your raw arrays are still on Google Drive, copy/download the
# required arrays into a local directory first, OR change this path
# appropriately if your filesystem can access the Drive mount.
#
# Expected conceptual structure:
#
# imagenet_c_correctness/
#     blur/
#         defocus_blur/
#             s1/
#                 <model>.npy
#             s3/
#                 <model>.npy
#             ...
#
# The loader below also searches several common filename conventions.
# =====================================================================

CORRECTNESS_ROOT = ROOT / "data" / "imagenet_c_correctness"

OUTPUT_CSV = ROOT / "data" / "imagenet_c_permutation_null.csv"

N_PERMUTATIONS = 5000
RANDOM_SEED = 42


# =====================================================================
# MODEL NAME ALIASES
# =====================================================================

MODEL_ALIASES = {
    "resnet50": [
        "resnet50",
        "resnet50_v1",
    ],
    "resnet50_v2": [
        "resnet50_v2",
    ],
    "resnet101": [
        "resnet101",
    ],
    "convnext_tiny": [
        "convnext_tiny",
    ],
    "convnext_small": [
        "convnext_small",
    ],
    "efficientnet_b0": [
        "efficientnet_b0",
    ],
    "efficientnet_b4": [
        "efficientnet_b4",
    ],
    "vit_b_16": [
        "vit_b_16",
    ],
    "vit_l_16": [
        "vit_l_16",
    ],
    "vit_b_16_swag": [
        "vit_b_16_swag",
        "swag_vit_b_16",
        "supervised_vitb",
    ],
    "swin_t": [
        "swin_t",
    ],
    "maxvit_t": [
        "maxvit_t",
    ],
}


# =====================================================================
# LOAD TIER-3
# =====================================================================

def load_tier3():
    entries = []

    for path in TIER3_FILES:
        if not path.exists():
            print(f"WARNING: missing {path}")
            continue

        with open(path) as f:
            data = json.load(f)

        print(
            f"Loaded {len(data):3d} Tier-3 entries from {path.name}"
        )

        entries.extend(data)

    return entries


# =====================================================================
# FIND CORRECTNESS ARRAY
# =====================================================================

def find_correctness_array(category, corruption, severity, model):
    """
    Search for a correctness array using several possible layouts.

    We intentionally keep this function flexible because your existing
    ImageNet-C raw data were generated in different directories during
    the BMVC experiments.
    """

    aliases = MODEL_ALIASES.get(model, [model])

    candidates = []

    for alias in aliases:

        # Layout:
        # root/category/corruption/sX/model.npy
        candidates.extend([
            CORRECTNESS_ROOT
            / category
            / corruption
            / f"s{severity}"
            / f"{alias}.npy",

            CORRECTNESS_ROOT
            / category
            / corruption
            / f"s{severity}"
            / f"correctness_{alias}.npy",

            CORRECTNESS_ROOT
            / category
            / corruption
            / f"s{severity}"
            / f"c_correctness_{alias}.npy",

            # Layout:
            # root/category/model/corruption/sX/...
            CORRECTNESS_ROOT
            / category
            / alias
            / corruption
            / f"s{severity}"
            / f"{alias}.npy",

            CORRECTNESS_ROOT
            / category
            / alias
            / corruption
            / f"s{severity}"
            / f"c_correctness_{alias}.npy",

            # Layout:
            # root/category/model/corruption/correctness_..._sX.npy
            CORRECTNESS_ROOT
            / category
            / alias
            / corruption
            / f"c_correctness_{alias}_{corruption}_s{severity}.npy",

            CORRECTNESS_ROOT
            / category
            / alias
            / corruption
            / f"{alias}_{corruption}_s{severity}.npy",
        ])

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return None


# =====================================================================
# LOAD + VALIDATE CORRECTNESS
# =====================================================================

def load_correctness(path):
    arr = np.load(path)

    arr = np.asarray(arr).reshape(-1)

    # Accept bool, {0,1}, or numeric arrays that are exactly 0/1.
    if arr.dtype == bool:
        arr = arr.astype(np.int8)

    else:
        unique = np.unique(arr)

        if not np.all(np.isin(unique, [0, 1])):
            raise ValueError(
                f"Correctness array contains values other than 0/1: "
                f"{unique[:20]}"
            )

        arr = arr.astype(np.int8)

    return arr


# =====================================================================
# OBSERVED UNIVERSAL WRONGNESS
# =====================================================================

def observed_universal_wrong(correctness_arrays):
    """
    Return number of images where every participating model is wrong.
    """

    # Stack:
    # n_models x n_images
    matrix = np.stack(correctness_arrays, axis=0)

    # all models wrong => all correctness values == 0
    all_wrong = np.all(matrix == 0, axis=0)

    return int(np.sum(all_wrong))


# =====================================================================
# PERMUTATION NULL
# =====================================================================

def permutation_null(
    correctness_arrays,
    n_permutations,
    rng,
):
    """
    Independently shuffle each model's correctness vector.

    Each permutation preserves every model's exact number of correct
    and incorrect predictions while destroying image-level alignment
    between models.
    """

    arrays = [
        np.asarray(x, dtype=np.int8)
        for x in correctness_arrays
    ]

    n_models = len(arrays)
    n_images = len(arrays[0])

    # Precompute indices.
    base = np.arange(n_images)

    null_counts = np.empty(
        n_permutations,
        dtype=np.int32,
    )

    for p in range(n_permutations):

        # Start with all images considered universally wrong.
        all_wrong = np.ones(
            n_images,
            dtype=bool,
        )

        for arr in arrays:

            perm = rng.permutation(base)

            shuffled = arr[perm]

            # An image remains universally wrong only if this model
            # is also wrong.
            all_wrong &= (shuffled == 0)

        null_counts[p] = np.sum(all_wrong)

    return null_counts


# =====================================================================
# MAIN
# =====================================================================

def main():

    print("=" * 80)
    print("ImageNet-C Empirical Permutation Null")
    print("=" * 80)

    print(f"Correctness root: {CORRECTNESS_ROOT}")
    print(f"Permutations:     {N_PERMUTATIONS}")
    print(f"Random seed:      {RANDOM_SEED}")

    if not CORRECTNESS_ROOT.exists():
        raise FileNotFoundError(
            "\nCorrectness root does not exist:\n"
            f"  {CORRECTNESS_ROOT}\n\n"
            "Do not run the analysis yet. We need to place the raw "
            "ImageNet-C correctness arrays there first."
        )

    tier3 = load_tier3()

    rng = np.random.default_rng(RANDOM_SEED)

    results = []
    skipped = []

    seen = set()

    for i, entry in enumerate(tier3, start=1):

        category = entry["category"]
        corruption = entry["corruption"]
        severity = int(entry["severity"])

        key = (
            category,
            corruption,
            severity,
        )

        if key in seen:
            continue

        seen.add(key)

        models = entry["models"]
        n_models = int(entry["n_models"])
        n_samples = int(entry["n_samples"])

        print(
            f"\n[{i}/{len(tier3)}] "
            f"{category} / {corruption} / s{severity}"
        )

        print(
            f"  models={n_models}, samples={n_samples}"
        )

        # -------------------------------------------------------------
        # Locate raw arrays.
        # -------------------------------------------------------------

        arrays = []
        missing = []

        for model in models:

            path = find_correctness_array(
                category,
                corruption,
                severity,
                model,
            )

            if path is None:
                missing.append(model)
                continue

            try:
                arr = load_correctness(path)
            except Exception as exc:
                missing.append(
                    f"{model} ({exc})"
                )
                continue

            if len(arr) != n_samples:
                missing.append(
                    f"{model} (length={len(arr)}, "
                    f"expected={n_samples})"
                )
                continue

            arrays.append(arr)

        # -------------------------------------------------------------
        # Require exact model-set reconstruction.
        # -------------------------------------------------------------

        if missing:
            print(
                "  SKIP: missing/invalid arrays:"
            )

            for model in missing:
                print(f"    - {model}")

            skipped.append({
                "category": category,
                "corruption": corruption,
                "severity": severity,
                "reason": "missing_or_invalid_correctness",
                "details": "; ".join(missing),
            })

            continue

        if len(arrays) != n_models:
            print(
                f"  SKIP: expected {n_models} arrays, "
                f"found {len(arrays)}"
            )

            skipped.append({
                "category": category,
                "corruption": corruption,
                "severity": severity,
                "reason": "model_count_mismatch",
                "details": (
                    f"expected={n_models}, found={len(arrays)}"
                ),
            })

            continue

        # -------------------------------------------------------------
        # Observed universal wrongness.
        # -------------------------------------------------------------

        observed_count = observed_universal_wrong(arrays)
        observed_fraction = observed_count / n_samples

        print(
            f"  observed universal wrong = "
            f"{observed_count} "
            f"({100 * observed_fraction:.4f}%)"
        )

        # -------------------------------------------------------------
        # Permutation null.
        # -------------------------------------------------------------

        null_counts = permutation_null(
            arrays,
            N_PERMUTATIONS,
            rng,
        )

        null_fraction = null_counts / n_samples

        null_mean = float(np.mean(null_fraction))
        null_std = float(np.std(null_fraction, ddof=1))

        q025, q975 = np.quantile(
            null_fraction,
            [0.025, 0.975],
        )

        # Empirical one-sided p-value with +1 correction.
        #
        # H0: independent alignment of model errors.
        # H1: observed universal wrongness is larger.
        p_value = (
            1.0
            + np.sum(null_counts >= observed_count)
        ) / (
            N_PERMUTATIONS + 1.0
        )

        z = (
            (observed_fraction - null_mean)
            / null_std
            if null_std > 0
            else np.inf
        )

        results.append({
            "category": category,
            "corruption": corruption,
            "severity": severity,
            "n_models": n_models,
            "n_samples": n_samples,
            "observed_universal_count": observed_count,
            "observed_universal_fraction": observed_fraction,
            "observed_universal_percent": (
                100 * observed_fraction
            ),
            "permutation_mean_fraction": null_mean,
            "permutation_mean_percent": (
                100 * null_mean
            ),
            "permutation_std_fraction": null_std,
            "permutation_std_percent": (
                100 * null_std
            ),
            "permutation_q025_percent": (
                100 * q025
            ),
            "permutation_q975_percent": (
                100 * q975
            ),
            "permutation_p_value": p_value,
            "permutation_z": z,
        })

        print(
            f"  permutation mean = "
            f"{100 * null_mean:.6f}%"
        )

        print(
            f"  95% null interval = "
            f"[{100*q025:.6f}%, "
            f"{100*q975:.6f}%]"
        )

        print(
            f"  empirical p = {p_value:.6g}"
        )

    # =================================================================
    # SAVE
    # =================================================================

    result_df = pd.DataFrame(results)

    if not result_df.empty:
        result_df = result_df.sort_values(
            ["category", "corruption", "severity"]
        ).reset_index(drop=True)

    result_df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    print(
        f"Processed: {len(result_df)}"
    )

    print(
        f"Skipped:   {len(skipped)}"
    )

    if not result_df.empty:

        print("\nBy category:")

        print(
            result_df["category"]
            .value_counts()
            .sort_index()
            .to_string()
        )

        print("\nSignificance summary:")

        sig = (
            result_df["permutation_p_value"] < 0.05
        )

        print(
            f"p < 0.05: "
            f"{sig.sum()} / {len(sig)}"
        )

        print(
            f"p < 0.001: "
            f"{(result_df['permutation_p_value'] < 0.001).sum()} "
            f"/ {len(result_df)}"
        )

    if skipped:

        print("\n" + "=" * 80)
        print("SKIPPED CONDITIONS")
        print("=" * 80)

        for item in skipped:
            print(
                f'{item["category"]:8s} '
                f'{item["corruption"]:20s} '
                f's{item["severity"]}: '
                f'{item["reason"]}'
            )

            print(
                f'    {item["details"]}'
            )

    print("\n" + "=" * 80)
    print(f"Saved: {OUTPUT_CSV}")
    print("=" * 80)


if __name__ == "__main__":
    main()