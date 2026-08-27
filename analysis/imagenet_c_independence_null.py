#!/usr/bin/env python3
"""
Compute the ImageNet-C independence null for universal wrongness.

For each ImageNet-C condition, the participating model set is taken directly
from the Tier-3 wrongness JSON. The independent null is

    P(all models wrong) = product_m e_m

where e_m is the error rate of participating model m on that condition.

This script does NOT infer or substitute missing model sets. Conditions for
which an error rate is unavailable are skipped and reported explicitly.

Inputs
------
data/c_slim_tier3_wrongness.json
data/c_slim_tier3_wrongness_drive2.json
data/c_model_error_rates_drive_1.csv
data/c_model_error_rates_drive_2.csv

Output
------
data/imagenet_c_independence_null.csv
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

TIER3_FILES = [
    ROOT / "data" / "c_slim_tier3_wrongness.json",
    ROOT / "data" / "c_slim_tier3_wrongness_drive2.json",
]

ERROR_RATE_FILES = [
    ROOT / "data" / "c_model_error_rates_drive_1.csv",
    ROOT / "data" / "c_model_error_rates_drive_2.csv",
]

OUTPUT_CSV = ROOT / "data" / "imagenet_c_independence_null.csv"


# ---------------------------------------------------------------------
# Model-name mapping
#
# Tier-3 JSON uses these names directly. Error-rate CSV columns use
# "<model>_error_rate".
# ---------------------------------------------------------------------

MODEL_COLUMNS = {
    "resnet50": "resnet50_error_rate",
    "resnet50_v2": "resnet50_v2_error_rate",
    "resnet101": "resnet101_error_rate",
    "convnext_tiny": "convnext_tiny_error_rate",
    "convnext_small": "convnext_small_error_rate",
    "efficientnet_b0": "efficientnet_b0_error_rate",
    "efficientnet_b4": "efficientnet_b4_error_rate",
    "vit_b_16": "vit_b_16_error_rate",
    "vit_b_16_swag": "vit_b_16_swag_error_rate",
    "swin_t": "swin_t_error_rate",
    "maxvit_t": "maxvit_t_error_rate",
    "vit_l_16": "vit_l_16_error_rate",
}


# ---------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------

def load_tier3():
    """Load and concatenate Tier-3 JSON files."""
    all_entries = []

    for path in TIER3_FILES:
        if not path.exists():
            print(f"WARNING: missing Tier-3 file: {path}")
            continue

        with open(path, "r") as f:
            entries = json.load(f)

        print(f"Loaded {len(entries):3d} Tier-3 entries from {path.name}")
        all_entries.extend(entries)

    return all_entries


def load_error_rates():
    """Load and concatenate model error-rate CSV files."""
    frames = []

    for path in ERROR_RATE_FILES:
        if not path.exists():
            print(f"WARNING: missing error-rate file: {path}")
            continue

        df = pd.read_csv(path)

        print(
            f"Loaded {len(df):3d} error-rate rows from {path.name}"
        )

        frames.append(df)

    if not frames:
        raise FileNotFoundError("No error-rate CSV files found.")

    rates = pd.concat(frames, ignore_index=True)

    # Check that condition identifiers are unique.
    key = ["category", "corruption", "severity"]

    duplicates = rates.duplicated(key, keep=False)

    if duplicates.any():
        print("\nWARNING: duplicate error-rate conditions detected:")
        print(
            rates.loc[
                duplicates,
                key
            ].drop_duplicates().to_string(index=False)
        )

        # Prefer the first occurrence only after warning.
        rates = rates.drop_duplicates(key, keep="first")

    return rates


# ---------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------

def main():

    print("=" * 80)
    print("ImageNet-C Independence Null Analysis")
    print("=" * 80)

    tier3 = load_tier3()
    rates = load_error_rates()

    print()
    print(f"Total Tier-3 entries:       {len(tier3)}")
    print(f"Total error-rate conditions: {len(rates)}")

    # Convert error-rate table into dictionary keyed by condition.
    key_cols = ["category", "corruption", "severity"]

    rate_lookup = {}

    for _, row in rates.iterrows():
        key = (
            row["category"],
            row["corruption"],
            int(row["severity"]),
        )
        rate_lookup[key] = row

    results = []
    skipped = []

    # Keep track of duplicate Tier-3 conditions.
    seen_conditions = set()

    for entry in tier3:

        category = entry["category"]
        corruption = entry["corruption"]
        severity = int(entry["severity"])

        key = (category, corruption, severity)

        if key in seen_conditions:
            print(
                f"WARNING: duplicate Tier-3 condition encountered: "
                f"{category}/{corruption}/s{severity}"
            )

        seen_conditions.add(key)

        participating_models = list(entry["models"])
        n_models_tier3 = int(entry["n_models"])
        n_samples = int(entry["n_samples"])

        # -------------------------------------------------------------
        # Validate Tier-3 model count.
        # -------------------------------------------------------------

        if len(participating_models) != n_models_tier3:
            skipped.append({
                "category": category,
                "corruption": corruption,
                "severity": severity,
                "reason": (
                    f"Tier-3 model-count mismatch: "
                    f"n_models={n_models_tier3}, "
                    f"len(models)={len(participating_models)}"
                ),
            })
            continue

        # -------------------------------------------------------------
        # Find corresponding model error rates.
        # -------------------------------------------------------------

        if key not in rate_lookup:
            skipped.append({
                "category": category,
                "corruption": corruption,
                "severity": severity,
                "reason": "No matching error-rate row",
            })
            continue

        rate_row = rate_lookup[key]

        missing_models = []
        model_errors = {}

        for model in participating_models:

            if model not in MODEL_COLUMNS:
                missing_models.append(
                    f"{model} [unknown model mapping]"
                )
                continue

            column = MODEL_COLUMNS[model]

            if column not in rate_row.index:
                missing_models.append(
                    f"{model} [missing column {column}]"
                )
                continue

            value = rate_row[column]

            if pd.isna(value):
                missing_models.append(
                    f"{model} [NaN]"
                )
                continue

            value = float(value)

            if not (0.0 <= value <= 1.0):
                missing_models.append(
                    f"{model} [invalid error rate {value}]"
                )
                continue

            model_errors[model] = value

        # -------------------------------------------------------------
        # Skip if we cannot reproduce the exact participating model set.
        # -------------------------------------------------------------

        if missing_models:
            skipped.append({
                "category": category,
                "corruption": corruption,
                "severity": severity,
                "reason": (
                    "Missing/invalid error rates for: "
                    + ", ".join(missing_models)
                ),
            })
            continue

        if len(model_errors) != n_models_tier3:
            skipped.append({
                "category": category,
                "corruption": corruption,
                "severity": severity,
                "reason": (
                    f"Expected {n_models_tier3} model error rates, "
                    f"found {len(model_errors)}"
                ),
            })
            continue

        # -------------------------------------------------------------
        # Observed universal wrongness.
        # -------------------------------------------------------------

        observed_count = int(entry["n_universal_wrong"])
        observed_fraction = observed_count / n_samples

        # -------------------------------------------------------------
        # Independent null:
        #
        #     P(all wrong) = product_m e_m
        #
        # Compute using log-space for numerical stability.
        # -------------------------------------------------------------

        errors = np.array(
            list(model_errors.values()),
            dtype=float
        )

        if np.any(errors <= 0.0):
            independent_null = 0.0
        else:
            log_null = float(np.sum(np.log(errors)))
            independent_null = float(np.exp(log_null))

        # -------------------------------------------------------------
        # Enrichment.
        # -------------------------------------------------------------

        if independent_null > 0.0:
            enrichment_ratio = (
                observed_fraction / independent_null
            )
        else:
            enrichment_ratio = np.inf

        results.append({
            "category": category,
            "corruption": corruption,
            "severity": severity,
            "n_models": n_models_tier3,
            "n_samples": n_samples,
            "observed_universal_count": observed_count,
            "observed_universal_fraction": observed_fraction,
            "observed_universal_percent": 100.0 * observed_fraction,
            "mean_model_error": float(np.mean(errors)),
            "min_model_error": float(np.min(errors)),
            "max_model_error": float(np.max(errors)),
            "independent_null_fraction": independent_null,
            "independent_null_percent": 100.0 * independent_null,
            "excess_fraction": (
                observed_fraction - independent_null
            ),
            "enrichment_ratio": enrichment_ratio,
        })

    # -----------------------------------------------------------------
    # Output
    # -----------------------------------------------------------------

    result_df = pd.DataFrame(results)

    if not result_df.empty:
        result_df = result_df.sort_values(
            ["category", "corruption", "severity"]
        ).reset_index(drop=True)

    result_df.to_csv(OUTPUT_CSV, index=False)

    # -----------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------

    print("\n" + "=" * 80)
    print("RESULT SUMMARY")
    print("=" * 80)

    print(f"Conditions processed: {len(result_df)}")
    print(f"Conditions skipped:   {len(skipped)}")

    if not result_df.empty:
        print("\nProcessed conditions by category:")
        print(
            result_df["category"]
            .value_counts()
            .sort_index()
            .to_string()
        )

        print("\nProcessed conditions by model count:")
        print(
            result_df["n_models"]
            .value_counts()
            .sort_index()
            .to_string()
        )

        print("\nObserved vs independent null:")
        display_cols = [
            "category",
            "corruption",
            "severity",
            "n_models",
            "observed_universal_percent",
            "independent_null_percent",
            "enrichment_ratio",
        ]

        print(
            result_df[display_cols]
            .to_string(index=False)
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

    print("\n" + "=" * 80)
    print(f"Saved: {OUTPUT_CSV}")
    print("=" * 80)


if __name__ == "__main__":
    main()