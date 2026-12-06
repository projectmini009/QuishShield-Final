
import sys
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_DIR))

from train_model import extract_url_features


DATA_PATH = BACKEND_DIR / "combined_group_split.csv"

MODEL_PATH = (
    BACKEND_DIR
    / "training models"
    / "combined_group_experiment"
    / "selected_grouped_model.joblib"
)

OUTPUT_DIR = (
    BACKEND_DIR
    / "research"
    / "risk_engine"
    / "model_refinement_experiments"
    / "digit_ratio_rounding_test"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.45

print("\nQUISHSHIELD — DIGIT RATIO ROUNDING EXPERIMENT")
print("=" * 60)

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
features = artifact["feature_names"]

# Load validation records only
df = pd.read_csv(DATA_PATH)

df = df[df["split"] == "validation"].copy()
df = df.reset_index(drop=True)

stored = df[features].apply(
    pd.to_numeric, errors="coerce"
)

# Re-extract features from original URLs
extracted_records = [
    extract_url_features(url)
    for url in df["URL"]
]

extracted = pd.DataFrame(
    extracted_records,
    columns=features
).apply(
    pd.to_numeric, errors="coerce"
)

stored_array = stored.to_numpy(dtype=float)
labels = df["label"].to_numpy(dtype=int)

class_zero_index = list(model.classes_).index(0)

def exact_mismatch_count(left, right):
    left_array = np.asarray(left, dtype=float)
    right_array = np.asarray(right, dtype=float)

    equal = (
        (left_array == right_array)
        | (np.isnan(left_array) & np.isnan(right_array))
    )

    return int((~equal).sum())


def evaluate(name, candidate):

    candidate_array = candidate.to_numpy(dtype=float)

    mismatch_cells = exact_mismatch_count(
        stored_array,
        candidate_array
    )

    mismatch_rows = int(
        np.sum(
            ~np.all(
                (stored_array == candidate_array)
                | (
                    np.isnan(stored_array)
                    & np.isnan(candidate_array)
                ),
                axis=1
            )
        )
    )

    probabilities = model.predict_proba(
        candidate
    )[:, class_zero_index]

    predictions = probabilities >= THRESHOLD

    actual_phishing = labels == 0
    actual_legitimate = labels == 1

    fp = int(np.sum(actual_legitimate & predictions))
    fn = int(np.sum(actual_phishing & ~predictions))

    # Compare against predictions from stored validation features
    stored_probabilities = model.predict_proba(
        stored
    )[:, class_zero_index]

    stored_predictions = stored_probabilities >= THRESHOLD

    prediction_disagreements = int(
        np.sum(predictions != stored_predictions)
    )

    return {
        "representation": name,
        "feature_mismatch_cells": mismatch_cells,
        "rows_with_feature_mismatch": mismatch_rows,
        "prediction_disagreements_vs_stored": prediction_disagreements,
        "false_positives": fp,
        "false_negatives": fn,
        "false_positive_rate": (
            fp / int(actual_legitimate.sum())
        ),
    }


results = []

# Original feature extraction
results.append(
    evaluate("Original extraction", extracted)
)

# Test rounding only digit_ratio
for decimals in [17, 16, 15, 14]:

    candidate = extracted.copy()

    candidate["digit_ratio"] = (
        candidate["digit_ratio"].round(decimals)
    )

    results.append(
        evaluate(
            f"digit_ratio rounded to {decimals} decimals",
            candidate
        )
    )

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "rounding_comparison.csv",
    index=False
)

print("\nROUNDING COMPARISON")
print(results_df.to_string(index=False))

# Inspect the YouTube URL specifically
target_url = "https://www.youtube.com/shorts/78FQt1Lk-eA"

target_index = df.index[df["URL"] == target_url].tolist()

if target_index:

    i = target_index[0]

    print("\nYOUTUBE URL CHECK")
    print("Stored digit_ratio:", repr(stored.iloc[i]["digit_ratio"]))
    print("Extracted digit_ratio:", repr(extracted.iloc[i]["digit_ratio"]))

    for decimals in [17, 16, 15, 14]:
        value = round(
            float(extracted.iloc[i]["digit_ratio"]),
            decimals
        )
        print(
            f"Rounded to {decimals} decimals:",
            repr(value)
        )

else:
    print("\nTarget YouTube URL not found.")

print("\nResults saved to:")
print(OUTPUT_DIR)

print("\nProduction model unchanged.")
print("Frozen test partition not used.")
