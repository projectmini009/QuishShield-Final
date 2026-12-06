
import sys
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_DIR))

from train_model import extract_url_features


# Paths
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
    / "feature_parity_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.45

print("\nQUISHSHIELD — VALIDATION FEATURE PARITY AUDIT")
print("=" * 60)

# Load exact production model and feature order
artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
features = artifact["feature_names"]

# Load validation records only
columns = ["URL", "label", "source", "split"] + features

df = pd.read_csv(
    DATA_PATH,
    usecols=columns
)

df = df[df["split"] == "validation"].copy()
df.reset_index(drop=True, inplace=True)

print("Validation records:", len(df))
print("Features checked:", len(features))

# Matrix 1: features already stored in the split CSV
stored = df[features].apply(
    pd.to_numeric, errors="coerce"
).to_numpy(dtype=float)

# Matrix 2: features extracted again from the original URLs
extracted_records = [
    extract_url_features(url)
    for url in df["URL"]
]

extracted_df = pd.DataFrame(
    extracted_records,
    columns=features
)

extracted = extracted_df.apply(
    pd.to_numeric, errors="coerce"
).to_numpy(dtype=float)

# Compare feature matrices
close = np.isclose(
    stored,
    extracted,
    rtol=1e-9,
    atol=1e-9,
    equal_nan=True
)

row_mismatch = ~close.all(axis=1)

feature_report = []

for index, feature in enumerate(features):

    mismatch_count = int((~close[:, index]).sum())

    feature_report.append({
        "feature": feature,
        "mismatched_rows": mismatch_count,
        "mismatch_percentage": (
            mismatch_count / len(df) * 100
        ),
    })

feature_report_df = pd.DataFrame(feature_report)

feature_report_df.sort_values(
    "mismatched_rows",
    ascending=False,
    inplace=True
)

feature_report_df.to_csv(
    OUTPUT_DIR / "feature_parity_by_feature.csv",
    index=False
)

# Predict using both feature representations
class_zero_index = list(model.classes_).index(0)

stored_prob = model.predict_proba(
    pd.DataFrame(stored, columns=features)
)[:, class_zero_index]

extracted_prob = model.predict_proba(
    pd.DataFrame(extracted, columns=features)
)[:, class_zero_index]

stored_prediction = stored_prob >= THRESHOLD
extracted_prediction = extracted_prob >= THRESHOLD

labels = df["label"].to_numpy(dtype=int)

# False positives: legitimate actual label 1 predicted phishing
stored_fp = (labels == 1) & stored_prediction
extracted_fp = (labels == 1) & extracted_prediction

stored_fn = (labels == 0) & (~stored_prediction)
extracted_fn = (labels == 0) & (~extracted_prediction)

# Save rows with feature differences
mismatch_rows = df.loc[
    row_mismatch,
    ["URL", "source", "label"]
].copy()

mismatch_rows["different_feature_count"] = (
    (~close).sum(axis=1)[row_mismatch]
)

mismatch_rows.to_csv(
    OUTPUT_DIR / "feature_parity_mismatched_rows.csv",
    index=False
)

# Save prediction disagreements
prediction_disagreement = (
    stored_prediction != extracted_prediction
)

disagreement_df = df.loc[
    prediction_disagreement,
    ["URL", "source", "label"]
].copy()

disagreement_df["stored_probability"] = (
    stored_prob[prediction_disagreement]
)

disagreement_df["extracted_probability"] = (
    extracted_prob[prediction_disagreement]
)

disagreement_df.to_csv(
    OUTPUT_DIR / "prediction_disagreements.csv",
    index=False
)

# Summary
summary = {
    "validation_rows": len(df),
    "features_checked": len(features),
    "rows_with_feature_mismatches": int(row_mismatch.sum()),
    "total_feature_cell_mismatches": int((~close).sum()),
    "prediction_disagreements": int(
        prediction_disagreement.sum()
    ),
    "stored_features_false_positives": int(stored_fp.sum()),
    "extracted_features_false_positives": int(extracted_fp.sum()),
    "stored_features_false_negatives": int(stored_fn.sum()),
    "extracted_features_false_negatives": int(extracted_fn.sum()),
    "threshold": THRESHOLD,
    "production_model_modified": False,
    "frozen_test_used": False,
}

with open(
    OUTPUT_DIR / "parity_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

print("\nFEATURE CONSISTENCY")
print("Rows with mismatched features:", row_mismatch.sum())
print("Total mismatched feature cells:", (~close).sum())

print("\nFEATURES WITH MOST MISMATCHES")
print(feature_report_df.head(10).to_string(index=False))

print("\nPREDICTION COMPARISON")
print("Stored-feature false positives:", stored_fp.sum())
print("Extracted-feature false positives:", extracted_fp.sum())
print("Stored-feature false negatives:", stored_fn.sum())
print("Extracted-feature false negatives:", extracted_fn.sum())
print("Prediction disagreements:", prediction_disagreement.sum())

print("\nResults saved to:")
print(OUTPUT_DIR)

print("\nProduction model unchanged.")
print("Frozen test partition not used.")
