
import sys
from pathlib import Path
from decimal import Decimal, ROUND_DOWN

import numpy as np
import pandas as pd
import joblib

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

FEATURES = [
    "url_length", "hostname_length", "path_length",
    "query_length", "subdomain_count", "is_https",
    "is_ip_address", "digit_count", "digit_ratio",
    "special_char_count", "at_symbol_count",
    "hyphen_count", "dot_count", "slash_count",
    "question_mark_count", "equals_count",
    "ampersand_count", "percent_encoding_count",
    "has_punycode", "has_suspicious_term",
    "hostname_has_double_dot", "hostname_has_hyphen",
    "https_token_in_hostname",
]

THRESHOLD = 0.45
QUANTUM = Decimal("0.0000000000000001")

print("\nQUISHSHIELD — DIGIT RATIO TRUNCATION TEST")
print("=" * 60)

# Load validation records only for evaluation
df = pd.read_csv(DATA_PATH)
df = df[df["split"] == "validation"].copy()
df = df.reset_index(drop=True)

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
feature_names = artifact["feature_names"]

stored = df[feature_names].apply(
    pd.to_numeric, errors="coerce"
)

records = [
    extract_url_features(url)
    for url in df["URL"]
]

extracted = pd.DataFrame(
    records, columns=feature_names
).apply(
    pd.to_numeric, errors="coerce"
)

# Truncate digit_ratio to 16 decimal places
def truncate_16(value):
    if pd.isna(value):
        return np.nan

    result = Decimal(str(float(value))).quantize(
        QUANTUM,
        rounding=ROUND_DOWN
    )

    return float(result)

truncated = extracted.copy()

truncated["digit_ratio"] = (
    truncated["digit_ratio"].apply(truncate_16)
)

# Exact feature comparison
stored_array = stored.to_numpy(dtype=float)
truncated_array = truncated.to_numpy(dtype=float)

equal = (
    (stored_array == truncated_array)
    | (
        np.isnan(stored_array)
        & np.isnan(truncated_array)
    )
)

mismatch_cells = int((~equal).sum())
mismatch_rows = int((~equal).any(axis=1).sum())

# Production-model predictions
classes = list(model.classes_)
phishing_index = classes.index(0)

def evaluate(frame):
    probabilities = model.predict_proba(frame)[:, phishing_index]
    predictions = (probabilities >= THRESHOLD).astype(int)

    actual = df["label"].to_numpy(dtype=int)

    false_positives = int(
        ((actual == 1) & (predictions == 1)).sum()
    )
    false_negatives = int(
        ((actual == 0) & (predictions == 0)).sum()
    )

    legitimate_count = int((actual == 1).sum())

    return {
        "probabilities": probabilities,
        "predictions": predictions,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "fpr": false_positives / legitimate_count,
    }

stored_result = evaluate(stored)
truncated_result = evaluate(truncated)

disagreements = int(
    (
        stored_result["predictions"]
        != truncated_result["predictions"]
    ).sum()
)

print("\nTRUNCATION RESULTS")
print("Validation rows:", len(df))
print("Remaining feature mismatch cells:", mismatch_cells)
print("Rows with feature mismatches:", mismatch_rows)
print("Prediction disagreements vs stored:", disagreements)
print("False positives:", truncated_result["false_positives"])
print("False negatives:", truncated_result["false_negatives"])
print(
    "False-positive rate:",
    f"{truncated_result['fpr']:.6%}"
)

# Compare sample values
print("\nSAMPLE DIGIT RATIO VALUES")

for url in [
    "https://www.youtube.com/shorts/78FQt1Lk-eA",
    "https://rfde-107a7.web.app/",
    "https://fb-business-appeal-57a8f.firebaseapp.com/",
]:
    matches = df.index[df["URL"] == url].tolist()

    if matches:
        i = matches[0]
        print("\n", url)
        print("Stored:    ", repr(stored.iloc[i]["digit_ratio"]))
        print("Extracted: ", repr(extracted.iloc[i]["digit_ratio"]))
        print("Truncated: ", repr(truncated.iloc[i]["digit_ratio"]))

# Save diagnostic output
output_dir = (
    BACKEND_DIR
    / "research"
    / "risk_engine"
    / "model_refinement_experiments"
    / "digit_ratio_truncation_test"
)
output_dir.mkdir(parents=True, exist_ok=True)

report = df[["URL", "label"]].copy()
report["stored_probability"] = stored_result["probabilities"]
report["truncated_probability"] = truncated_result["probabilities"]
report["stored_prediction"] = stored_result["predictions"]
report["truncated_prediction"] = truncated_result["predictions"]
report["prediction_disagreement"] = (
    report["stored_prediction"]
    != report["truncated_prediction"]
)

report.to_csv(
    output_dir / "truncation_validation_comparison.csv",
    index=False
)

print("\nSaved comparison to:", output_dir)
print("Production model unchanged.")
print("Frozen test partition not used.")
