
import sys
from pathlib import Path
from decimal import Decimal, ROUND_DOWN

import numpy as np
import pandas as pd
import joblib

BACKEND_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_DIR))

from train_model import extract_url_features

MODEL_PATH = (
    BACKEND_DIR
    / "training models"
    / "combined_group_experiment"
    / "selected_grouped_model.joblib"
)

PHISHING_THRESHOLD = 0.45
QUANTUM = Decimal("0.0000000000000001")

TEST_URLS = [
    "https://www.youtube.com/shorts/78FQt1Lk-eA",
    "https://rfde-107a7.web.app/",
    "https://fb-business-appeal-57a8f.firebaseapp.com/",
    "https://example.com/",
    "https://www.google.com/",
    "https://www.google.com",
]


def normalize_digit_ratio(value):
    """Truncate digit_ratio to 16 decimal places."""
    if pd.isna(value):
        return np.nan

    return float(
        Decimal(str(float(value))).quantize(
            QUANTUM,
            rounding=ROUND_DOWN
        )
    )


def extract_normalized_features(url, feature_names):
    """Extract production features and normalize digit_ratio."""
    features = extract_url_features(url)

    if "digit_ratio" not in features:
        raise ValueError("digit_ratio feature is missing.")

    features["digit_ratio"] = normalize_digit_ratio(
        features["digit_ratio"]
    )

    return pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names
    )


def extract_raw_features(url, feature_names):
    """Extract features without normalization for comparison."""
    features = extract_url_features(url)

    return pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names
    )


def predict_phishing_probability(model, frame):
    classes = list(model.classes_)
    phishing_index = classes.index(0)

    return float(
        model.predict_proba(frame)[0][phishing_index]
    )


def get_verdict(probability):
    if probability >= PHISHING_THRESHOLD:
        return "Potential phishing — High Risk"

    return "Likely legitimate — Lower Risk"


print("\nQUISHSHIELD — INFERENCE WRAPPER TEST")
print("=" * 65)

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
feature_names = artifact["feature_names"]

print("Production model loaded:", artifact.get("selected_model"))
print("Feature count:", len(feature_names))
print("Threshold:", PHISHING_THRESHOLD)
print("Normalization: digit_ratio truncated to 16 decimal places")

print("\nPREDICTION COMPARISON")
print("-" * 65)

for url in TEST_URLS:

    raw_frame = extract_raw_features(url, feature_names)

    normalized_frame = extract_normalized_features(
        url, feature_names
    )

    raw_probability = predict_phishing_probability(
        model, raw_frame
    )

    normalized_probability = predict_phishing_probability(
        model, normalized_frame
    )

    raw_ratio = raw_frame.iloc[0]["digit_ratio"]
    normalized_ratio = normalized_frame.iloc[0]["digit_ratio"]

    print("\nURL:", url)
    print("Raw digit_ratio:", repr(raw_ratio))
    print("Normalized digit_ratio:", repr(normalized_ratio))

    print(
        "Raw phishing probability:",
        f"{raw_probability:.8f}"
    )

    print(
        "Normalized phishing probability:",
        f"{normalized_probability:.8f}"
    )

    print("Raw verdict:", get_verdict(raw_probability))
    print("Normalized verdict:", get_verdict(normalized_probability))

    print(
        "Prediction changed:",
        (raw_probability >= PHISHING_THRESHOLD)
        != (normalized_probability >= PHISHING_THRESHOLD)
    )

print("\nTEST COMPLETED")
print("Production model unchanged.")
print("app.py unchanged.")
print("Training, validation and test files unchanged.")
