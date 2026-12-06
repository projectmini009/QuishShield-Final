
import sys
from pathlib import Path

import joblib
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_DIR))

from train_model import extract_url_features

MODEL_PATH = (
    BACKEND_DIR
    / "training models"
    / "combined_group_experiment"
    / "selected_grouped_model.joblib"
)

URL_WITHOUT_SLASH = "https://example.com"
URL_WITH_SLASH = "https://example.com/"

# Load the exact existing production artifact.
artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
feature_names = artifact["feature_names"]

# Extract both actual feature sets.
features_without = extract_url_features(URL_WITHOUT_SLASH)
features_with = extract_url_features(URL_WITH_SLASH)

def get_probability(features):
    row = pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names
    )

    probabilities = model.predict_proba(row)[0]
    phishing_index = list(model.classes_).index(0)

    return float(probabilities[phishing_index])

baseline_probability = get_probability(features_without)

print("\nQUISHSHIELD — MODEL FEATURE SENSITIVITY")
print("=" * 65)

print(f"Baseline URL: {URL_WITHOUT_SLASH}")
print(f"Baseline phishing probability: {baseline_probability:.6f}")

print("\nONE-FEATURE-AT-A-TIME SUBSTITUTIONS")
print("-" * 65)

changed_features = [
    name for name in feature_names
    if features_without[name] != features_with[name]
]

for name in changed_features:
    modified = features_without.copy()
    modified[name] = features_with[name]

    probability = get_probability(modified)

    print(f"\nFeature: {name}")
    print(f"  Original value: {features_without[name]}")
    print(f"  Substituted value: {features_with[name]}")
    print(f"  Phishing probability: {probability:.6f}")
    print(
        f"  Difference from baseline: "
        f"{probability - baseline_probability:+.6f}"
    )

full_probability = get_probability(features_with)

print("\nALL FOUR CHANGES COMBINED")
print("-" * 65)
print(f"URL: {URL_WITH_SLASH}")
print(f"Phishing probability: {full_probability:.6f}")
print(
    f"Difference from baseline: "
    f"{full_probability - baseline_probability:+.6f}"
)

print("\nDiagnostic completed.")
print("Production model and evaluation files were not modified.")
