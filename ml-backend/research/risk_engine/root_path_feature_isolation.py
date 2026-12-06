
from pathlib import Path
import sys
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

RESULTS_PATH = (
    BACKEND_DIR
    / "research"
    / "risk_engine"
    / "validation_false_positive_results"
    / "trailing_slash_sensitivity.csv"
)

OUTPUT_PATH = (
    BACKEND_DIR
    / "research"
    / "risk_engine"
    / "validation_false_positive_results"
    / "root_path_feature_isolation.csv"
)

FEATURES_TO_TEST = [
    "url_length",
    "path_length",
    "special_char_count",
    "slash_count",
]

THRESHOLD = 0.45


def main():
    print("\nQUISHSHIELD — ROOT PATH FEATURE ISOLATION")
    print("=" * 70)

    records = pd.read_csv(RESULTS_PATH)

    # Select root URLs only
    records = records[
        records["original_path"].astype(str) == "/"
    ].copy()

    print(f"\nRoot URL records: {len(records)}")

    if records.empty:
        print("No root URL records found.")
        return

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    feature_names = artifact["feature_names"]

    phishing_index = list(model.classes_).index(0)

    output_rows = []

    for _, record in records.iterrows():
        url = record["URL"]

        original_features = extract_url_features(url)

        # Original feature vector
        base = pd.DataFrame(
            [original_features]
        ).reindex(columns=feature_names, fill_value=0)

        baseline_probability = model.predict_proba(
            base
        )[0, phishing_index]

        # Remove trailing slash only for the feature reference
        modified_url = record["modified_URL"]
        modified_features = extract_url_features(modified_url)

        # Individual feature substitutions
        for feature in FEATURES_TO_TEST:
            synthetic = original_features.copy()

            synthetic[feature] = modified_features[feature]

            X = pd.DataFrame(
                [synthetic]
            ).reindex(columns=feature_names, fill_value=0)

            probability = model.predict_proba(
                X
            )[0, phishing_index]

            output_rows.append({
                "URL": url,
                "experiment": f"Only {feature} changed",
                "feature": feature,
                "original_probability": baseline_probability,
                "synthetic_probability": probability,
                "probability_change": (
                    probability - baseline_probability
                ),
            })

        # All four features changed together
        combined = original_features.copy()

        for feature in FEATURES_TO_TEST:
            combined[feature] = modified_features[feature]

        X_combined = pd.DataFrame(
            [combined]
        ).reindex(columns=feature_names, fill_value=0)

        combined_probability = model.predict_proba(
            X_combined
        )[0, phishing_index]

        output_rows.append({
            "URL": url,
            "experiment": "All four features changed",
            "feature": "combined",
            "original_probability": baseline_probability,
            "synthetic_probability": combined_probability,
            "probability_change": (
                combined_probability - baseline_probability
            ),
        })

    results = pd.DataFrame(output_rows)
    results.to_csv(OUTPUT_PATH, index=False)

    print("\nAVERAGE FEATURE EFFECT ACROSS ROOT URLS")
    print("-" * 70)

    summary = results.groupby("experiment").agg(
        records=("URL", "count"),
        average_original=("original_probability", "mean"),
        average_synthetic=("synthetic_probability", "mean"),
        average_change=("probability_change", "mean"),
        minimum_change=("probability_change", "min"),
        maximum_change=("probability_change", "max"),
    )

    print(summary.round(4).to_string())

    print("\nINDIVIDUAL ROOT URL RESULTS")
    print("-" * 70)

    for url, group in results.groupby("URL"):
        print(f"\nURL: {url}")

        for _, row in group.iterrows():
            print(
                f"{row['experiment']}: "
                f"{row['synthetic_probability']:.4f} "
                f"({row['probability_change']:+.4f})"
            )

    print("\nEXPERIMENT COMPLETED")
    print(f"Saved report: {OUTPUT_PATH}")
    print("Only synthetic feature substitutions were tested.")
    print("Production model and threshold were not modified.")
    print("Frozen test partition was not used.")


if __name__ == "__main__":
    main()
