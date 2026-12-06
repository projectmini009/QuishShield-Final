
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
    / "path_length_decision_boundary.csv"
)

THRESHOLD = 0.45

PATH_LENGTH_VALUES = [0, 1, 2, 3, 5, 10]


def main():
    print("\nQUISHSHIELD — PATH LENGTH DECISION BOUNDARY")
    print("=" * 75)

    records = pd.read_csv(RESULTS_PATH)

    # Root URLs only
    records = records[
        records["original_path"].astype(str) == "/"
    ].copy()

    print(f"\nRoot URL records: {len(records)}")

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    feature_names = artifact["feature_names"]

    phishing_index = list(model.classes_).index(0)

    results = []

    for _, record in records.iterrows():
        url = record["URL"]
        original_features = extract_url_features(url)

        for path_length in PATH_LENGTH_VALUES:
            synthetic_features = original_features.copy()

            # Change exactly one feature
            synthetic_features["path_length"] = path_length

            X = pd.DataFrame(
                [synthetic_features]
            ).reindex(
                columns=feature_names,
                fill_value=0
            )

            probability = model.predict_proba(
                X
            )[0, phishing_index]

            results.append({
                "URL": url,
                "path_length": path_length,
                "phishing_probability": probability,
                "prediction": (
                    "Phishing"
                    if probability >= THRESHOLD
                    else "Legitimate"
                )
            })

    output = pd.DataFrame(results)
    output.to_csv(OUTPUT_PATH, index=False)

    print("\nAVERAGE PROBABILITY BY PATH LENGTH")
    print("-" * 75)

    summary = output.groupby("path_length").agg(
        average_probability=("phishing_probability", "mean"),
        minimum_probability=("phishing_probability", "min"),
        maximum_probability=("phishing_probability", "max"),
        phishing_predictions=(
            "prediction",
            lambda values: (values == "Phishing").sum()
        ),
        legitimate_predictions=(
            "prediction",
            lambda values: (values == "Legitimate").sum()
        )
    )

    print(summary.round(4).to_string())

    print("\nINDIVIDUAL URL RESULTS")
    print("-" * 75)

    for url, group in output.groupby("URL"):
        print(f"\n{url}")

        for _, row in group.iterrows():
            print(
                f"path_length={row['path_length']:>2}: "
                f"{row['phishing_probability']:.4f} "
                f"({row['prediction']})"
            )

    print("\nEXPERIMENT COMPLETED")
    print(f"Saved report: {OUTPUT_PATH}")
    print("Only synthetic path_length values were tested.")
    print("All other features were held constant per URL.")
    print("Production model and threshold were not modified.")
    print("Frozen test partition was not used.")


if __name__ == "__main__":
    main()
