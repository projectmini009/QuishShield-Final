
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "combined_group_split.csv"

MODEL_FILE = (
    BASE_DIR
    / "training models"
    / "combined_group_experiment"
    / "selected_grouped_model.joblib"
)

OUTPUT_DIR = (
    BASE_DIR
    / "training models"
    / "combined_group_experiment"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading test dataset...")
    df = pd.read_csv(DATA_FILE)

    # Load the selected HistGradientBoosting model.
    print("Loading selected model...")
    artifact = joblib.load(MODEL_FILE)

    model = artifact["model"]
    feature_names = artifact["feature_names"]

    # Use only the test portion.
    test_df = df[df["split"] == "test"].copy()

    X_test = test_df[feature_names]
    y_test = test_df["label"]

    print("Test URLs:", len(test_df))
    print("Model:", artifact["selected_model"])
    print("Features:", len(feature_names))

    # Predict labels.
    predictions = model.predict(X_test)

    # Get phishing probabilities.
    classifier = model.named_steps["classifier"]
    phishing_index = list(classifier.classes_).index(0)

    probabilities = model.predict_proba(X_test)
    phishing_scores = probabilities[:, phishing_index] * 100

    # Build results table.
    results = test_df[
        ["URL", "label", "hostname", "source"]
    ].copy()

    results["predicted_label"] = predictions
    results["phishing_probability_percent"] = phishing_scores

    results["actual_class"] = results["label"].map({
        0: "Phishing",
        1: "Legitimate"
    })

    results["predicted_class"] = results[
        "predicted_label"
    ].map({
        0: "Phishing",
        1: "Legitimate"
    })

    # Identify incorrect predictions.
    results["correct"] = (
        results["label"] == results["predicted_label"]
    )

    results["error_type"] = "Correct"

    # Actual phishing, predicted legitimate.
    results.loc[
        (results["label"] == 0)
        & (results["predicted_label"] == 1),
        "error_type"
    ] = "False Negative - Missed Phishing"

    # Actual legitimate, predicted phishing.
    results.loc[
        (results["label"] == 1)
        & (results["predicted_label"] == 0),
        "error_type"
    ] = "False Positive - Legitimate Flagged"

    # Separate error categories.
    false_negatives = results[
        results["error_type"] == "False Negative - Missed Phishing"
    ].copy()

    false_positives = results[
        results["error_type"] == "False Positive - Legitimate Flagged"
    ].copy()

    errors = results[results["correct"] == False].copy()

    # Save complete error files.
    errors.to_csv(
        OUTPUT_DIR / "all_misclassified_urls.csv",
        index=False
    )

    false_negatives.sort_values(
        "phishing_probability_percent"
    ).to_csv(
        OUTPUT_DIR / "missed_phishing_urls.csv",
        index=False
    )

    false_positives.sort_values(
        "phishing_probability_percent",
        ascending=False
    ).to_csv(
        OUTPUT_DIR / "legitimate_flagged_urls.csv",
        index=False
    )

    # Confusion matrix.
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print("\n========== ERROR ANALYSIS SUMMARY ==========")

    print("Correct predictions:", int(results["correct"].sum()))
    print("Incorrect predictions:", len(errors))

    print("\nFalse negatives (missed phishing):", len(false_negatives))
    print("False positives (legitimate flagged):", len(false_positives))

    print("\nConfusion matrix:")
    print("Rows = actual classes; columns = predicted classes")
    print(pd.DataFrame(
        matrix,
        index=["Actual Phishing", "Actual Legitimate"],
        columns=["Predicted Phishing", "Predicted Legitimate"]
    ))

    print("\n========== ERRORS BY DATASET SOURCE ==========")

    if len(errors) > 0:
        print(
            errors.groupby(
                ["source", "error_type"]
            ).size().to_string()
        )

    print("\n========== MISSED PHISHING EXAMPLES ==========")

    if len(false_negatives) > 0:
        print(
            false_negatives[
                [
                    "URL",
                    "source",
                    "phishing_probability_percent"
                ]
            ].head(15).to_string(index=False)
        )

    print("\n========== FALSE POSITIVE EXAMPLES ==========")

    if len(false_positives) > 0:
        print(
            false_positives[
                [
                    "URL",
                    "source",
                    "phishing_probability_percent"
                ]
            ].head(15).to_string(index=False)
        )

    print("\n========== SAVED FILES ==========")

    print("All errors:")
    print(OUTPUT_DIR / "all_misclassified_urls.csv")

    print("\nMissed phishing URLs:")
    print(OUTPUT_DIR / "missed_phishing_urls.csv")

    print("\nLegitimate URLs incorrectly flagged:")
    print(OUTPUT_DIR / "legitimate_flagged_urls.csv")

    print("\n========== ERROR ANALYSIS COMPLETE ==========")


if __name__ == "__main__":
    main()
