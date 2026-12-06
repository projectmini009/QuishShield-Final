
import os
import json
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SPLIT_FILE = os.path.join(BASE_DIR, "combined_group_split.csv")

MODEL_FILE = os.path.join(
    BASE_DIR,
    "training models",
    "combined_group_experiment",
    "selected_grouped_model.joblib"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "training models",
    "combined_group_experiment"
)

THRESHOLD = 0.45


def main():

    print("Loading untouched test data...")

    df = pd.read_csv(SPLIT_FILE)

    test_df = df[df["split"] == "test"].copy()

    print("Test rows:", len(test_df))

    print("\nLoading final trained model...")

    artifact = joblib.load(MODEL_FILE)

    if isinstance(artifact, dict):
        model = artifact["model"]
        feature_names = artifact["feature_names"]
    else:
        raise ValueError(
            "Expected the final model artifact to be a dictionary."
        )

    print("Model:", type(model).__name__)
    print("Features:", len(feature_names))

    X_test = test_df[feature_names]
    y_test = (test_df["label"] == 0).astype(int)

    print("\nGenerating phishing probabilities...")

    probabilities = model.predict_proba(X_test)

    classes = list(model.classes_)
    phishing_index = classes.index(0)

    phishing_probabilities = probabilities[:, phishing_index]

    predictions = (
        phishing_probabilities >= THRESHOLD
    ).astype(int)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    results = {
        "model": type(model).__name__,
        "threshold": THRESHOLD,
        "test_samples": len(test_df),
        "accuracy": accuracy,
        "phishing_precision": precision,
        "phishing_recall": recall,
        "phishing_f1": f1,
        "true_positives": int(tp),
        "false_negatives": int(fn),
        "false_positives": int(fp),
        "true_negatives": int(tn)
    }

    print("\n========== FINAL TEST RESULTS ==========")

    for key, value in results.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    output_file = os.path.join(
        OUTPUT_DIR,
        "final_test_threshold_045.json"
    )

    with open(output_file, "w") as file:
        json.dump(results, file, indent=4)

    print("\nResults saved to:")
    print(output_file)

    print("\nIMPORTANT:")
    print("Do not adjust the threshold using these test results.")


if __name__ == "__main__":
    main()
