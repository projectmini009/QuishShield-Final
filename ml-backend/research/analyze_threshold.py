
import os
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
    "selected_validation_model.joblib"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "training models",
    "combined_group_experiment",
    "threshold_comparison.csv"
)


def main():

    print("Loading validation data...")

    split_df = pd.read_csv(SPLIT_FILE)

    validation_df = split_df[
        split_df["split"] == "validation"
    ].copy()

    print("Validation rows:", len(validation_df))

    print("\nLoading validation model...")

    artifact = joblib.load(MODEL_FILE)

    # The saved file may contain either a Pipeline directly
    # or a dictionary containing the model and metadata.
    if isinstance(artifact, dict):

        model = artifact["model"]

        feature_names = artifact.get("feature_names")

        if feature_names is None:
            raise ValueError(
                "Feature names were not found in the model artifact."
            )

    else:

        model = artifact

        # Recover the feature names from the dataset.
        excluded_columns = [
            "URL",
            "url",
            "hostname",
            "source",
            "label",
            "Label",
            "ClassLabel",
            "split"
        ]

        feature_names = [
            column
            for column in validation_df.columns
            if column not in excluded_columns
        ]

    X_val = validation_df[feature_names]
    y_val = validation_df["label"]

    print("Model loaded:", type(model).__name__)
    print("Number of features:", len(feature_names))

    print("\nCalculating phishing probabilities...")

    probabilities = model.predict_proba(X_val)

    # The model uses:
    # 0 = phishing
    # 1 = legitimate
    classes = list(model.classes_)

    if 0 not in classes:
        raise ValueError(
            "Phishing class 0 was not found in the model classes."
        )

    phishing_index = classes.index(0)

    phishing_probabilities = probabilities[:, phishing_index]

    y_true = (y_val == 0).astype(int)

    thresholds = [
        0.10, 0.15, 0.20, 0.25, 0.30,
        0.35, 0.40, 0.45, 0.50, 0.55, 0.60
    ]

    results = []

    print("\nEvaluating thresholds...\n")

    for threshold in thresholds:

        predictions = (
            phishing_probabilities >= threshold
        ).astype(int)

        accuracy = accuracy_score(y_true, predictions)

        precision = precision_score(
            y_true, predictions, zero_division=0
        )

        recall = recall_score(
            y_true, predictions, zero_division=0
        )

        f1 = f1_score(
            y_true, predictions, zero_division=0
        )

        tn, fp, fn, tp = confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).ravel()

        results.append({
            "threshold": threshold,
            "accuracy": accuracy,
            "phishing_precision": precision,
            "phishing_recall": recall,
            "phishing_f1": f1,
            "true_positives": tp,
            "false_negatives": fn,
            "false_positives": fp,
            "true_negatives": tn
        })

        print(
            f"Threshold: {threshold:.2f} | "
            f"Accuracy: {accuracy:.4f} | "
            f"Precision: {precision:.4f} | "
            f"Recall: {recall:.4f} | "
            f"F1: {f1:.4f} | "
            f"FN: {fn} | FP: {fp}"
        )

    results_df = pd.DataFrame(results)

    results_df.to_csv(OUTPUT_FILE, index=False)

    print("\nThreshold comparison saved to:")
    print(OUTPUT_FILE)

    print("\nBest threshold by phishing F1:")

    best_row = results_df.loc[
        results_df["phishing_f1"].idxmax()
    ]

    print(best_row.to_string())


if __name__ == "__main__":
    main()
