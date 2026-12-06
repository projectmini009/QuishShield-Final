
from pathlib import Path
import sys
import json
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")

# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv"

OUTPUT_DIR = Path(__file__).resolve().parent / "experiment_results"
CONFUSION_DIR = OUTPUT_DIR / "confusion_matrices"

RANDOM_STATE = 42

# Dataset labels:
# 0 = Phishing
# 1 = Legitimate

PHISHING_LABEL = 0
LEGITIMATE_LABEL = 1


# --------------------------------------------------
# IMPORT EXISTING FEATURE EXTRACTOR
# --------------------------------------------------

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from train_model import extract_url_features


# --------------------------------------------------
# MODEL DEFINITIONS
# --------------------------------------------------

def create_models():

    models = {

        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )),
        ]),

        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", DecisionTreeClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )),
        ]),

        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=150,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),

        "Extra Trees": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", ExtraTreesClassifier(
                n_estimators=150,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),

        "Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                random_state=RANDOM_STATE,
            )),
        ]),

        "HistGradientBoosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.1,
                max_leaf_nodes=31,
                random_state=RANDOM_STATE,
            )),
        ]),

        "Linear SVM": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LinearSVC(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                max_iter=5000,
            )),
        ]),
    }

    return models


# --------------------------------------------------
# PHISHING SCORE
# --------------------------------------------------

def get_phishing_scores(model, X):

    classifier = model.named_steps["classifier"]

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(X)
        classes = list(classifier.classes_)

        return probabilities[:, classes.index(PHISHING_LABEL)]

    # LinearSVC has decision_function instead of predict_proba.
    # Its binary score is positive for classes_[1].
    # Since phishing is class 0, reverse the score.

    scores = model.decision_function(X)

    if len(classifier.classes_) != 2:
        raise ValueError("Expected a binary classification model.")

    if classifier.classes_[1] == PHISHING_LABEL:
        return scores

    return -scores


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate_model(model, X, y):

    predictions = model.predict(X)
    phishing_scores = get_phishing_scores(model, X)

    phishing_actual = (y == PHISHING_LABEL).astype(int)

    return {
        "accuracy": accuracy_score(y, predictions),

        "precision": precision_score(
            y,
            predictions,
            pos_label=PHISHING_LABEL,
            zero_division=0,
        ),

        "recall": recall_score(
            y,
            predictions,
            pos_label=PHISHING_LABEL,
            zero_division=0,
        ),

        "f1": f1_score(
            y,
            predictions,
            pos_label=PHISHING_LABEL,
            zero_division=0,
        ),

        "roc_auc": roc_auc_score(
            phishing_actual,
            phishing_scores,
        ),

        "pr_auc": average_precision_score(
            phishing_actual,
            phishing_scores,
        ),

        "predictions": predictions,
        "phishing_scores": phishing_scores,
    }


# --------------------------------------------------
# LOAD AND PREPARE DATASET
# --------------------------------------------------

def load_dataset():

    print("\nLoading dataset...")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    if not {"URL", "label"}.issubset(df.columns):
        raise ValueError(
            "Dataset must contain URL and label columns."
        )

    df = df[["URL", "label"]].dropna().copy()

    df["URL"] = df["URL"].astype(str).str.strip()

    df["label"] = pd.to_numeric(
        df["label"],
        errors="raise",
    ).astype(int)

    df = df[df["label"].isin([0, 1])]

    # Exclude identical URLs that have conflicting labels.
    label_counts = df.groupby("URL")["label"].nunique()

    conflicting_urls = label_counts[
        label_counts > 1
    ].index

    print("Conflicting URLs removed:", len(conflicting_urls))

    df = df[~df["URL"].isin(conflicting_urls)]

    # Keep only one occurrence of each exact URL.
    df = df.drop_duplicates(subset=["URL"])

    print("Clean dataset rows:", len(df))

    print("\nClass distribution:")
    print(
        df["label"]
        .value_counts()
        .sort_index()
        .rename(index={
            0: "Phishing",
            1: "Legitimate",
        })
    )

    print("\nExtracting 23 URL features...")

    feature_rows = df["URL"].map(
        extract_url_features
    ).tolist()

    X = pd.DataFrame(feature_rows)
    y = df["label"].reset_index(drop=True)

    if X.empty or X.shape[1] != 23:
        raise ValueError(
            f"Expected 23 URL features, got {X.shape[1]}"
        )

    print("Feature count:", X.shape[1])

    return X, y


# --------------------------------------------------
# SAVE CONFUSION MATRIX
# --------------------------------------------------

def save_confusion_matrix(name, y_true, predictions):

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    safe_name = (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    pd.DataFrame(
        matrix,
        index=["Actual Phishing", "Actual Legitimate"],
        columns=["Predicted Phishing", "Predicted Legitimate"],
    ).to_csv(
        CONFUSION_DIR / f"{safe_name}.csv"
    )

    plt.figure(figsize=(6, 5))

    plt.imshow(matrix)

    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.xticks(
        [0, 1],
        ["Phishing", "Legitimate"],
    )

    plt.yticks(
        [0, 1],
        ["Phishing", "Legitimate"],
    )

    for row in range(2):
        for col in range(2):
            plt.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
            )

    plt.tight_layout()

    plt.savefig(
        CONFUSION_DIR / f"{safe_name}.png",
        dpi=200,
    )

    plt.close()


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    CONFUSION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    X, y = load_dataset()

    # 60% training, 20% validation, 20% testing.

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_validation, X_test, y_validation, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    print("\nDATA SPLIT")
    print("Training:", len(X_train))
    print("Validation:", len(X_validation))
    print("Testing:", len(X_test))

    models = create_models()

    validation_results = []
    trained_models = {}

    print("\n======================================")
    print("STARTING SEVEN-MODEL COMPARISON")
    print("======================================")

    for name, model in models.items():

        print(f"\nTraining: {name}")

        start_time = time.perf_counter()

        model.fit(X_train, y_train)

        training_time = time.perf_counter() - start_time

        start_time = time.perf_counter()

        result = evaluate_model(
            model,
            X_validation,
            y_validation,
        )

        prediction_time = time.perf_counter() - start_time

        trained_models[name] = model

        validation_results.append({
            "Model": name,
            "Accuracy": result["accuracy"],
            "Precision": result["precision"],
            "Recall": result["recall"],
            "F1 Score": result["f1"],
            "ROC AUC": result["roc_auc"],
            "PR AUC": result["pr_auc"],
            "Training Time (seconds)": training_time,
            "Prediction Time (seconds)": prediction_time,
        })

        print(f"Accuracy:  {result['accuracy']:.4f}")
        print(f"Precision: {result['precision']:.4f}")
        print(f"Recall:    {result['recall']:.4f}")
        print(f"F1 Score:  {result['f1']:.4f}")
        print(f"ROC AUC:   {result['roc_auc']:.4f}")
        print(f"PR AUC:    {result['pr_auc']:.4f}")
        print(f"Training time: {training_time:.2f} seconds")

    # --------------------------------------------------
    # VALIDATION COMPARISON
    # --------------------------------------------------

    results_df = pd.DataFrame(validation_results)

    results_df = results_df.sort_values(
        by=["F1 Score", "PR AUC"],
        ascending=False,
    )

    results_df.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False,
    )

    print("\n======================================")
    print("VALIDATION COMPARISON")
    print("======================================")

    print(results_df.to_string(index=False))

    # Select using validation results only.
    best_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]

    print("\nSelected model:", best_name)
    print("Selection basis: Validation F1, then PR AUC")

    # --------------------------------------------------
    # FINAL TEST EVALUATION
    # --------------------------------------------------

    print("\nEvaluating selected model on untouched test data...")

    test_start = time.perf_counter()

    test_result = evaluate_model(
        best_model,
        X_test,
        y_test,
    )

    test_prediction_time = time.perf_counter() - test_start

    save_confusion_matrix(
        best_name,
        y_test,
        test_result["predictions"],
    )

    print("\n======================================")
    print("FINAL TEST RESULTS")
    print("======================================")

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
    ]:

        print(
            f"{metric.upper():12}: "
            f"{test_result[metric]:.4f}"
        )

    print(
        f"Prediction time: {test_prediction_time:.4f} seconds"
    )

    print("\nTest confusion matrix:")
    print(
        confusion_matrix(
            y_test,
            test_result["predictions"],
            labels=[0, 1],
        )
    )

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            test_result["predictions"],
            target_names=["Phishing", "Legitimate"],
            zero_division=0,
        )
    )

    # Save detailed test report.
    report = classification_report(
        y_test,
        test_result["predictions"],
        target_names=["Phishing", "Legitimate"],
        zero_division=0,
        output_dict=True,
    )

    with open(
        OUTPUT_DIR / "test_classification_report.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(report, file, indent=4)

    # Save model selection information.
    selection = {
        "selected_model": best_name,
        "selection_metric": "Validation F1 Score",
        "tie_breaker": "Validation PR AUC",
        "label_meanings": {
            "0": "Phishing",
            "1": "Legitimate",
        },
        "feature_count": int(X.shape[1]),
        "feature_names": list(X.columns),
        "training_rows": int(len(X_train)),
        "validation_rows": int(len(X_validation)),
        "test_rows": int(len(X_test)),
        "random_state": RANDOM_STATE,
        "test_metrics": {
            key: float(test_result[key])
            for key in [
                "accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "pr_auc",
            ]
        },
    }

    with open(
        OUTPUT_DIR / "best_model_selection.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(selection, file, indent=4)

    # Save a readable experiment report.
    with open(
        OUTPUT_DIR / "experiment_report.txt",
        "w",
        encoding="utf-8",
    ) as file:

        file.write("QUISHSHIELD MODEL COMPARISON\n")
        file.write("============================\n\n")

        file.write(
            "Dataset: PhiUSIIL Phishing URL Dataset\n"
        )

        file.write(
            "Features: 23 URL-only features\n"
        )

        file.write(
            "Labels: 0 = Phishing, 1 = Legitimate\n\n"
        )

        file.write("VALIDATION RESULTS\n")
        file.write(results_df.to_string(index=False))

        file.write("\n\nSELECTED MODEL\n")
        file.write(best_name)

        file.write("\n\nFINAL TEST METRICS\n")

        for key in [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
        ]:

            file.write(
                f"\n{key}: {test_result[key]:.6f}"
            )

    # Save a copy of the selected validation-trained model.
    # This is NOT yet the final deployment model.
    joblib.dump(
        {
            "model": best_model,
            "feature_names": list(X.columns),
            "selected_model": best_name,
            "label_meanings": {
                0: "phishing",
                1: "legitimate",
            },
        },
        OUTPUT_DIR / "selected_validation_model.joblib",
    )

    print("\n======================================")
    print("EXPERIMENT COMPLETED")
    print("======================================")

    print("Selected model:", best_name)
    print("Results folder:", OUTPUT_DIR)
    print("Comparison CSV: model_comparison.csv")
    print("Test report: test_classification_report.json")
    print("Selection: best_model_selection.json")
    print("Confusion matrices:", CONFUSION_DIR)

    print(
        "\nNOTE: The existing deployment model "
        "quishshield_model.joblib was NOT modified."
    )


if __name__ == "__main__":
    main()
