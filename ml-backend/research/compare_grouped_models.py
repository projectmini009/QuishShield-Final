
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier
)
from sklearn.svm import LinearSVC


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "combined_group_split.csv"

OUTPUT_DIR = BASE_DIR / "training models" / "combined_group_experiment"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def build_models():
    return {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ]),

        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", DecisionTreeClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ]),

        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=150,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]),

        "Extra Trees": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", ExtraTreesClassifier(
                n_estimators=150,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]),

        "Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", GradientBoostingClassifier(
                n_estimators=100,
                random_state=RANDOM_STATE
            ))
        ]),

        "HistGradientBoosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", HistGradientBoostingClassifier(
                max_iter=100,
                random_state=RANDOM_STATE
            ))
        ]),

        "Linear SVM": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LinearSVC(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                max_iter=5000
            ))
        ])
    }


def get_phishing_scores(model, X):
    """Return scores where higher means more likely to be phishing."""

    classifier = model.named_steps["classifier"]
    classes = list(classifier.classes_)
    phishing_index = classes.index(0)

    if hasattr(classifier, "predict_proba"):
        return model.predict_proba(X)[:, phishing_index]

    # Binary LinearSVC decision_function is positive for classes_[1].
    scores = model.decision_function(X)

    if classes[0] == 0:
        return -scores

    return scores


def evaluate_model(model, X, y):
    predictions = model.predict(X)
    phishing_scores = get_phishing_scores(model, X)

    # Convert label 0 (phishing) into positive class 1 for metrics.
    actual_phishing = (y == 0).astype(int)
    predicted_phishing = (predictions == 0).astype(int)

    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(
            actual_phishing,
            predicted_phishing,
            zero_division=0
        ),
        "recall": recall_score(
            actual_phishing,
            predicted_phishing,
            zero_division=0
        ),
        "f1": f1_score(
            actual_phishing,
            predicted_phishing,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            actual_phishing,
            phishing_scores
        ),
        "pr_auc": average_precision_score(
            actual_phishing,
            phishing_scores
        )
    }


def main():
    print("Loading fixed hostname-grouped dataset...")

    df = pd.read_csv(DATA_FILE)

    feature_columns = [
        column for column in df.columns
        if column not in [
            "URL", "label", "hostname", "source", "split"
        ]
    ]

    if len(feature_columns) != 23:
        raise ValueError(
            f"Expected 23 features, found {len(feature_columns)}"
        )

    train = df[df["split"] == "train"].copy()
    validation = df[df["split"] == "validation"].copy()
    test = df[df["split"] == "test"].copy()

    X_train = train[feature_columns]
    y_train = train["label"]

    X_val = validation[feature_columns]
    y_val = validation["label"]

    X_test = test[feature_columns]
    y_test = test["label"]

    print("Training rows:", len(train))
    print("Validation rows:", len(validation))
    print("Test rows:", len(test))
    print("Feature count:", len(feature_columns))

    models = build_models()
    results = []
    trained_models = {}

    print("\n========== MODEL TRAINING AND VALIDATION ==========")

    for name, model in models.items():
        print(f"\nTraining: {name}")

        start_time = time.perf_counter()
        model.fit(X_train, y_train)
        training_time = time.perf_counter() - start_time

        start_time = time.perf_counter()
        metrics = evaluate_model(model, X_val, y_val)
        prediction_time = time.perf_counter() - start_time

        result = {
            "model": name,
            **metrics,
            "training_time_seconds": training_time,
            "validation_time_seconds": prediction_time
        }

        results.append(result)
        trained_models[name] = model

        print(
            f"Validation F1: {metrics['f1']:.6f} | "
            f"PR-AUC: {metrics['pr_auc']:.6f} | "
            f"ROC-AUC: {metrics['roc_auc']:.6f}"
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by=["f1", "pr_auc"],
        ascending=False
    ).reset_index(drop=True)

    results_df.to_csv(
        OUTPUT_DIR / "validation_comparison.csv",
        index=False
    )

    selected_name = results_df.iloc[0]["model"]
    selected_validation_model = trained_models[selected_name]

    print("\n========== VALIDATION RANKING ==========")
    print(
        results_df[
            [
                "model", "accuracy", "precision", "recall",
                "f1", "roc_auc", "pr_auc",
                "training_time_seconds"
            ]
        ].to_string(index=False)
    )

    print("\nSelected model:", selected_name)
    print("Selection rule: highest validation F1, then PR-AUC")

    # Save the selected model trained only on the training set.
    joblib.dump(
        selected_validation_model,
        OUTPUT_DIR / "selected_validation_model.joblib"
    )

    # Retrain the selected algorithm on training + validation.
    # The test set is not used for fitting or model selection.
    X_train_val = pd.concat([X_train, X_val], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)

    final_model = build_models()[selected_name]

    print("\nRetraining selected model on training + validation...")
    final_model.fit(X_train_val, y_train_val)

    print("\n========== FINAL TEST EVALUATION ==========")

    test_metrics = evaluate_model(final_model, X_test, y_test)

    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.6f}")

    predictions = final_model.predict(X_test)

    actual_phishing = (y_test == 0).astype(int)
    predicted_phishing = (predictions == 0).astype(int)

    matrix = confusion_matrix(
        actual_phishing,
        predicted_phishing,
        labels=[1, 0]
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual Phishing", "Actual Legitimate"],
        columns=["Predicted Phishing", "Predicted Legitimate"]
    )

    matrix_df.to_csv(OUTPUT_DIR / "test_confusion_matrix.csv")

    artifact = {
        "model": final_model,
        "feature_names": feature_columns,
        "label_meanings": {
            0: "phishing",
            1: "legitimate"
        },
        "selected_model": selected_name,
        "model_type": selected_name,
        "feature_count": len(feature_columns),
        "training_rows": len(X_train),
        "validation_rows": len(X_val),
        "final_fit_rows": len(X_train_val),
        "test_rows": len(X_test),
        "split_method": "Stratified hostname-grouped split",
        "selection_metric": "Validation F1, PR-AUC tie-breaker",
        "test_metrics": test_metrics
    }

    joblib.dump(
        artifact,
        OUTPUT_DIR / "selected_grouped_model.joblib"
    )

    with open(
        OUTPUT_DIR / "test_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(test_metrics, file, indent=4)

    with open(
        OUTPUT_DIR / "selection_report.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(f"Selected model: {selected_name}\n")
        file.write("Selection: validation F1, PR-AUC tie-breaker\n")
        file.write("Split: hostname-grouped 60/20/20\n\n")
        file.write("Test metrics:\n")

        for metric, value in test_metrics.items():
            file.write(f"{metric}: {value:.6f}\n")

    print("\nConfusion matrix:")
    print(matrix_df)

    print("\nSaved experiment files in:")
    print(OUTPUT_DIR)

    print("\n========== GROUPED MODEL EXPERIMENT COMPLETE ==========")


if __name__ == "__main__":
    main()
