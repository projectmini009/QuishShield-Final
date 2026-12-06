
from pathlib import Path
from datetime import datetime
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

BACKEND_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BACKEND_DIR / "combined_group_split.csv"

PRODUCTION_MODEL_PATH = (
    BACKEND_DIR
    / "training models"
    / "combined_group_experiment"
    / "selected_grouped_model.joblib"
)

OUTPUT_ROOT = (
    BACKEND_DIR
    / "research"
    / "risk_engine"
    / "model_refinement_experiments"
)

THRESHOLD = 0.45

# Label mapping:
# 0 = Phishing
# 1 = Legitimate


# --------------------------------------------------
# 2. LOAD PRODUCTION MODEL (READ ONLY)
# --------------------------------------------------

print("\nQUISHSHIELD — FEATURE ABLATION EXPERIMENT")
print("=" * 55)

artifact = joblib.load(PRODUCTION_MODEL_PATH)

production_model = artifact["model"]
all_features = artifact["feature_names"]

print("Production model:", artifact["selected_model"])
print("Pipeline:", production_model)
print("Original feature count:", len(all_features))
print("Threshold:", THRESHOLD)


# --------------------------------------------------
# 3. LOAD ONLY REQUIRED DATA COLUMNS
# --------------------------------------------------

required_columns = [
    "label",
    "source",
    "split",
    "path_length",
] + all_features

df = pd.read_csv(
    DATA_PATH,
    usecols=lambda column: column in set(required_columns)
)

# Explicitly retain only training and validation rows.
# The frozen test partition is not used in this experiment.

train_df = df[df["split"] == "train"].copy()
validation_df = df[df["split"] == "validation"].copy()

del df

if train_df.empty or validation_df.empty:
    raise ValueError("Training or validation partition is empty.")

print("\nDATA PARTITIONS")
print("Training rows:", len(train_df))
print("Validation rows:", len(validation_df))
print("Test rows used: 0")


# --------------------------------------------------
# 4. DEFINE CANDIDATE FEATURE SETS
# --------------------------------------------------

feature_sets = {
    "Baseline_23_features": list(all_features),

    "Candidate_A_without_path_length": [
        f for f in all_features
        if f != "path_length"
    ],

    "Candidate_B_without_path_and_slash": [
        f for f in all_features
        if f not in ["path_length", "slash_count"]
    ],
}

for name, features in feature_sets.items():
    print(f"{name}: {len(features)} features")


# --------------------------------------------------
# 5. METRIC CALCULATION
# --------------------------------------------------

def calculate_metrics(y_true, phishing_probabilities):

    y_true = np.asarray(y_true)
    probabilities = np.asarray(phishing_probabilities)

    actual_phishing = (y_true == 0)
    predicted_phishing = probabilities >= THRESHOLD

    predicted_labels = np.where(
        predicted_phishing, 0, 1
    )

    tp = int(np.sum(actual_phishing & predicted_phishing))
    fn = int(np.sum(actual_phishing & ~predicted_phishing))
    fp = int(np.sum(~actual_phishing & predicted_phishing))
    tn = int(np.sum(~actual_phishing & ~predicted_phishing))

    legitimate_count = fp + tn

    return {
        "accuracy": float(
            accuracy_score(y_true, predicted_labels)
        ),
        "phishing_precision": float(
            precision_score(
                y_true,
                predicted_labels,
                pos_label=0,
                zero_division=0,
            )
        ),
        "phishing_recall": float(
            recall_score(
                y_true,
                predicted_labels,
                pos_label=0,
                zero_division=0,
            )
        ),
        "phishing_f1": float(
            f1_score(
                y_true,
                predicted_labels,
                pos_label=0,
                zero_division=0,
            )
        ),
        "phishing_pr_auc": float(
            average_precision_score(
                actual_phishing,
                probabilities,
            )
        ),
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "true_negatives": tn,
        "false_positive_rate": (
            float(fp / legitimate_count)
            if legitimate_count else 0.0
        ),
    }


# --------------------------------------------------
# 6. PREDICT WITH BASELINE AND TRAIN CANDIDATES
# --------------------------------------------------

X_validation_full = validation_df[all_features]
y_validation = validation_df["label"].astype(int).to_numpy()

X_train_full = train_df[all_features]
y_train = train_df["label"].astype(int).to_numpy()

class_zero_index = list(
    production_model.classes_
).index(0)

baseline_probabilities = production_model.predict_proba(
    X_validation_full
)[:, class_zero_index]

results = []
prediction_records = []

candidate_models = {}

for name, features in feature_sets.items():

    print(f"\nRunning: {name}")

    if name == "Baseline_23_features":

        model = production_model
        probabilities = baseline_probabilities

    else:

        # Clone configuration without changing production model.
        model = clone(production_model)

        X_train = train_df[features]
        X_validation = validation_df[features]

        model.fit(X_train, y_train)

        candidate_class_zero_index = list(
            model.classes_
        ).index(0)

        probabilities = model.predict_proba(
            X_validation
        )[:, candidate_class_zero_index]

        candidate_models[name] = {
            "model": model,
            "feature_names": features,
        }

    metrics = calculate_metrics(
        y_validation,
        probabilities,
    )

    metrics["model"] = name
    metrics["feature_count"] = len(features)

    results.append(metrics)

    predictions = np.where(
        probabilities >= THRESHOLD, 0, 1
    )

    for index, (_, row) in enumerate(
        validation_df.iterrows()
    ):
        prediction_records.append({
            "model": name,
            "URL": row.get("URL", ""),
            "source": row["source"],
            "actual_label": int(row["label"]),
            "predicted_label": int(predictions[index]),
            "phishing_probability": float(probabilities[index]),
            "path_length": int(row["path_length"]),
            "is_false_positive": bool(
                row["label"] == 1 and predictions[index] == 0
            ),
            "is_false_negative": bool(
                row["label"] == 0 and predictions[index] == 1
            ),
        })

    print("Accuracy:", round(metrics["accuracy"] * 100, 4), "%")
    print("Phishing F1:", round(metrics["phishing_f1"], 6))
    print("PR AUC:", round(metrics["phishing_pr_auc"], 6))
    print("False positives:", metrics["false_positives"])
    print("False negatives:", metrics["false_negatives"])


# --------------------------------------------------
# 7. CREATE EXPERIMENT OUTPUT FOLDER
# --------------------------------------------------

run_name = datetime.now().strftime(
    "run_%Y%m%d_%H%M%S"
)

OUTPUT_DIR = OUTPUT_ROOT / run_name
OUTPUT_DIR.mkdir(parents=True, exist_ok=False)


# --------------------------------------------------
# 8. SAVE METRICS AND PREDICTIONS
# --------------------------------------------------

summary_df = pd.DataFrame(results)

summary_df.to_csv(
    OUTPUT_DIR / "validation_model_comparison.csv",
    index=False,
)

predictions_df = pd.DataFrame(prediction_records)

predictions_df.to_csv(
    OUTPUT_DIR / "validation_predictions.csv",
    index=False,
)


# --------------------------------------------------
# 9. FALSE POSITIVE RATE BY SOURCE
# --------------------------------------------------

source_results = []

for model_name in predictions_df["model"].unique():

    model_rows = predictions_df[
        predictions_df["model"] == model_name
    ]

    for source in model_rows["source"].dropna().unique():

        source_rows = model_rows[
            model_rows["source"] == source
        ]

        legitimate_rows = source_rows[
            source_rows["actual_label"] == 1
        ]

        fp_count = int(
            legitimate_rows["is_false_positive"].sum()
        )

        legitimate_count = len(legitimate_rows)

        source_results.append({
            "model": model_name,
            "source": source,
            "legitimate_rows": legitimate_count,
            "false_positives": fp_count,
            "false_positive_rate": (
                fp_count / legitimate_count
                if legitimate_count else 0.0
            ),
        })

pd.DataFrame(source_results).to_csv(
    OUTPUT_DIR / "validation_source_comparison.csv",
    index=False,
)


# --------------------------------------------------
# 10. FALSE POSITIVE RATE BY PATH LENGTH GROUP
# --------------------------------------------------

def path_group(value):

    if value == 0:
        return "0"
    if value == 1:
        return "1"
    if value <= 5:
        return "2-5"
    if value <= 10:
        return "6-10"
    return "Above 10"


predictions_df["path_group"] = (
    predictions_df["path_length"].apply(path_group)
)

path_results = []

for model_name in predictions_df["model"].unique():

    model_rows = predictions_df[
        predictions_df["model"] == model_name
    ]

    for group in ["0", "1", "2-5", "6-10", "Above 10"]:

        group_rows = model_rows[
            (model_rows["path_group"] == group)
            & (model_rows["actual_label"] == 1)
        ]

        fp_count = int(
            group_rows["is_false_positive"].sum()
        )

        legitimate_count = len(group_rows)

        path_results.append({
            "model": model_name,
            "path_group": group,
            "legitimate_rows": legitimate_count,
            "false_positives": fp_count,
            "false_positive_rate": (
                fp_count / legitimate_count
                if legitimate_count else 0.0
            ),
        })

pd.DataFrame(path_results).to_csv(
    OUTPUT_DIR / "validation_path_group_comparison.csv",
    index=False,
)


# --------------------------------------------------
# 11. SAVE CANDIDATE MODELS SEPARATELY
# --------------------------------------------------

for name, candidate in candidate_models.items():

    candidate_artifact = {
        "model": candidate["model"],
        "feature_names": candidate["feature_names"],
        "threshold": THRESHOLD,
        "experiment": name,
        "label_meanings": {
            0: "Phishing",
            1: "Legitimate",
        },
        "training_rows": len(train_df),
        "validation_rows": len(validation_df),
    }

    joblib.dump(
        candidate_artifact,
        OUTPUT_DIR / f"{name}.joblib",
    )


# --------------------------------------------------
# 12. SAVE EXPERIMENT METADATA
# --------------------------------------------------

metadata = {
    "experiment": "Feature ablation",
    "baseline_model": artifact["selected_model"],
    "pipeline": "Median imputer + HistGradientBoosting",
    "threshold": THRESHOLD,
    "training_rows": len(train_df),
    "validation_rows": len(validation_df),
    "test_rows_used": 0,
    "candidates": {
        name: len(features)
        for name, features in feature_sets.items()
    },
    "production_artifact_modified": False,
    "frozen_test_modified": False,
}

with open(
    OUTPUT_DIR / "experiment_metadata.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(metadata, file, indent=4)


# --------------------------------------------------
# 13. FINAL REPORT
# --------------------------------------------------

print("\n" + "=" * 65)
print("FEATURE ABLATION EXPERIMENT COMPLETED")
print("=" * 65)

print(
    summary_df[
        [
            "model",
            "feature_count",
            "accuracy",
            "phishing_precision",
            "phishing_recall",
            "phishing_f1",
            "phishing_pr_auc",
            "false_positives",
            "false_negatives",
            "false_positive_rate",
        ]
    ].to_string(index=False)
)

print("\nResults saved in:")
print(OUTPUT_DIR)

print("\nProduction model was not modified.")
print("Frozen test partition was not used.")
