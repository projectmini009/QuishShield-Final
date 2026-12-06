
import os
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

# --------------------------------------------------
# 1. Load the original grouped dataset
# --------------------------------------------------

df = pd.read_csv("combined_group_split.csv")

feature_names = [
    col for col in df.columns
    if col not in ["URL", "label", "hostname", "source", "split"]
]

# Experimental feature list: remove HTTPS
features_without_https = [
    col for col in feature_names
    if col != "is_https"
]

train = df[df["split"] == "train"]
validation = df[df["split"] == "validation"]

X_train = train[feature_names]
y_train = train["label"]

X_val = validation[feature_names]
y_val = validation["label"]

# Convert phishing label 0 into positive class
y_val_phishing = (y_val == 0).astype(int)

# --------------------------------------------------
# 2. Load existing validation model
# --------------------------------------------------

baseline_path = (
    "training models/combined_group_experiment/"
    "selected_validation_model.joblib"
)

baseline_model = joblib.load(baseline_path)

# --------------------------------------------------
# 3. Train experimental 22-feature model
# --------------------------------------------------

experimental_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", HistGradientBoostingClassifier(
        random_state=42
    ))
])

experimental_model.fit(
    train[features_without_https],
    y_train
)

# --------------------------------------------------
# 4. Evaluate both models on validation data
# --------------------------------------------------

def evaluate_model(name, model, X, y, feature_count):
    probabilities = model.predict_proba(X)

    phishing_index = list(model.classes_).index(0)
    phishing_scores = probabilities[:, phishing_index]

    predictions = (phishing_scores >= 0.45).astype(int)

    metrics = {
        "Model": name,
        "Features": feature_count,
        "Accuracy": accuracy_score(y, model.predict(X)),
        "Phishing Precision": precision_score(
            (y == 0).astype(int), predictions,
            zero_division=0
        ),
        "Phishing Recall": recall_score(
            (y == 0).astype(int), predictions,
            zero_division=0
        ),
        "Phishing F1": f1_score(
            (y == 0).astype(int), predictions,
            zero_division=0
        ),
        "ROC-AUC": roc_auc_score(
            (y == 0).astype(int), phishing_scores
        ),
        "PR-AUC": average_precision_score(
            (y == 0).astype(int), phishing_scores
        )
    }

    return metrics


baseline_results = evaluate_model(
    "Model A - All 23 features",
    baseline_model,
    X_val,
    y_val,
    len(feature_names)
)

experimental_results = evaluate_model(
    "Model B - Without HTTPS",
    experimental_model,
    X_val[features_without_https],
    y_val,
    len(features_without_https)
)

results = pd.DataFrame([
    baseline_results,
    experimental_results
])

print("\n========== VALIDATION COMPARISON ==========\n")
print(results.to_string(index=False))

# --------------------------------------------------
# 5. Save experimental model separately
# --------------------------------------------------

output_dir = "training models/bias_investigation"
os.makedirs(output_dir, exist_ok=True)

joblib.dump(
    {
        "model": experimental_model,
        "feature_names": features_without_https,
        "model_type": "HistGradientBoosting",
        "experiment": "Without HTTPS feature"
    },
    os.path.join(output_dir, "model_without_https.joblib")
)

results.to_csv(
    os.path.join(output_dir, "https_ablation_results.csv"),
    index=False
)

print("\nExperimental model saved successfully.")
print("Original model has not been modified.")
print("Original test set was not used.")
