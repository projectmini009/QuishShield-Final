
import os
import joblib
import pandas as pd

from urllib.parse import urlsplit, urlunsplit
from train_model import extract_url_features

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
# 1. Load original grouped dataset
# --------------------------------------------------

df = pd.read_csv("combined_group_split.csv")

baseline_path = (
    "training models/combined_group_experiment/"
    "selected_validation_model.joblib"
)

baseline_model = joblib.load(baseline_path)

feature_names = [
    col for col in df.columns
    if col not in ["URL", "label", "hostname", "source", "split"]
]

print("Original feature count:", len(feature_names))


# --------------------------------------------------
# 2. Normalize root slash for feature extraction
# --------------------------------------------------

def normalize_url_for_features(url):
    url = str(url).strip()

    try:
        parsed = urlsplit(url)

        # Only normalize a root slash when there is
        # no query or fragment.
        if (
            parsed.path == "/"
            and parsed.query == ""
            and parsed.fragment == ""
        ):
            return urlunsplit((
                parsed.scheme,
                parsed.netloc,
                "",
                "",
                ""
            ))

    except Exception:
        pass

    return url


# --------------------------------------------------
# 3. Recalculate features consistently
# --------------------------------------------------

feature_records = []

for url in df["URL"]:
    normalized_url = normalize_url_for_features(url)
    feature_records.append(
        extract_url_features(normalized_url)
    )

normalized_features = pd.DataFrame(feature_records)

X = normalized_features[feature_names]
y = df["label"]

train_mask = df["split"] == "train"
validation_mask = df["split"] == "validation"

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_val = X.loc[validation_mask]
y_val = y.loc[validation_mask]

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))


# --------------------------------------------------
# 4. Train separate experimental model
# --------------------------------------------------

experimental_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", HistGradientBoostingClassifier(
        random_state=42
    ))
])

experimental_model.fit(X_train, y_train)


# --------------------------------------------------
# 5. Compare validation performance at threshold 0.45
# --------------------------------------------------

def evaluate(name, model, features, labels):

    probabilities = model.predict_proba(features)
    phishing_index = list(model.classes_).index(0)

    phishing_scores = probabilities[:, phishing_index]
    predictions = (phishing_scores >= 0.45).astype(int)

    actual_phishing = (labels == 0).astype(int)

    return {
        "Model": name,
        "Accuracy": accuracy_score(
            actual_phishing, predictions
        ),
        "Phishing Precision": precision_score(
            actual_phishing, predictions,
            zero_division=0
        ),
        "Phishing Recall": recall_score(
            actual_phishing, predictions,
            zero_division=0
        ),
        "Phishing F1": f1_score(
            actual_phishing, predictions,
            zero_division=0
        ),
        "ROC-AUC": roc_auc_score(
            actual_phishing, phishing_scores
        ),
        "PR-AUC": average_precision_score(
            actual_phishing, phishing_scores
        )
    }


# Baseline uses original extracted features
baseline_results = evaluate(
    "Baseline - Original features",
    baseline_model,
    df.loc[validation_mask, feature_names],
    y_val
)

# Experimental model uses normalized features
experimental_results = evaluate(
    "Experimental - Root normalized",
    experimental_model,
    X_val,
    y_val
)

results = pd.DataFrame([
    baseline_results,
    experimental_results
])

print("\n========== VALIDATION COMPARISON ==========\n")
print(results.to_string(index=False))


# --------------------------------------------------
# 6. Check Google URL sensitivity
# --------------------------------------------------

google_urls = [
    "https://www.google.com",
    "https://www.google.com/",
    "https://www.google.com/search?q=weather"
]

print("\n========== NORMALIZED MODEL URL TEST ==========\n")

for url in google_urls:
    normalized_url = normalize_url_for_features(url)
    features = extract_url_features(normalized_url)

    input_data = pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names
    )

    probability = experimental_model.predict_proba(
        input_data
    )[0, list(experimental_model.classes_).index(0)]

    print(url)
    print(f"Phishing probability: {probability * 100:.2f}%")
    print("-" * 70)


# --------------------------------------------------
# 7. Save separately - do not overwrite baseline
# --------------------------------------------------

output_dir = "training models/root_normalization_experiment"
os.makedirs(output_dir, exist_ok=True)

joblib.dump(
    {
        "model": experimental_model,
        "feature_names": feature_names,
        "model_type": "HistGradientBoosting",
        "normalization": "Remove root slash for feature extraction only",
        "threshold": 0.45
    },
    os.path.join(output_dir, "normalized_model.joblib")
)

results.to_csv(
    os.path.join(output_dir, "validation_results.csv"),
    index=False
)

print("\nExperimental model saved successfully.")
print("Original model and test set remain unchanged.")
