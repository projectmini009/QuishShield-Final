
from pathlib import Path
from urllib.parse import urlsplit
import ipaddress
import re

import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv"
MODEL_PATH = BASE_DIR / "quishshield_model.joblib"


# ============================================================
# 2. URL FEATURE EXTRACTION
# ============================================================

def extract_url_features(raw_url):
    """
    Extract 23 features that can be calculated from a URL alone.
    Keep this function compatible with app.py.
    """

    raw_url = str(raw_url).strip()

    candidate = raw_url

    if "://" not in candidate:
        candidate = "http://" + candidate

    try:
        parsed = urlsplit(candidate)

        hostname = (parsed.hostname or "").lower()
        path = parsed.path or ""
        query = parsed.query or ""

        full_url = raw_url.lower()

        if not hostname:
            raise ValueError("Missing hostname")

        try:
            ipaddress.ip_address(hostname)
            is_ip = 1
        except ValueError:
            is_ip = 0

        labels = hostname.split(".")

        digit_count = sum(ch.isdigit() for ch in raw_url)

        special_count = sum(
            not ch.isalnum() for ch in raw_url
        )

        suspicious_terms = [
            "login",
            "verify",
            "account",
            "secure",
            "update",
            "password",
            "banking",
            "signin",
            "confirm",
            "wallet",
            "payment",
        ]

        return {
            "url_length": len(raw_url),
            "hostname_length": len(hostname),
            "path_length": len(path),
            "query_length": len(query),
            "subdomain_count": max(0, len(labels) - 2),
            "is_https": int(parsed.scheme.lower() == "https"),
            "is_ip_address": is_ip,
            "digit_count": digit_count,
            "digit_ratio": digit_count / max(1, len(raw_url)),
            "special_char_count": special_count,
            "at_symbol_count": raw_url.count("@"),
            "hyphen_count": raw_url.count("-"),
            "dot_count": raw_url.count("."),
            "slash_count": raw_url.count("/"),
            "question_mark_count": raw_url.count("?"),
            "equals_count": raw_url.count("="),
            "ampersand_count": raw_url.count("&"),
            "percent_encoding_count": len(
                re.findall(r"%[0-9a-fA-F]{2}", raw_url)
            ),
            "has_punycode": int("xn--" in hostname),
            "has_suspicious_term": int(
                any(term in full_url for term in suspicious_terms)
            ),
            "hostname_has_double_dot": int(".." in hostname),
            "hostname_has_hyphen": int("-" in hostname),
            "https_token_in_hostname": int("https" in hostname),
        }

    except Exception:

        digit_count = sum(
            ch.isdigit() for ch in raw_url
        )

        return {
            "url_length": len(raw_url),
            "hostname_length": 0,
            "path_length": 0,
            "query_length": 0,
            "subdomain_count": 0,
            "is_https": 0,
            "is_ip_address": 0,
            "digit_count": digit_count,
            "digit_ratio": digit_count / max(1, len(raw_url)),
            "special_char_count": sum(
                not ch.isalnum() for ch in raw_url
            ),
            "at_symbol_count": raw_url.count("@"),
            "hyphen_count": raw_url.count("-"),
            "dot_count": raw_url.count("."),
            "slash_count": raw_url.count("/"),
            "question_mark_count": raw_url.count("?"),
            "equals_count": raw_url.count("="),
            "ampersand_count": raw_url.count("&"),
            "percent_encoding_count": len(
                re.findall(r"%[0-9a-fA-F]{2}", raw_url)
            ),
            "has_punycode": int(
                "xn--" in raw_url.lower()
            ),
            "has_suspicious_term": 0,
            "hostname_has_double_dot": 0,
            "hostname_has_hyphen": int("-" in raw_url),
            "https_token_in_hostname": 0,
        }


# ============================================================
# 3. LOAD AND CLEAN DATASET
# ============================================================

def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    print("Loading dataset...")

    df = pd.read_csv(DATASET_PATH)

    required_columns = {"URL", "label"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Dataset must contain URL and label columns."
        )

    df = df[["URL", "label"]].dropna().copy()

    df["URL"] = df["URL"].astype(str).str.strip()

    df["label"] = pd.to_numeric(
        df["label"],
        errors="raise"
    ).astype(int)

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError(
            "Unexpected labels. Expected only 0 and 1."
        )

    print("\nOriginal dataset rows:", len(df))

    print("\nOriginal label counts:")
    print(df["label"].value_counts().sort_index())

    # Remove URLs with conflicting labels.
    label_counts = df.groupby("URL")["label"].nunique()

    conflicting_urls = label_counts[
        label_counts > 1
    ].index

    print(
        "\nConflicting URLs removed:",
        len(conflicting_urls)
    )

    df = df[
        ~df["URL"].isin(conflicting_urls)
    ].copy()

    # Remove duplicate URLs.
    df = df.drop_duplicates(
        subset=["URL"]
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "No records remain after cleaning the dataset."
        )

    if df["label"].nunique() != 2:
        raise ValueError(
            "The cleaned dataset must contain both label classes."
        )

    print("\nCleaned dataset rows:", len(df))

    print("\nCleaned label counts:")
    print(df["label"].value_counts().sort_index())

    return df


# ============================================================
# 4. TRAIN FINAL RANDOM FOREST MODEL
# ============================================================

def train_final_model():

    df = load_dataset()

    print("\nExtracting 23 URL features...")

    features = pd.DataFrame(
        df["URL"].map(
            extract_url_features
        ).tolist()
    )

    labels = df["label"]

    expected_feature_count = 23

    if len(features.columns) != expected_feature_count:
        raise ValueError(
            f"Expected {expected_feature_count} features, "
            f"but extracted {len(features.columns)}."
        )

    if features.isnull().all().any():
        raise ValueError(
            "At least one feature contains only missing values."
        )

    print("\nFeature extraction completed.")
    print("Feature count:", len(features.columns))

    # Selected algorithm from train_compare.py.
    # Same Random Forest configuration: 150 trees.

    model = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=150,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1,
            )
        ),
    ])

    print("\nTraining final Random Forest model...")

    model.fit(features, labels)

    print("\nModel training completed successfully!")

    return model, features, labels


# ============================================================
# 5. SAVE MODEL
# ============================================================

def save_model(model, features, labels):

    artifact = {
        "model": model,

        "feature_names": list(features.columns),

        "label_meanings": {
            0: "phishing",
            1: "legitimate",
        },

        "training_rows": len(features),

        "test_rows": 0,

        "selected_model": "Random Forest",

        "model_type": "Random Forest",

        "n_estimators": 150,

        "random_state": 42,

        "feature_count": len(features.columns),

        "selection_metric": "Validation F1 Score",

        "experiment_test_metrics": {
            "accuracy": 0.995751370183116,
            "precision": 0.998897132544616,
            "recall": 0.9911460405889375,
            "f1": 0.9950064915609708,
            "roc_auc": 0.9970964204527262,
            "pr_auc": 0.9978475977044016,
        },
    }

    print("\nSaving model...")

    joblib.dump(artifact, MODEL_PATH)

    print("Model saved at:")
    print(MODEL_PATH)


# ============================================================
# 6. VERIFY SAVED MODEL
# ============================================================

def verify_saved_model():

    print("\nVerifying saved model...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file was not created."
        )

    saved_artifact = joblib.load(MODEL_PATH)

    saved_model = saved_artifact["model"]

    feature_names = saved_artifact["feature_names"]

    if len(feature_names) != 23:
        raise ValueError(
            "Saved model does not contain 23 features."
        )

    if not hasattr(saved_model, "predict_proba"):
        raise ValueError(
            "Saved model does not support predict_proba()."
        )

    # Test with a sample URL.
    sample_url = "https://www.wikipedia.org"

    sample_features = extract_url_features(sample_url)

    sample_df = pd.DataFrame(
        [sample_features],
        columns=feature_names
    )

    prediction = saved_model.predict(sample_df)[0]

    probabilities = saved_model.predict_proba(sample_df)[0]

    classes = saved_model.named_steps[
        "classifier"
    ].classes_

    phishing_index = list(classes).index(0)

    phishing_probability = probabilities[
        phishing_index
    ] * 100

    print("\nModel verification successful!")

    print("Sample URL:", sample_url)

    print(
        "Prediction:",
        "Phishing" if prediction == 0 else "Legitimate"
    )

    print(
        f"Phishing probability: {phishing_probability:.2f}%"
    )

    print("Feature count:", len(feature_names))

    print("Model type:", saved_artifact["model_type"])

    print("\nThe saved model is ready for Flask integration.")


# ============================================================
# 7. MAIN PROGRAM
# ============================================================

def main():

    print("=" * 55)
    print("QUISHSHIELD - FINAL MODEL TRAINING")
    print("=" * 55)

    model, features, labels = train_final_model()

    save_model(
        model,
        features,
        labels
    )

    verify_saved_model()

    print("\n" + "=" * 55)
    print("QUISHSHIELD MODEL TRAINING FINISHED")
    print("=" * 55)


if __name__ == "__main__":
    main()
