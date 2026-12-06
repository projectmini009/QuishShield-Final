
from pathlib import Path
import sys
from urllib.parse import urlsplit

import joblib
import pandas as pd

# --------------------------------------------------
# PATHS AND FIXED PRODUCTION SETTINGS
# --------------------------------------------------

BACKEND_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = BACKEND_DIR / "combined_group_split.csv"

MODEL_PATH = (
    BACKEND_DIR
    / "training models"
    / "combined_group_experiment"
    / "selected_grouped_model.joblib"
)

OUTPUT_DIR = (
    BACKEND_DIR
    / "research"
    / "risk_engine"
    / "validation_false_positive_results"
)

PHISHING_THRESHOLD = 0.45

# Import the exact feature extractor used by Flask.
sys.path.insert(0, str(BACKEND_DIR))
from train_model import extract_url_features


def get_url_pattern(url):
    """Describe URL structure without making safety assumptions."""

    parsed = urlsplit(str(url))
    path = parsed.path or ""

    if path == "":
        path_type = "no_path"
    elif path == "/":
        path_type = "root_slash"
    else:
        path_type = "non_root_path"

    return {
        "path_type": path_type,
        "has_query": bool(parsed.query),
        "trailing_slash": bool(path) and path.endswith("/"),
    }


def main():
    print("\nQUISHSHIELD — VALIDATION FALSE-POSITIVE DIAGNOSTIC")
    print("=" * 65)

    # --------------------------------------------------
    # 1. LOAD ONLY THE REQUIRED DATA COLUMNS
    # --------------------------------------------------

    print("\nLoading validation records...")

    data = pd.read_csv(
        DATASET_PATH,
        usecols=["URL", "label", "hostname", "split"]
    )

    validation = data[
        data["split"].astype(str).str.lower() == "validation"
    ].copy()

    del data

    if validation.empty:
        raise ValueError("No validation rows were found.")

    if set(validation["label"].unique()) - {0, 1}:
        raise ValueError("Unexpected labels found in validation data.")

    if validation["URL"].isna().any():
        raise ValueError("Missing URLs found in validation data.")

    print("Validation rows:", len(validation))
    print("No training or test rows will be evaluated.")

    # --------------------------------------------------
    # 2. LOAD EXACT PRODUCTION MODEL
    # --------------------------------------------------

    print("\nLoading production model artifact...")

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    feature_names = list(artifact["feature_names"])

    if not hasattr(model, "predict_proba"):
        raise ValueError("Production model has no predict_proba method.")

    if 0 not in list(model.classes_):
        raise ValueError("Phishing class 0 not found in model classes.")

    phishing_index = list(model.classes_).index(0)

    print("Model loaded:", type(model).__name__)
    print("Feature count:", len(feature_names))
    print("Phishing threshold:", PHISHING_THRESHOLD)

    # --------------------------------------------------
    # 3. EXTRACT FEATURES USING PRODUCTION FUNCTION
    # --------------------------------------------------

    print("\nExtracting URL features...")

    feature_rows = []

    for url in validation["URL"]:
        extracted = extract_url_features(url)

        missing = [
            name for name in feature_names
            if name not in extracted
        ]

        if missing:
            raise ValueError(
                f"Missing production features: {missing}"
            )

        feature_rows.append(
            {name: extracted[name] for name in feature_names}
        )

    feature_matrix = pd.DataFrame(
        feature_rows,
        columns=feature_names
    )

    # --------------------------------------------------
    # 4. PREDICT WITH THE EXISTING MODEL
    # --------------------------------------------------

    print("\nRunning validation predictions...")

    probabilities = model.predict_proba(feature_matrix)

    phishing_probabilities = probabilities[:, phishing_index]

    # Existing production rule:
    # probability >= 0.45 means predicted phishing (class 0).
    predictions = [
        0 if probability >= PHISHING_THRESHOLD else 1
        for probability in phishing_probabilities
    ]

    validation["phishing_probability"] = phishing_probabilities
    validation["predicted_label"] = predictions

    # --------------------------------------------------
    # 5. CALCULATE VALIDATION ERROR COUNTS
    # --------------------------------------------------

    actual_phishing = validation["label"] == 0
    actual_legitimate = validation["label"] == 1

    predicted_phishing = validation["predicted_label"] == 0
    predicted_legitimate = validation["predicted_label"] == 1

    false_positives = actual_legitimate & predicted_phishing
    false_negatives = actual_phishing & predicted_legitimate

    true_positives = actual_phishing & predicted_phishing
    true_negatives = actual_legitimate & predicted_legitimate

    legitimate_count = int(actual_legitimate.sum())
    phishing_count = int(actual_phishing.sum())

    fp_count = int(false_positives.sum())
    fn_count = int(false_negatives.sum())

    fp_rate = (
        fp_count / legitimate_count
        if legitimate_count else 0
    )

    accuracy = (
        (int(true_positives.sum()) + int(true_negatives.sum()))
        / len(validation)
    )

    print("\nVALIDATION RESULTS")
    print("-" * 50)
    print("Total validation URLs:", len(validation))
    print("Actual phishing URLs:", phishing_count)
    print("Actual legitimate URLs:", legitimate_count)
    print("False positives:", fp_count)
    print("False negatives:", fn_count)
    print(f"False-positive rate: {fp_rate:.4%}")
    print(f"Validation accuracy: {accuracy:.4%}")

    # --------------------------------------------------
    # 6. ANALYSE URL STRUCTURE
    # --------------------------------------------------

    patterns = validation["URL"].apply(get_url_pattern)

    pattern_df = pd.DataFrame(patterns.tolist(), index=validation.index)

    validation = pd.concat([validation, pattern_df], axis=1)
    validation["false_positive"] = false_positives.astype(int)

    summary = (
        validation
        .groupby(
            ["path_type", "has_query", "trailing_slash"],
            dropna=False
        )
        .agg(
            total_urls=("URL", "size"),
            legitimate_urls=("label", lambda x: int((x == 1).sum())),
            phishing_urls=("label", lambda x: int((x == 0).sum())),
            false_positive_count=("false_positive", "sum"),
        )
        .reset_index()
    )

    summary["false_positive_rate"] = (
        summary["false_positive_count"]
        / summary["legitimate_urls"].replace(0, float("nan"))
    )

    summary = summary.sort_values(
        "false_positive_rate",
        ascending=False,
        na_position="last"
    )

    print("\nURL PATTERN ANALYSIS")
    print("-" * 65)
    print(summary.to_string(index=False))

    # --------------------------------------------------
    # 7. SAVE SEPARATE RESEARCH OUTPUTS
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    predictions_path = OUTPUT_DIR / "validation_predictions.csv"
    false_positive_path = OUTPUT_DIR / "validation_false_positives.csv"
    summary_path = OUTPUT_DIR / "validation_url_pattern_summary.csv"

    validation.to_csv(predictions_path, index=False)

    validation.loc[false_positives].to_csv(
        false_positive_path,
        index=False
    )

    summary.to_csv(summary_path, index=False)

    print("\nREPORTS SAVED")
    print("-" * 50)
    print(predictions_path)
    print(false_positive_path)
    print(summary_path)

    print("\nDiagnostic completed successfully.")
    print("Production model and evaluation files were not modified.")
    print("Frozen test data was not used for predictions or metrics.")


if __name__ == "__main__":
    main()
