
from pathlib import Path
import sys
import joblib
import pandas as pd
from urllib.parse import urlsplit, urlunsplit

BACKEND_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_DIR))

from train_model import extract_url_features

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

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.45


def remove_path_trailing_slash(url):
    parsed = urlsplit(str(url))

    if not parsed.path.endswith("/"):
        return str(url)

    new_path = parsed.path.rstrip("/")

    return urlunsplit((
        parsed.scheme,
        parsed.netloc,
        new_path,
        parsed.query,
        parsed.fragment
    ))


def extract_matrix(urls, feature_names):
    rows = [extract_url_features(url) for url in urls]

    return pd.DataFrame(rows).reindex(
        columns=feature_names,
        fill_value=0
    )


def main():
    print("\nQUISHSHIELD — TRAILING-SLASH SENSITIVITY EXPERIMENT")
    print("=" * 70)

    # Load legitimate LegitPhish validation records only
    data = pd.read_csv(
        DATASET_PATH,
        usecols=["URL", "label", "source", "split"]
    )

    records = data[
        (data["split"].astype(str).str.lower() == "validation")
        & (data["source"] == "LegitPhish")
        & (data["label"] == 1)
    ].copy()

    del data

    # Load the exact production model without modifying it
    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    feature_names = artifact["feature_names"]

    phishing_index = list(model.classes_).index(0)

    # Identify URLs whose parsed path ends in a slash
    records["original_path"] = records["URL"].apply(
        lambda url: urlsplit(str(url)).path
    )

    records = records[
        records["original_path"].str.endswith("/")
    ].copy()

    print(f"\nRecords with trailing slash: {len(records)}")

    if records.empty:
        print("No matching records found.")
        return

    records["modified_URL"] = records["URL"].apply(
        remove_path_trailing_slash
    )

    # Predict original URLs
    original_X = extract_matrix(
        records["URL"].tolist(),
        feature_names
    )

    original_probabilities = model.predict_proba(
        original_X
    )[:, phishing_index]

    # Predict synthetic URLs with trailing path slash removed
    modified_X = extract_matrix(
        records["modified_URL"].tolist(),
        feature_names
    )

    modified_probabilities = model.predict_proba(
        modified_X
    )[:, phishing_index]

    records["original_probability"] = original_probabilities
    records["modified_probability"] = modified_probabilities

    records["probability_change"] = (
        records["modified_probability"]
        - records["original_probability"]
    )

    records["original_prediction"] = (
        records["original_probability"] >= THRESHOLD
    ).map({
        True: "Phishing",
        False: "Legitimate"
    })

    records["modified_prediction"] = (
        records["modified_probability"] >= THRESHOLD
    ).map({
        True: "Phishing",
        False: "Legitimate"
    })

    records["prediction_changed"] = (
        records["original_prediction"]
        != records["modified_prediction"]
    )

    # Count feature differences for each pair
    changed_feature_counts = []

    for original_url, modified_url in zip(
        records["URL"],
        records["modified_URL"]
    ):
        original_features = extract_url_features(original_url)
        modified_features = extract_url_features(modified_url)

        changed = [
            name for name in feature_names
            if original_features.get(name)
            != modified_features.get(name)
        ]

        changed_feature_counts.append(", ".join(changed))

    records["changed_features"] = changed_feature_counts
    records["changed_feature_count"] = records[
        "changed_features"
    ].apply(lambda value: len(value.split(", ")) if value else 0)

    # Save the detailed report
    output_file = OUTPUT_DIR / "trailing_slash_sensitivity.csv"

    records.to_csv(output_file, index=False)

    # Summary
    print("\nOVERALL RESULTS")
    print("-" * 70)

    print(
        f"Average original phishing probability: "
        f"{records['original_probability'].mean():.4f}"
    )

    print(
        f"Average modified phishing probability: "
        f"{records['modified_probability'].mean():.4f}"
    )

    print(
        f"Average probability change: "
        f"{records['probability_change'].mean():+.4f}"
    )

    print(
        f"Predictions changed: "
        f"{records['prediction_changed'].sum()}"
    )

    print(
        f"Average number of changed features: "
        f"{records['changed_feature_count'].mean():.2f}"
    )

    print("\nRESULTS BY ORIGINAL CLASSIFICATION")
    print("-" * 70)

    print(
        records.groupby("original_prediction").agg(
            records=("URL", "size"),
            original_mean=("original_probability", "mean"),
            modified_mean=("modified_probability", "mean"),
            average_change=("probability_change", "mean"),
            prediction_changes=("prediction_changed", "sum")
        ).round(4).to_string()
    )

    print("\nINDIVIDUAL URL COMPARISON")
    print("-" * 70)

    for _, row in records.iterrows():
        print(f"\nOriginal URL: {row['URL']}")
        print(f"Modified URL: {row['modified_URL']}")
        print(
            f"Probability: {row['original_probability']:.4f}"
            f" -> {row['modified_probability']:.4f}"
        )
        print(
            f"Prediction: {row['original_prediction']}"
            f" -> {row['modified_prediction']}"
        )
        print(f"Changed features: {row['changed_features']}")

    print("\nEXPERIMENT COMPLETED")
    print(f"Saved report: {output_file}")
    print("Only legitimate LegitPhish validation records were used.")
    print("No production model or threshold was modified.")
    print("Frozen test partition was not used.")


if __name__ == "__main__":
    main()
