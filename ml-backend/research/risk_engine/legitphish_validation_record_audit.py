
from pathlib import Path
import sys
from urllib.parse import urlsplit
import pandas as pd

# Project paths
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

FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "subdomain_count",
    "is_https",
    "is_ip_address",
    "digit_count",
    "digit_ratio",
    "special_char_count",
    "at_symbol_count",
    "hyphen_count",
    "dot_count",
    "slash_count",
    "question_mark_count",
    "equals_count",
    "ampersand_count",
    "percent_encoding_count",
    "has_punycode",
    "has_suspicious_term",
    "hostname_has_double_dot",
    "hostname_has_hyphen",
    "https_token_in_hostname",
]


def url_details(raw_url):
    """Extract descriptive URL-format information."""
    try:
        parsed = urlsplit(str(raw_url))
        hostname = (parsed.hostname or "").lower()

        return {
            "hostname": hostname,
            "scheme": parsed.scheme.lower(),
            "has_www": hostname.startswith("www."),
            "path": parsed.path,
            "has_path": bool(parsed.path),
            "has_query": bool(parsed.query),
            "has_fragment": bool(parsed.fragment),
            "trailing_slash": parsed.path.endswith("/"),
            "query_length": len(parsed.query),
            "fragment_length": len(parsed.fragment),
        }
    except Exception:
        return {
            "hostname": "",
            "scheme": "",
            "has_www": False,
            "path": "",
            "has_path": False,
            "has_query": False,
            "has_fragment": False,
            "trailing_slash": False,
            "query_length": 0,
            "fragment_length": 0,
        }


def normalized_url(raw_url):
    """Normalize case and remove fragments for duplicate inspection."""
    try:
        parsed = urlsplit(str(raw_url))
        scheme = parsed.scheme.lower()
        hostname = (parsed.hostname or "").lower()

        if parsed.port:
            hostname = f"{hostname}:{parsed.port}"

        return (
            f"{scheme}://{hostname}"
            f"{parsed.path}?{parsed.query}"
        )
    except Exception:
        return str(raw_url).strip().lower()


def main():
    print("\nQUISHSHIELD — LEGITPHISH VALIDATION RECORD AUDIT")
    print("=" * 70)

    # Load only the validation records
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

    print(f"\nLegitimate LegitPhish validation records: {len(records)}")

    # Load the exact existing production model
    import joblib

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    feature_names = artifact.get("feature_names", FEATURE_NAMES)

    # Extract features using the existing production feature extractor
    feature_rows = [
        extract_url_features(url)
        for url in records["URL"]
    ]

    X = pd.DataFrame(feature_rows).reindex(
        columns=feature_names,
        fill_value=0
    )

    class_zero_index = list(model.classes_).index(0)
    probabilities = model.predict_proba(X)[:, class_zero_index]

    records["phishing_probability"] = probabilities
    records["predicted_label"] = (
        records["phishing_probability"] >= THRESHOLD
    ).astype(int)

    # Here predicted_label 1 means phishing.
    records["result"] = records["predicted_label"].map({
        0: "Correct legitimate prediction",
        1: "False positive"
    })

    # Add descriptive URL information
    details = records["URL"].apply(url_details).apply(pd.Series)
    records = pd.concat([records, details], axis=1)

    records["normalized_url"] = records["URL"].apply(normalized_url)

    # Sort highest probability first
    records = records.sort_values(
        "phishing_probability",
        ascending=False
    )

    # Save the complete audit
    output_file = OUTPUT_DIR / "legitphish_record_audit.csv"
    records.to_csv(output_file, index=False)

    # Print overall comparison
    print("\nCLASSIFICATION COUNTS")
    print("-" * 70)
    print(records["result"].value_counts().to_string())

    print("\nURL FORMAT COMPARISON")
    print("-" * 70)

    format_columns = [
        "has_www",
        "has_path",
        "has_query",
        "has_fragment",
        "trailing_slash",
    ]

    print(
        records.groupby("result")[format_columns]
        .mean()
        .round(3)
        .to_string()
    )

    print("\nAVERAGE PHISHING PROBABILITY")
    print("-" * 70)
    print(
        records.groupby("result")["phishing_probability"]
        .agg(["count", "mean", "min", "max"])
        .round(4)
        .to_string()
    )

    # Exact duplicate checks
    print("\nDUPLICATE URL CHECK")
    print("-" * 70)

    exact_duplicates = records[
        records.duplicated("URL", keep=False)
    ]

    normalized_duplicates = records[
        records.duplicated("normalized_url", keep=False)
    ]

    print(f"Exact duplicate rows: {len(exact_duplicates)}")
    print(f"Normalized duplicate rows: {len(normalized_duplicates)}")

    if not exact_duplicates.empty:
        print("\nExact duplicates:")
        print(
            exact_duplicates[
                ["URL", "result", "phishing_probability"]
            ].to_string(index=False)
        )

    if not normalized_duplicates.empty:
        print("\nNormalized duplicates:")
        print(
            normalized_duplicates[
                ["URL", "normalized_url", "result"]
            ].to_string(index=False)
        )

    # Show the false positives for manual inspection
    print("\nFALSE POSITIVE RECORDS")
    print("-" * 70)

    false_positives = records[
        records["result"] == "False positive"
    ]

    for _, row in false_positives.iterrows():
        print(
            f"\nURL: {row['URL']}"
            f"\nProbability: {row['phishing_probability']:.4f}"
            f"\nPath: {row['path']}"
            f"\nQuery present: {row['has_query']}"
            f"\nFragment present: {row['has_fragment']}"
            f"\nTrailing slash: {row['trailing_slash']}"
        )

    print("\nAUDIT COMPLETED")
    print(f"Saved report: {output_file}")
    print("Only legitimate LegitPhish validation records were used.")
    print("Production model and threshold were not modified.")
    print("Frozen test partition was not used.")


if __name__ == "__main__":
    main()
