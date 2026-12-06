
from pathlib import Path
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = BACKEND_DIR / "combined_group_split.csv"

FP_PATH = (
    BACKEND_DIR
    / "research"
    / "risk_engine"
    / "validation_false_positive_results"
    / "validation_false_positives.csv"
)

FEATURES = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "subdomain_count",
    "is_https",
    "is_ip_address",
    "digit_ratio",
    "special_char_count",
    "slash_count",
    "has_punycode",
    "has_suspicious_term",
    "hostname_has_hyphen",
]

def main():
    print("\nQUISHSHIELD — SOURCE FEATURE PROFILE")
    print("=" * 65)

    columns = ["URL", "label", "source", "split"] + FEATURES

    data = pd.read_csv(
        DATASET_PATH,
        usecols=columns
    )

    validation = data[
        data["split"].astype(str).str.lower() == "validation"
    ].copy()

    del data

    # Only legitimate validation URLs are compared.
    legitimate = validation[validation["label"] == 1].copy()

    false_positives = pd.read_csv(
        FP_PATH,
        usecols=["URL"]
    )

    false_positives["is_false_positive"] = True

    legitimate = legitimate.merge(
        false_positives,
        on="URL",
        how="left",
        validate="one_to_one"
    )

    legitimate["is_false_positive"] = (
        legitimate["is_false_positive"].fillna(False)
    )

    print("\nLEGITIMATE VALIDATION COUNTS")
    print("-" * 65)

    print(
        legitimate.groupby("source")
        .agg(
            total=("URL", "size"),
            false_positives=("is_false_positive", "sum")
        )
        .to_string()
    )

    print("\nAVERAGE URL FEATURES BY SOURCE")
    print("-" * 65)

    print(
        legitimate.groupby("source")[FEATURES]
        .mean()
        .round(3)
        .to_string()
    )

    print("\nLEGITPHISH: FALSE POSITIVES VS CORRECT PREDICTIONS")
    print("-" * 65)

    legitphish = legitimate[
        legitimate["source"] == "LegitPhish"
    ]

    profile = legitphish.groupby("is_false_positive")[FEATURES].mean()

    profile.index = [
        "Correctly classified legitimate"
        if not value else "False positive"
        for value in profile.index
    ]

    print(profile.round(3).to_string())

    print("\nDiagnostic completed.")
    print("Only legitimate validation records were analysed.")
    print("No model, threshold, or evaluation files were modified.")
    print("The frozen test partition was not used.")

if __name__ == "__main__":
    main()
