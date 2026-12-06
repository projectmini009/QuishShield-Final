
from pathlib import Path
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = BACKEND_DIR / "combined_group_split.csv"

OUTPUT_PATH = (
    BACKEND_DIR
    / "research"
    / "risk_engine"
    / "training_path_length_source_audit.csv"
)


def main():
    print("\nQUISHSHIELD — PATH LENGTH BY DATASET SOURCE")
    print("=" * 75)

    df = pd.read_csv(DATASET_PATH)

    # Strictly restrict analysis to training records
    train = df[df["split"] == "train"].copy()

    required = ["source", "label", "path_length"]
    missing = [col for col in required if col not in train.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    train["class_name"] = train["label"].map({
        0: "Phishing",
        1: "Legitimate"
    })

    def classify_path(value):
        if value == 0:
            return "0"
        elif value == 1:
            return "1"
        elif value <= 5:
            return "2-5"
        elif value <= 10:
            return "6-10"
        return "Above 10"

    train["path_group"] = train["path_length"].apply(classify_path)

    summary = (
        train.groupby(["source", "path_group", "class_name"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    for column in ["Phishing", "Legitimate"]:
        if column not in summary.columns:
            summary[column] = 0

    summary["Total"] = summary["Phishing"] + summary["Legitimate"]

    summary["Phishing percentage"] = (
        summary["Phishing"] / summary["Total"] * 100
    )

    print("\nCLASS DISTRIBUTION BY SOURCE AND PATH GROUP")
    print("-" * 75)
    print(summary.round(2).to_string(index=False))

    print("\nZERO VS NONZERO PATH LENGTH BY SOURCE")
    print("-" * 75)

    train["path_status"] = train["path_length"].apply(
        lambda value: "Zero" if value == 0 else "Nonzero"
    )

    comparison = (
        train.groupby(["source", "path_status", "class_name"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    for column in ["Phishing", "Legitimate"]:
        if column not in comparison.columns:
            comparison[column] = 0

    comparison["Total"] = (
        comparison["Phishing"] + comparison["Legitimate"]
    )

    comparison["Phishing percentage"] = (
        comparison["Phishing"] / comparison["Total"] * 100
    )

    print(comparison.round(2).to_string(index=False))

    print("\nSOURCE TOTALS")
    print("-" * 75)

    source_totals = (
        train.groupby(["source", "class_name"])
        .size()
        .unstack(fill_value=0)
    )

    source_totals["Total"] = source_totals.sum(axis=1)
    print(source_totals.to_string())

    summary.to_csv(OUTPUT_PATH, index=False)

    print("\nAudit completed.")
    print(f"Saved report: {OUTPUT_PATH}")
    print("Training partition only.")
    print("No model or production files were modified.")
    print("Validation and frozen test partitions were excluded.")


if __name__ == "__main__":
    main()
