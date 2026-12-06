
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

OUTPUT_DIR = (
    BACKEND_DIR
    / "research"
    / "risk_engine"
    / "validation_false_positive_results"
)

def main():
    print("\nQUISHSHIELD — VALIDATION SOURCE AUDIT")
    print("=" * 60)

    # Read the existing false-positive report.
    false_positives = pd.read_csv(FP_PATH)

    # Read the dataset in chunks and retain validation rows only.
    validation_chunks = []

    for chunk in pd.read_csv(
        DATASET_PATH,
        usecols=["URL", "label", "source", "split"],
        chunksize=100000
    ):
        validation_chunk = chunk[
            chunk["split"].astype(str).str.lower() == "validation"
        ].copy()

        if not validation_chunk.empty:
            validation_chunks.append(validation_chunk)

    validation = pd.concat(validation_chunks, ignore_index=True)

    del validation_chunks

    # Match the false positives to their original data source.
    matched = false_positives[
        ["URL", "phishing_probability"]
    ].merge(
        validation[["URL", "label", "source"]],
        on="URL",
        how="left",
        validate="one_to_one"
    )

    if matched["source"].isna().any():
        raise ValueError("Some false positives could not be matched.")

    print("\nFALSE POSITIVES BY ORIGINAL SOURCE")
    print("-" * 60)

    print(
        matched.groupby("source")
        .agg(
            false_positive_count=("URL", "size"),
            average_phishing_probability=(
                "phishing_probability", "mean"
            )
        )
        .sort_values("false_positive_count", ascending=False)
        .to_string()
    )

    # Calculate legitimate validation records and false positives
    # for each source.
    legitimate = validation[validation["label"] == 1].copy()

    source_totals = (
        legitimate.groupby("source")
        .size()
        .rename("legitimate_validation_count")
    )

    source_fp = (
        matched.groupby("source")
        .size()
        .rename("false_positive_count")
    )

    summary = pd.concat(
        [source_totals, source_fp],
        axis=1
    ).fillna(0)

    summary["false_positive_count"] = (
        summary["false_positive_count"].astype(int)
    )

    summary["false_positive_rate"] = (
        summary["false_positive_count"]
        / summary["legitimate_validation_count"]
    )

    summary = summary.sort_values(
        "false_positive_rate",
        ascending=False
    )

    print("\nLEGITIMATE VALIDATION ERROR RATE BY SOURCE")
    print("-" * 60)
    print(summary.to_string())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    matched.to_csv(
        OUTPUT_DIR / "false_positive_source_details.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "false_positive_source_summary.csv"
    )

    print("\nReports saved:")
    print(OUTPUT_DIR / "false_positive_source_details.csv")
    print(OUTPUT_DIR / "false_positive_source_summary.csv")

    print("\nSource audit completed.")
    print("Only validation records were analysed.")
    print("Production model and frozen test files were not modified.")


if __name__ == "__main__":
    main()
