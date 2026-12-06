
from pathlib import Path
import pandas as pd

RESULTS_PATH = (
    Path(__file__).resolve().parent
    / "validation_false_positive_results"
    / "trailing_slash_sensitivity.csv"
)

def main():
    print("\nQUISHSHIELD — ROOT VS NON-ROOT SENSITIVITY")
    print("=" * 70)

    data = pd.read_csv(RESULTS_PATH)

    # Root URL: path consists only of "/"
    data["url_type"] = data["original_path"].apply(
        lambda path: (
            "Root URL"
            if str(path) == "/"
            else "Non-root URL"
        )
    )

    print(f"\nTotal records: {len(data)}")

    print("\nRECORD COUNTS")
    print("-" * 70)
    print(
        data.groupby(["url_type", "original_prediction"])
        .size()
        .unstack(fill_value=0)
        .to_string()
    )

    print("\nPROBABILITY COMPARISON")
    print("-" * 70)

    summary = data.groupby("url_type").agg(
        records=("URL", "size"),
        original_average=("original_probability", "mean"),
        modified_average=("modified_probability", "mean"),
        average_change=("probability_change", "mean"),
        original_phishing_count=(
            "original_prediction",
            lambda values: (values == "Phishing").sum()
        ),
        modified_phishing_count=(
            "modified_prediction",
            lambda values: (values == "Phishing").sum()
        ),
        changed_predictions=("prediction_changed", "sum")
    )

    print(summary.round(4).to_string())

    print("\nINDIVIDUAL ROOT URL RESULTS")
    print("-" * 70)

    root = data[data["url_type"] == "Root URL"]

    for _, row in root.iterrows():
        print(
            f"\n{row['URL']}"
            f"\nOriginal: {row['original_probability']:.4f}"
            f"\nModified: {row['modified_probability']:.4f}"
            f"\nChanged classification: {row['prediction_changed']}"
        )

    print("\nINDIVIDUAL NON-ROOT URL RESULTS")
    print("-" * 70)

    non_root = data[data["url_type"] == "Non-root URL"]

    for _, row in non_root.iterrows():
        print(
            f"\n{row['URL']}"
            f"\nOriginal: {row['original_probability']:.4f}"
            f"\nModified: {row['modified_probability']:.4f}"
            f"\nChanged classification: {row['prediction_changed']}"
        )

    output_path = RESULTS_PATH.parent / "root_vs_nonroot_summary.csv"
    summary.to_csv(output_path)

    print("\nDIAGNOSTIC COMPLETED")
    print(f"Summary saved to: {output_path}")
    print("No model, threshold, or dataset files were modified.")
    print("Only the existing validation experiment output was analysed.")

if __name__ == "__main__":
    main()
