
from pathlib import Path
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = BACKEND_DIR / "combined_group_split.csv"

OUTPUT_PATH = (
    BACKEND_DIR
    / "research"
    / "risk_engine"
    / "training_path_length_distribution.csv"
)


def main():
    print("\nQUISHSHIELD — TRAINING PATH LENGTH DISTRIBUTION")
    print("=" * 75)

    df = pd.read_csv(DATASET_PATH)

    # Strictly use training records only
    train = df[df["split"] == "train"].copy()

    print(f"\nTotal dataset records: {len(df)}")
    print(f"Training records used: {len(train)}")
    print("Validation/test records excluded.")

    required_columns = ["URL", "label", "path_length"]

    missing = [
        col for col in required_columns
        if col not in train.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Dataset convention: 0 = Phishing, 1 = Legitimate
    train["class_name"] = train["label"].map({
        0: "Phishing",
        1: "Legitimate"
    })

    train["path_length_group"] = train["path_length"].apply(
        lambda value:
            "0" if value == 0
            else "1" if value == 1
            else "2–5" if value <= 5
            else "6–10" if value <= 10
            else "Above 10"
    )

    print("\nCLASS COUNTS BY EXACT PATH LENGTH")
    print("-" * 75)

    exact = pd.crosstab(
        train["path_length"],
        train["class_name"]
    )

    exact["Total"] = exact.sum(axis=1)
    exact["Phishing percentage"] = (
        exact["Phishing"] / exact["Total"] * 100
    )

    print(exact.round(2).to_string())

    print("\nCLASS DISTRIBUTION BY PATH LENGTH GROUP")
    print("-" * 75)

    grouped = pd.crosstab(
        train["path_length_group"],
        train["class_name"]
    )

    grouped["Total"] = grouped.sum(axis=1)
    grouped["Phishing percentage"] = (
        grouped["Phishing"] / grouped["Total"] * 100
    )

    print(grouped.round(2).to_string())

    print("\nSUMMARY")
    print("-" * 75)

    zero = train[train["path_length"] == 0]
    nonzero = train[train["path_length"] > 0]

    for name, subset in [
        ("Path length = 0", zero),
        ("Path length > 0", nonzero)
    ]:
        if len(subset) == 0:
            continue

        phishing_pct = (
            (subset["label"] == 0).mean() * 100
        )

        print(
            f"{name}: {len(subset)} records | "
            f"Phishing: {phishing_pct:.2f}% | "
            f"Legitimate: {100 - phishing_pct:.2f}%"
        )

    # Save the grouped distribution
    grouped.to_csv(OUTPUT_PATH)

    print("\nAnalysis completed.")
    print(f"Report saved to: {OUTPUT_PATH}")
    print("Only the training partition was analyzed.")
    print("No model, threshold, or dataset records were modified.")


if __name__ == "__main__":
    main()
