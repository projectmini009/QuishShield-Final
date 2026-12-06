
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "combined_url_features.csv"
OUTPUT_FILE = BASE_DIR / "combined_group_split.csv"


def show_split(name, data):
    print(f"\n{name}")
    print("-" * 45)

    print("Rows:", len(data))
    print("Unique hostnames:", data["hostname"].nunique())

    counts = data["label"].value_counts().sort_index()

    for label in [0, 1]:
        count = int(counts.get(label, 0))
        percentage = count / len(data) * 100 if len(data) else 0

        meaning = "Phishing" if label == 0 else "Legitimate"
        print(f"{meaning}: {count} ({percentage:.2f}%)")


def main():
    print("Loading combined dataset...")

    df = pd.read_csv(INPUT_FILE)

    X = df.drop(
        columns=["URL", "label", "hostname", "source"]
    )

    y = df["label"]
    groups = df["hostname"]

    print("Total rows:", len(df))
    print("Total features:", len(X.columns))
    print("Unique hostname groups:", groups.nunique())

    # First split: 80% development data, 20% test data.
    first_split = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    train_val_indices, test_indices = next(
        first_split.split(X, y, groups)
    )

    # Second split: divide the remaining 80% into
    # 60% training and 20% validation overall.
    X_train_val = X.iloc[train_val_indices]
    y_train_val = y.iloc[train_val_indices]
    groups_train_val = groups.iloc[train_val_indices]

    second_split = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=42
    )

    train_relative, val_relative = next(
        second_split.split(
            X_train_val,
            y_train_val,
            groups_train_val
        )
    )

    train_indices = train_val_indices[train_relative]
    val_indices = train_val_indices[val_relative]

    # Assign split names.
    df["split"] = ""

    df.loc[train_indices, "split"] = "train"
    df.loc[val_indices, "split"] = "validation"
    df.loc[test_indices, "split"] = "test"

    # Verify no hostname appears in multiple splits.
    train_hosts = set(df.loc[df["split"] == "train", "hostname"])
    val_hosts = set(df.loc[df["split"] == "validation", "hostname"])
    test_hosts = set(df.loc[df["split"] == "test", "hostname"])

    assert train_hosts.isdisjoint(val_hosts)
    assert train_hosts.isdisjoint(test_hosts)
    assert val_hosts.isdisjoint(test_hosts)

    print("\n========== SPLIT RESULTS ==========")

    show_split("TRAINING SET", df[df["split"] == "train"])
    show_split("VALIDATION SET", df[df["split"] == "validation"])
    show_split("TEST SET", df[df["split"] == "test"])

    print("\n========== HOSTNAME LEAKAGE CHECK ==========")
    print("Train/validation overlap:", len(train_hosts & val_hosts))
    print("Train/test overlap:", len(train_hosts & test_hosts))
    print("Validation/test overlap:", len(val_hosts & test_hosts))

    print("\nSaving split dataset...")

    df.to_csv(OUTPUT_FILE, index=False)

    print("Saved:", OUTPUT_FILE)
    print("\n========== GROUP SPLITTING COMPLETE ==========")


if __name__ == "__main__":
    main()
