
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

from train_model import extract_url_features

BASE_DIR = Path(__file__).resolve().parent

OLD_FILE = BASE_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv"
NEW_FILE = BASE_DIR / "url_features_extracted1.csv"
OUTPUT_FILE = BASE_DIR / "combined_url_features.csv"


def normalize_url_key(url):
    """Normalize scheme and hostname, but preserve case-sensitive paths."""
    url = str(url).strip()

    if "://" not in url:
        url = "http://" + url

    try:
        parts = urlsplit(url)

        return (
            parts.scheme.lower()
            + "://"
            + (parts.netloc or "").lower()
            + parts.path
            + ("?" + parts.query if parts.query else "")
            + ("#" + parts.fragment if parts.fragment else "")
        )
    except ValueError:
        return url


def get_hostname(url):
    try:
        value = str(url).strip()

        if "://" not in value:
            value = "http://" + value

        hostname = urlsplit(value).hostname

        if hostname:
            hostname = hostname.lower()
            if hostname.startswith("www."):
                hostname = hostname[4:]
            return hostname

    except ValueError:
        pass

    return ""


def main():
    print("Loading datasets...")

    old_df = pd.read_csv(OLD_FILE, usecols=["URL", "label"])
    new_df = pd.read_csv(NEW_FILE, usecols=["URL", "ClassLabel"])

    old_df = old_df.rename(columns={"label": "label"})
    new_df = new_df.rename(columns={"ClassLabel": "label"})

    old_df["source"] = "PhiUSIIL"
    new_df["source"] = "LegitPhish"

    combined = pd.concat([old_df, new_df], ignore_index=True)

    combined = combined.dropna(subset=["URL", "label"])
    combined["URL"] = combined["URL"].astype(str).str.strip()
    combined["label"] = pd.to_numeric(
        combined["label"], errors="coerce"
    )

    combined = combined.dropna(subset=["label"])
    combined = combined[combined["label"].isin([0, 1])].copy()
    combined["label"] = combined["label"].astype(int)

    combined["url_key"] = combined["URL"].apply(normalize_url_key)

    print("\nRows before duplicate removal:", len(combined))

    # Check whether the same normalized URL has conflicting labels.
    label_counts = combined.groupby("url_key")["label"].nunique()
    conflicts = label_counts[label_counts > 1]

    if len(conflicts) > 0:
        print("\nERROR: Conflicting URL labels detected!")
        print("Number of conflicting URLs:", len(conflicts))
        print(combined[
            combined["url_key"].isin(conflicts.index)
        ].head(20))
        print("\nNo output dataset was created.")
        return

    # Remove duplicate URLs only after confirming their labels agree.
    combined = combined.drop_duplicates(
        subset=["url_key"], keep="first"
    ).copy()

    combined["hostname"] = combined["URL"].apply(get_hostname)

    print("Rows after duplicate removal:", len(combined))
    print("\nCombined label counts:")
    print(combined["label"].value_counts().sort_index())

    print("\nExtracting QuishShield URL features...")

    feature_records = combined["URL"].apply(
        extract_url_features
    ).tolist()

    features = pd.DataFrame(feature_records)

    # Keep URL and metadata separate from the 23 model features.
    result = pd.concat(
        [
            combined[["URL", "label", "hostname", "source"]]
                .reset_index(drop=True),
            features.reset_index(drop=True)
        ],
        axis=1
    )

    result.to_csv(OUTPUT_FILE, index=False)

    print("\n========== DATASET PREPARATION COMPLETE ==========")
    print("Output:", OUTPUT_FILE)
    print("Total unique URLs:", len(result))
    print("Feature count:", len(features.columns))
    print("Unique hostnames:", result["hostname"].nunique())
    print("\nLabel meanings: 0 = phishing, 1 = legitimate")
    print("\nDataset source counts:")
    print(result["source"].value_counts())
    print("\nLabel counts:")
    print(result["label"].value_counts().sort_index())


if __name__ == "__main__":
    main()
