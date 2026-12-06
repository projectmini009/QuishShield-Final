
import pandas as pd
from urllib.parse import urlsplit

# ==========================================
# 1. LOAD AND CLEAN DATASET
# ==========================================

df = pd.read_csv("url_features_extracted1.csv")

df = (
    df.dropna(subset=["ClassLabel"])
      .copy()
      .reset_index(drop=True)
)

print("Dataset loaded successfully.")
print("Total records:", len(df))


# ==========================================
# 2. EXTRACT FEATURES DIRECTLY FROM URL
# ==========================================

def actual_features(url):
    url = str(url)
    parts = urlsplit(url)

    hostname = parts.hostname or ""

    # Count subdomains
    hostname_parts = hostname.split(".") if hostname else []
    subdomain_count = max(0, len(hostname_parts) - 2)

    return {
        "actual_url_length": len(url),
        "actual_path_length": len(parts.path),
        "actual_query_length": len(parts.query),
        "actual_subdomain_count": subdomain_count,
        "actual_digit_count": sum(c.isdigit() for c in url),
        "actual_dot_count": url.count("."),
        "actual_slash_count": url.count("/"),
        "actual_https": int(parts.scheme.lower() == "https")
    }


actual = pd.DataFrame(
    df["URL"].apply(actual_features).tolist(),
    index=df.index
)


# ==========================================
# 3. COMPARE STORED AND ACTUAL FEATURES
# ==========================================

comparisons = {
    "url_length": "actual_url_length",
    "path_length": "actual_path_length",
    "subdomain_count": "actual_subdomain_count",
    "number_of_digits": "actual_digit_count",
    "dot_count": "actual_dot_count",
    "https_flag": "actual_https"
}

print("\n========== FEATURE COMPARISON ==========\n")

for stored, calculated in comparisons.items():

    if stored not in df.columns:
        print(f"{stored}: Column not found in dataset.")
        continue

    stored_values = pd.to_numeric(
        df[stored],
        errors="coerce"
    )

    actual_values = actual[calculated]

    matches = stored_values.eq(actual_values)

    valid_records = stored_values.notna()

    if valid_records.sum() == 0:
        print(f"{stored}: No valid values to compare.")
        continue

    agreement = (
        matches[valid_records].mean() * 100
    )

    print(
        f"{stored}: {agreement:.2f}% match "
        f"({matches[valid_records].sum()} / "
        f"{valid_records.sum()})"
    )


# ==========================================
# 4. DISPLAY SAMPLE URL COMPARISONS
# ==========================================

print("\n========== SAMPLE RECORDS ==========\n")

for i in range(min(15, len(df))):

    print("URL:", df.loc[i, "URL"])

    print(
        "Stored path_length:",
        df.loc[i, "path_length"]
    )

    print(
        "Actual path_length:",
        actual.loc[i, "actual_path_length"]
    )

    print(
        "Stored url_length:",
        df.loc[i, "url_length"]
    )

    print(
        "Actual url_length:",
        actual.loc[i, "actual_url_length"]
    )

    print("-" * 50)


# ==========================================
# 5. FINAL SUMMARY
# ==========================================

print("\n========== DATASET SUMMARY ==========\n")

print("Total records:", len(df))

print("\nClass distribution:")

print(
    df["ClassLabel"]
      .value_counts()
      .sort_index()
      .rename(index={
          0: "Phishing",
          1: "Legitimate"
      })
)

print("\nFeature consistency inspection completed.")
