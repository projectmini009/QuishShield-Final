
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_DIR))

from train_model import extract_url_features

DATA_PATH = BACKEND_DIR / "combined_group_split.csv"

df = pd.read_csv(DATA_PATH)
df = df[df["split"] == "validation"].copy()
df = df.reset_index(drop=True)

# Load stored feature values
features = [
    "url_length", "hostname_length", "path_length",
    "query_length", "subdomain_count", "is_https",
    "is_ip_address", "digit_count", "digit_ratio",
    "special_char_count", "at_symbol_count",
    "hyphen_count", "dot_count", "slash_count",
    "question_mark_count", "equals_count",
    "ampersand_count", "percent_encoding_count",
    "has_punycode", "has_suspicious_term",
    "hostname_has_double_dot", "hostname_has_hyphen",
    "https_token_in_hostname",
]

stored = df[features].apply(
    pd.to_numeric, errors="coerce"
)

# Re-extract
records = [
    extract_url_features(url)
    for url in df["URL"]
]

extracted = pd.DataFrame(
    records, columns=features
).apply(
    pd.to_numeric, errors="coerce"
)

# Apply the promising digit_ratio normalization
extracted["digit_ratio"] = (
    extracted["digit_ratio"].round(16)
)

print("\nREMAINING FEATURE DIFFERENCE AUDIT")
print("=" * 60)

reports = []

for feature in features:

    a = stored[feature].to_numpy(dtype=float)
    b = extracted[feature].to_numpy(dtype=float)

    equal = (
        (a == b)
        | (np.isnan(a) & np.isnan(b))
    )

    mismatch_count = int((~equal).sum())

    if mismatch_count:
        valid = np.isfinite(a) & np.isfinite(b)

        max_difference = (
            float(np.max(np.abs(a[valid] - b[valid])))
            if valid.any() else None
        )

        reports.append({
            "feature": feature,
            "mismatched_rows": mismatch_count,
            "max_absolute_difference": max_difference,
        })

if reports:
    report = pd.DataFrame(reports)
    print(report.to_string(index=False))
else:
    print("All feature values match exactly.")

# Show sample mismatches
print("\nSAMPLE REMAINING DIFFERENCES")

shown = 0

for feature in features:

    a = stored[feature].to_numpy(dtype=float)
    b = extracted[feature].to_numpy(dtype=float)

    equal = (
        (a == b)
        | (np.isnan(a) & np.isnan(b))
    )

    indices = np.flatnonzero(~equal)

    for i in indices[:3]:

        print({
            "URL": df.iloc[i]["URL"],
            "feature": feature,
            "stored": repr(a[i]),
            "extracted": repr(b[i]),
        })

        shown += 1

        if shown >= 15:
            break

    if shown >= 15:
        break

print("\nTotal remaining mismatched feature cells:",
      sum(item["mismatched_rows"] for item in reports))

print("Validation rows:", len(df))
print("Production model unchanged.")
print("Frozen test partition not used.")
