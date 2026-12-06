
import sys
from pathlib import Path
from decimal import Decimal, ROUND_DOWN

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_DIR))

from train_model import extract_url_features

DATA_PATH = BACKEND_DIR / "combined_group_split.csv"

FEATURES = [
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

QUANTUM = Decimal("0.0000000000000001")

def truncate_16(value):
    if pd.isna(value):
        return np.nan

    return float(
        Decimal(str(float(value))).quantize(
            QUANTUM,
            rounding=ROUND_DOWN
        )
    )

print("\nQUISHSHIELD — TRAIN / VALIDATION FEATURE PARITY")
print("=" * 60)

# Load only training and validation records.
df = pd.read_csv(
    DATA_PATH,
    usecols=["URL", "split"] + FEATURES
)

df = df[df["split"].isin(["train", "validation"])].copy()

for partition in ["train", "validation"]:

    part = df[df["split"] == partition].reset_index(drop=True)

    stored = part[FEATURES].apply(
        pd.to_numeric, errors="coerce"
    )

    extracted_records = [
        extract_url_features(url)
        for url in part["URL"]
    ]

    extracted = pd.DataFrame(
        extracted_records,
        columns=FEATURES
    ).apply(
        pd.to_numeric, errors="coerce"
    )

    extracted["digit_ratio"] = (
        extracted["digit_ratio"].apply(truncate_16)
    )

    a = stored.to_numpy(dtype=float)
    b = extracted.to_numpy(dtype=float)

    equal = (
        (a == b)
        | (np.isnan(a) & np.isnan(b))
    )

    mismatch_cells = int((~equal).sum())
    mismatch_rows = int((~equal).any(axis=1).sum())

    print(f"\n{partition.upper()} PARTITION")
    print("Rows:", len(part))
    print("Feature mismatch cells:", mismatch_cells)
    print("Rows with mismatches:", mismatch_rows)

    if mismatch_cells:
        for j, feature in enumerate(FEATURES):
            count = int((~equal[:, j]).sum())
            if count:
                print(f"  {feature}: {count} mismatches")

print("\nAudit complete.")
print("Production model unchanged.")
print("Frozen test partition not loaded or used.")
