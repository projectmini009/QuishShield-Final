
import pandas as pd
from pathlib import Path

file_path = Path("url_features_extracted1.csv")

if not file_path.exists():
    print("ERROR: Dataset file not found!")
    print("Expected location:", file_path.resolve())
    raise SystemExit

print("Reading supplementary dataset...")
df = pd.read_csv(file_path, low_memory=False)

print("\n========== DATASET OVERVIEW ==========")
print("File:", file_path.resolve())
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\n========== COLUMN NAMES ==========")
for column in df.columns:
    print("-", column)

print("\n========== FIRST 10 ROWS ==========")
print(df.head(10).to_string())

print("\n========== DATA TYPES ==========")
print(df.dtypes.to_string())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum().to_string())

print("\n========== POSSIBLE URL COLUMNS ==========")
for column in df.columns:
    if any(word in column.lower() for word in ["url", "domain", "link"]):
        print("\nColumn:", column)
        print(df[column].head(10).to_string(index=False))

print("\n========== POSSIBLE LABEL COLUMNS ==========")
for column in df.columns:
    if any(word in column.lower() for word in ["label", "class", "status", "type"]):
        print("\nColumn:", column)
        print(df[column].value_counts(dropna=False).head(20).to_string())

print("\n========== INSPECTION COMPLETE ==========")
