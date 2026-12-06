
from pathlib import Path
import pandas as pd

file_path = Path(__file__).parent / "PhiUSIIL_Phishing_URL_Dataset.csv"

if not file_path.exists():
    print("Dataset not found!")
    print("Expected location:", file_path)
    print("\nPlease copy the CSV file into the ml-backend folder.")
else:
    print("Loading dataset...")
    df = pd.read_csv(file_path)

    print("\nDataset loaded successfully!")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst five rows:")
    print(df.head().to_string())

    print("\nMissing values per column:")
    print(df.isnull().sum().to_string())


print("\nLabel distribution:")
print(df["label"].value_counts().sort_index())

print("\nLabel distribution as proportions:")
print(df["label"].value_counts(normalize=True).sort_index().round(4))

print("\nSample URLs and labels:")
print(df[["URL", "label"]].head(10).to_string(index=False))

print("\nDuplicate URLs:", df["URL"].duplicated().sum())
print("Unique labels:", sorted(df["label"].unique()))
