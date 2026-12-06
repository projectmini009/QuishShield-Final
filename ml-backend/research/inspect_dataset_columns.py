
import pandas as pd

files = [
    "PhiUSIIL_Phishing_URL_Dataset.csv",
    "url_features_extracted1.csv"
]

for filename in files:
    print("\n" + "=" * 75)
    print("FILE:", filename)
    print("=" * 75)

    df = pd.read_csv(filename, nrows=5)

    print("\nColumns:")
    for column in df.columns:
        print("-", column)

    print("\nSample records:")
    print(df.head(3).to_string(index=False))
