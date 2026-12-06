
import pandas as pd

from train_model import extract_url_features

df = pd.read_csv(
    "PhiUSIIL_Phishing_URL_Dataset.csv",
    usecols=["URL", "label"]
)

df = df.dropna(subset=["URL", "label"]).copy()
df["URL"] = df["URL"].astype(str).str.strip()
df["label"] = pd.to_numeric(df["label"], errors="coerce")
df = df.dropna(subset=["label"])
df = df[df["label"].isin([0, 1])]
df = df.drop_duplicates(subset=["URL"])

print("\n========== LEGITIMATE URL SAMPLES ==========")

legitimate = df[df["label"] == 1].sample(
    n=15, random_state=42
)

for url in legitimate["URL"]:
    print(url)

print("\n========== PHISHING URL SAMPLES ==========")

phishing = df[df["label"] == 0].sample(
    n=15, random_state=42
)

for url in phishing["URL"]:
    print(url)

print("\n========== URL STRUCTURE COUNTS ==========")

features = pd.DataFrame([
    extract_url_features(url)
    for url in df["URL"]
])

features["label"] = df["label"].values

for label, name in [(0, "Phishing"), (1, "Legitimate")]:
    subset = features[features["label"] == label]

    print(f"\n{name}:")
    print("Total URLs:", len(subset))
    print("URLs with paths:", (subset["path_length"] > 0).sum())
    print("URLs with queries:", (subset["query_length"] > 0).sum())
    print("URLs using HTTPS:", (subset["is_https"] == 1).sum())
    print("URLs using HTTP:", (subset["is_https"] == 0).sum())

print("\n========== INSPECTION COMPLETE ==========")
