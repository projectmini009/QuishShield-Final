
import joblib
import pandas as pd

from train_model import extract_url_features

DATASET = "PhiUSIIL_Phishing_URL_Dataset.csv"
MODEL_FILE = "quishshield_model.joblib"

artifact = joblib.load(MODEL_FILE)
model = artifact["model"]
feature_names = artifact["feature_names"]

def phishing_probability(features):
    row = pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names
    )
    probabilities = model.predict_proba(row)[0]
    classes = list(model.classes_)
    return probabilities[classes.index(0)] * 100

# --------------------------------------------------
# PART 1: Isolate individual feature effects
# --------------------------------------------------

print("\n========== PART 1: FEATURE EFFECT TEST ==========")

base_url = "https://www.google.com"
base_features = extract_url_features(base_url)

print(f"\nBaseline URL: {base_url}")
print(f"Baseline phishing probability: {phishing_probability(base_features):.2f}%")

changes = {
    "path_length": 7,
    "query_length": 0,
    "slash_count": 3,
    "special_char_count": 6,
    "url_length": 30,
    "question_mark_count": 1,
    "equals_count": 1,
}

for feature, value in changes.items():
    modified = base_features.copy()
    modified[feature] = value

    print(
        f"{feature}: {value} "
        f"-> {phishing_probability(modified):.2f}% phishing"
    )

# Test the complete feature combinations from the examples
test_urls = [
    "https://www.google.com",
    "https://www.google.com/search?q=weather",
    "https://www.amazon.com",
    "https://www.amazon.com/s?k=books",
    "https://example.org/about#contact",
]

print("\n========== PART 2: COMPLETE URL TESTS ==========")

for url in test_urls:
    features = extract_url_features(url)
    print(f"{phishing_probability(features):.2f}% phishing | {url}")

# --------------------------------------------------
# PART 3: Inspect feature patterns in training data
# --------------------------------------------------

print("\n========== PART 3: TRAINING DATA ANALYSIS ==========")

df = pd.read_csv(DATASET, usecols=["URL", "label"])
df = df.dropna(subset=["URL", "label"]).copy()
df["URL"] = df["URL"].astype(str).str.strip()
df["label"] = pd.to_numeric(df["label"], errors="coerce")
df = df.dropna(subset=["label"])
df = df[df["label"].isin([0, 1])]

# Match the URL cleaning and duplicate handling used in training
df = df.drop_duplicates(subset=["URL"]).reset_index(drop=True)

print("\nRows analyzed:", len(df))
print("Label meanings: 0 = phishing, 1 = legitimate")

print("\nHTTPS percentage by class:")
df["is_https"] = df["URL"].apply(
    lambda url: extract_url_features(url)["is_https"]
)
print(
    pd.crosstab(
        df["label"],
        df["is_https"],
        normalize="index"
    ).round(4) * 100
)

# Extract selected features from the training URLs
selected_features = [
    "url_length",
    "path_length",
    "query_length",
    "slash_count",
    "special_char_count",
    "is_https",
]

print("\nExtracting training URL features...")
feature_rows = [
    extract_url_features(url)
    for url in df["URL"]
]

feature_df = pd.DataFrame(feature_rows)
feature_df["label"] = df["label"].values

print("\nAverage feature values by class:")
print(
    feature_df.groupby("label")[selected_features]
    .mean()
    .round(3)
)

print("\nMedian feature values by class:")
print(
    feature_df.groupby("label")[selected_features]
    .median()
    .round(3)
)

print("\n========== INVESTIGATION FINISHED ==========")
