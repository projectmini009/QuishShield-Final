
import pandas as pd

df = pd.read_csv("combined_group_split.csv")

# Examine training data only
train = df[df["split"] == "train"].copy()

# Classify URL paths using the existing extracted feature
def classify_path(length):
    if length == 0:
        return "No path"
    elif length == 1:
        return "Root slash only"
    else:
        return "Longer path"

train["path_type"] = train["path_length"].apply(classify_path)

path_order = ["No path", "Root slash only", "Longer path"]

print("\n========== TRAINING PATH DISTRIBUTION ==========\n")

counts = pd.crosstab(
    [train["source"], train["label"]],
    train["path_type"]
).reindex(columns=path_order, fill_value=0)

print(counts.to_string())

print("\n========== PATH DISTRIBUTION PERCENTAGES ==========\n")

percentages = pd.crosstab(
    [train["source"], train["label"]],
    train["path_type"],
    normalize="index"
).reindex(columns=path_order, fill_value=0) * 100

print(percentages.round(2).to_string())

print("\n========== PHISHING VS LEGITIMATE ==========\n")

overall = pd.crosstab(
    train["label"],
    train["path_type"],
    normalize="index"
).reindex(columns=path_order, fill_value=0) * 100

print(overall.round(2).to_string())

print("\nLabel mapping: 0 = Phishing, 1 = Legitimate")
