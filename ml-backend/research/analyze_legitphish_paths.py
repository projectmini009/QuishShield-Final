
import pandas as pd

df = pd.read_csv("url_features_extracted1.csv")

print("\n========== CLASS DISTRIBUTION ==========\n")
print(df["ClassLabel"].value_counts(dropna=False))

# Previously established mapping:
# 0 = Phishing
# 1 = Legitimate

df = df.dropna(subset=["ClassLabel"]).copy()
df["ClassLabel"] = df["ClassLabel"].astype(int)

df["Class"] = df["ClassLabel"].map({
    0: "Phishing",
    1: "Legitimate"
})

# --------------------------------------------------
# 1. Path distribution
# --------------------------------------------------

df["Path Type"] = df["path_length"].apply(
    lambda x: (
        "No path" if x == 0
        else "Root slash only" if x == 1
        else "Longer path"
    )
)

print("\n========== PATH DISTRIBUTION BY CLASS ==========\n")

path_counts = pd.crosstab(
    df["Class"],
    df["Path Type"]
)

print(path_counts.to_string())

print("\n========== PATH PERCENTAGES BY CLASS ==========\n")

path_percentages = pd.crosstab(
    df["Class"],
    df["Path Type"],
    normalize="index"
) * 100

print(path_percentages.round(2).to_string())

# --------------------------------------------------
# 2. Query parameter distribution
# --------------------------------------------------

df["Query Type"] = df["query_param_count"].apply(
    lambda x: (
        "No query" if x == 0
        else "1-2 parameters" if x <= 2
        else "3-5 parameters" if x <= 5
        else "More than 5 parameters"
    )
)

print("\n========== QUERY DISTRIBUTION BY CLASS ==========\n")

query_counts = pd.crosstab(
    df["Class"],
    df["Query Type"]
)

print(query_counts.to_string())

print("\n========== QUERY PERCENTAGES BY CLASS ==========\n")

query_percentages = pd.crosstab(
    df["Class"],
    df["Query Type"],
    normalize="index"
) * 100

print(query_percentages.round(2).to_string())

# --------------------------------------------------
# 3. Legitimate examples with paths and queries
# --------------------------------------------------

legitimate = df[df["ClassLabel"] == 1]

print("\n========== LEGITIMATE URLS WITH LONGER PATHS ==========\n")

examples = legitimate[legitimate["path_length"] > 1]

print("Count:", len(examples))

for url in examples["URL"].head(20):
    print(url)

print("\n========== LEGITIMATE URLS WITH QUERY PARAMETERS ==========\n")

examples = legitimate[legitimate["query_param_count"] > 0]

print("Count:", len(examples))

for url in examples["URL"].head(20):
    print(url)
