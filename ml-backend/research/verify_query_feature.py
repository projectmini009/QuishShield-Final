
import pandas as pd
from urllib.parse import urlsplit

df = pd.read_csv("url_features_extracted1.csv")
df = df.dropna(subset=["ClassLabel"]).copy()

# Count actual query parameters directly from each URL
def actual_query_count(url):
    try:
        query = urlsplit(str(url)).query

        if not query:
            return 0

        return len([
            item for item in query.split("&")
            if item
        ])
    except Exception:
        return -1

df["actual_query_count"] = df["URL"].apply(
    actual_query_count
)

print("\n========== STORED VS ACTUAL QUERY COUNTS ==========\n")

print(pd.crosstab(
    df["ClassLabel"],
    [
        df["query_param_count"],
        df["actual_query_count"]
    ]
).to_string())

print("\n========== LEGITIMATE EXAMPLES ==========\n")

legitimate = df[df["ClassLabel"] == 1]

for _, row in legitimate.head(15).iterrows():
    print("URL:", row["URL"])
    print("Stored query_param_count:", row["query_param_count"])
    print("Actual query count:", row["actual_query_count"])
    print("-" * 60)

print("\n========== QUERY FEATURE SUMMARY ==========\n")

print(
    df.groupby("ClassLabel")[
        ["query_param_count", "actual_query_count"]
    ].describe().round(2).to_string()
)

print("\n========== FEATURE AGREEMENT ==========\n")

agreement = (
    df["query_param_count"] == df["actual_query_count"]
).mean() * 100

print(f"Exact agreement: {agreement:.2f}%")
