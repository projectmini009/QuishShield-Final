
import pandas as pd
from pathlib import Path

file_path = Path(__file__).resolve().parent / "combined_url_features.csv"

df = pd.read_csv(file_path)

print("========== HOSTNAME GROUP ANALYSIS ==========")

print("\nTotal URL rows:", len(df))
print("Unique hostnames:", df["hostname"].nunique())

group_info = df.groupby("hostname").agg(
    url_count=("URL", "count"),
    label_count=("label", "nunique"),
    phishing_urls=("label", lambda x: (x == 0).sum()),
    legitimate_urls=("label", lambda x: (x == 1).sum())
)

single_label = group_info[group_info["label_count"] == 1]
mixed_label = group_info[group_info["label_count"] > 1]

print("\nHostnames containing only one class:", len(single_label))
print("Hostnames containing both classes:", len(mixed_label))

print("\nURL count per hostname:")
print(group_info["url_count"].describe())

print("\nLargest hostname groups:")
print(
    group_info.sort_values("url_count", ascending=False)
    .head(15)
)

print("\nExamples of hostnames with both classes:")
print(mixed_label.head(20))

print("\n========== ANALYSIS COMPLETE ==========")
