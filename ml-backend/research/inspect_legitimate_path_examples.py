
import pandas as pd

df = pd.read_csv("combined_url_features.csv")

legitimate = df[df["label"] == 1].copy()

# Show examples with a root slash
root_slash = legitimate[legitimate["path_length"] == 1]

# Show examples with longer paths
longer_paths = legitimate[legitimate["path_length"] > 1]

print("\n========== LEGITIMATE ROOT-SLASH EXAMPLES ==========\n")
print("Total:", len(root_slash))

for url in root_slash["URL"].head(15):
    print(url)

print("\n========== LEGITIMATE LONGER-PATH EXAMPLES ==========\n")
print("Total:", len(longer_paths))

for url in longer_paths["URL"].head(25):
    print(url)

print("\n========== LEGITIMATE URL SOURCE COUNTS ==========\n")
print(
    legitimate.groupby("source")["URL"]
    .count()
    .to_string()
)
