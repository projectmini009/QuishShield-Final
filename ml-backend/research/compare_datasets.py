
import pandas as pd
from urllib.parse import urlsplit
from pathlib import Path

NEW_FILE = Path("url_features_extracted1.csv")
OLD_FILE = Path("PhiUSIIL_Phishing_URL_Dataset.csv")


def get_url_info(url):
    try:
        parsed = urlsplit(str(url).strip())
        hostname = (parsed.hostname or "").lower()

        # Ignore www when comparing hostnames
        if hostname.startswith("www."):
            hostname = hostname[4:]

        return {
            "hostname": hostname,
            "has_path": bool(parsed.path and parsed.path != "/"),
            "has_query": bool(parsed.query),
            "is_https": parsed.scheme.lower() == "https",
        }
    except Exception:
        return {
            "hostname": "",
            "has_path": False,
            "has_query": False,
            "is_https": False,
        }


print("Loading datasets...")

new_df = pd.read_csv(NEW_FILE, usecols=["URL", "ClassLabel"])
old_df = pd.read_csv(OLD_FILE, usecols=["URL", "label"])

new_df["ClassLabel"] = pd.to_numeric(
    new_df["ClassLabel"], errors="coerce"
)
old_df["label"] = pd.to_numeric(
    old_df["label"], errors="coerce"
)

new_df = new_df.dropna(subset=["URL", "ClassLabel"]).copy()
old_df = old_df.dropna(subset=["URL", "label"]).copy()

new_df["URL"] = new_df["URL"].astype(str).str.strip()
old_df["URL"] = old_df["URL"].astype(str).str.strip()

new_df = new_df[new_df["ClassLabel"].isin([0, 1])]
old_df = old_df[old_df["label"].isin([0, 1])]

new_df = new_df.drop_duplicates(subset=["URL"])
old_df = old_df.drop_duplicates(subset=["URL"])

# Extract URL structure from raw URLs
new_info = pd.DataFrame(
    [get_url_info(url) for url in new_df["URL"]]
)
new_df = new_df.reset_index(drop=True).join(new_info)

old_info = pd.DataFrame(
    [get_url_info(url) for url in old_df["URL"]]
)
old_df = old_df.reset_index(drop=True).join(old_info)

print("\n========== LEGITPHISH URL STRUCTURE ==========")

for label, name in [(0, "Phishing"), (1, "Legitimate")]:
    subset = new_df[new_df["ClassLabel"] == label]

    print(f"\n{name} (ClassLabel={label})")
    print("Total:", len(subset))
    print("URLs with meaningful paths:", subset["has_path"].sum())
    print("URLs with queries:", subset["has_query"].sum())
    print("HTTPS URLs:", subset["is_https"].sum())
    print("HTTP/other URLs:", (~subset["is_https"]).sum())
    print("Unique hostnames:", subset["hostname"].nunique())

print("\n========== LEGITIMATE URL EXAMPLES WITH PATHS ==========")

legit_paths = new_df[
    (new_df["ClassLabel"] == 1) & new_df["has_path"]
]

print("Count:", len(legit_paths))
for url in legit_paths["URL"].head(15):
    print(url)

print("\n========== LEGITIMATE URL EXAMPLES WITH QUERIES ==========")

legit_queries = new_df[
    (new_df["ClassLabel"] == 1) & new_df["has_query"]
]

print("Count:", len(legit_queries))
for url in legit_queries["URL"].head(15):
    print(url)

print("\n========== CROSS-DATASET OVERLAP ==========")

old_urls = set(old_df["URL"].str.lower())
new_urls = set(new_df["URL"].str.lower())

exact_overlap = old_urls.intersection(new_urls)

old_hosts = set(old_df["hostname"]) - {""}
new_hosts = set(new_df["hostname"]) - {""}

hostname_overlap = old_hosts.intersection(new_hosts)

print("PhiUSIIL unique URLs:", len(old_urls))
print("LegitPhish unique URLs:", len(new_urls))
print("Exact URL overlaps:", len(exact_overlap))
print("Overlapping hostnames (www ignored):", len(hostname_overlap))

print("\nSample overlapping hostnames:")
for hostname in sorted(hostname_overlap)[:20]:
    print(hostname)

print("\n========== COMPARISON COMPLETE ==========")
