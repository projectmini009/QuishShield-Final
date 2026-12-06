
import pandas as pd
from urllib.parse import urlsplit

OLD_FILE = "PhiUSIIL_Phishing_URL_Dataset.csv"
NEW_FILE = "url_features_extracted1.csv"


def normalize_host(url):
    try:
        host = (urlsplit(str(url).strip()).hostname or "").lower()

        if host.startswith("www."):
            host = host[4:]

        return host
    except Exception:
        return ""


print("Loading datasets...")

old = pd.read_csv(OLD_FILE, usecols=["URL", "label"])
new = pd.read_csv(NEW_FILE, usecols=["URL", "ClassLabel"])

old["label"] = pd.to_numeric(old["label"], errors="coerce")
new["ClassLabel"] = pd.to_numeric(
    new["ClassLabel"], errors="coerce"
)

old = old.dropna(subset=["URL", "label"])
new = new.dropna(subset=["URL", "ClassLabel"])

old = old[old["label"].isin([0, 1])].copy()
new = new[new["ClassLabel"].isin([0, 1])].copy()

old["URL"] = old["URL"].astype(str).str.strip()
new["URL"] = new["URL"].astype(str).str.strip()

old = old.drop_duplicates(subset=["URL"])
new = new.drop_duplicates(subset=["URL"])

# Normalize exact URL comparison
old["url_key"] = old["URL"].str.lower()
new["url_key"] = new["URL"].str.lower()

print("\n========== EXACT URL LABEL COMPARISON ==========")

exact = old[["url_key", "label"]].merge(
    new[["url_key", "ClassLabel"]],
    on="url_key",
    how="inner"
)

print("Exact overlapping URLs:", len(exact))
print(
    "Same labels:",
    (exact["label"] == exact["ClassLabel"]).sum()
)
print(
    "Conflicting labels:",
    (exact["label"] != exact["ClassLabel"]).sum()
)

conflicts = exact[exact["label"] != exact["ClassLabel"]]

if len(conflicts):
    print("\nSample exact URL conflicts:")
    print(conflicts.head(20).to_string(index=False))

# Compare hostnames
old["hostname"] = old["URL"].apply(normalize_host)
new["hostname"] = new["URL"].apply(normalize_host)

old = old[old["hostname"] != ""]
new = new[new["hostname"] != ""]

print("\n========== HOSTNAME LABEL COMPARISON ==========")

old_domains = old.groupby("hostname")["label"].agg(
    old_rows="size",
    old_classes=lambda x: tuple(sorted(set(x)))
).reset_index()

new_domains = new.groupby("hostname")["ClassLabel"].agg(
    new_rows="size",
    new_classes=lambda x: tuple(sorted(set(x)))
).reset_index()

shared = old_domains.merge(
    new_domains,
    on="hostname",
    how="inner"
)

print("Shared hostnames:", len(shared))

# A domain is conflicting if either dataset labels it differently
# from the other dataset's observed class.
shared["conflict"] = shared.apply(
    lambda row: any(
        a != b
        for a in row["old_classes"]
        for b in row["new_classes"]
    ),
    axis=1
)

conflicting_domains = shared[shared["conflict"]]

print("Hostnames with conflicting labels:", len(conflicting_domains))
print(
    "Hostnames with consistent labels:",
    len(shared) - len(conflicting_domains)
)

print("\nSample conflicting hostnames:")

print(
    conflicting_domains[
        [
            "hostname",
            "old_rows",
            "old_classes",
            "new_rows",
            "new_classes"
        ]
    ].head(30).to_string(index=False)
)

print("\n========== ANALYSIS COMPLETE ==========")
