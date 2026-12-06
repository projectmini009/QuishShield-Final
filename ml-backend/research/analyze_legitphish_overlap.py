
import pandas as pd
from urllib.parse import urlsplit

# ==========================================
# 1. LOAD BOTH DATASETS
# ==========================================

main = pd.read_csv("combined_url_features.csv")
supplementary = pd.read_csv("url_features_extracted1.csv")

supplementary = supplementary.dropna(
    subset=["ClassLabel"]
).copy()

print("\n========== DATASET SIZES ==========\n")

print("Main dataset:", len(main))
print("Supplementary dataset:", len(supplementary))


# ==========================================
# 2. NORMALIZE URLS
# ==========================================

def normalize_url(url):
    return str(url).strip().lower().rstrip("/")

def extract_hostname(url):
    try:
        return (urlsplit(str(url)).hostname or "").lower()
    except Exception:
        return ""

main["normalized_url"] = main["URL"].apply(normalize_url)
supplementary["normalized_url"] = supplementary["URL"].apply(normalize_url)

main["hostname"] = main["URL"].apply(extract_hostname)
supplementary["hostname"] = supplementary["URL"].apply(extract_hostname)


# ==========================================
# 3. EXACT URL OVERLAP
# ==========================================

main_urls = set(main["normalized_url"])
supp_urls = set(supplementary["normalized_url"])

overlap_urls = main_urls.intersection(supp_urls)

print("\n========== URL OVERLAP ==========\n")

print("Main unique URLs:", len(main_urls))
print("Supplementary unique URLs:", len(supp_urls))
print("Overlapping URLs:", len(overlap_urls))

if supp_urls:
    print(
        "Supplementary overlap percentage:",
        round(len(overlap_urls) / len(supp_urls) * 100, 2),
        "%"
    )


# ==========================================
# 4. HOSTNAME OVERLAP
# ==========================================

main_hosts = set(main["hostname"])
supp_hosts = set(supplementary["hostname"])

main_hosts.discard("")
supp_hosts.discard("")

overlap_hosts = main_hosts.intersection(supp_hosts)

print("\n========== HOSTNAME OVERLAP ==========\n")

print("Main unique hostnames:", len(main_hosts))
print("Supplementary unique hostnames:", len(supp_hosts))
print("Overlapping hostnames:", len(overlap_hosts))

if supp_hosts:
    print(
        "Supplementary hostname overlap percentage:",
        round(len(overlap_hosts) / len(supp_hosts) * 100, 2),
        "%"
    )


# ==========================================
# 5. LABEL AGREEMENT FOR OVERLAPPING URLS
# ==========================================

main_labels = (
    main.drop_duplicates("normalized_url")
        .set_index("normalized_url")["label"]
)

supp_labels = (
    supplementary.drop_duplicates("normalized_url")
        .set_index("normalized_url")["ClassLabel"]
)

common = list(overlap_urls)

if common:

    comparison = pd.DataFrame({
        "main_label": main_labels.loc[common],
        "supplementary_label": supp_labels.loc[common]
    })

    print("\n========== OVERLAPPING URL LABELS ==========\n")

    print(
        pd.crosstab(
            comparison["main_label"],
            comparison["supplementary_label"]
        )
    )

    print(
        "\nLabel agreement:",
        round(
            (
                comparison["main_label"]
                == comparison["supplementary_label"]
            ).mean() * 100,
            2
        ),
        "%"
    )


# ==========================================
# 6. HOSTNAMES WITH BOTH LABELS
# ==========================================

all_data = pd.concat([
    main[["hostname", "label"]].rename(
        columns={"label": "class"}
    ),
    supplementary[["hostname", "ClassLabel"]].rename(
        columns={"ClassLabel": "class"}
    )
], ignore_index=True)

all_data = all_data[all_data["hostname"] != ""]

host_label_counts = (
    all_data.groupby("hostname")["class"]
    .nunique()
)

mixed_hosts = host_label_counts[host_label_counts > 1]

print("\n========== MIXED-LABEL HOSTNAMES ==========\n")

print("Hostnames with both classes:", len(mixed_hosts))

print("\nSample mixed-label hostnames:")

for hostname in mixed_hosts.index[:20]:
    print(hostname)


print("\nOverlap investigation completed.")
