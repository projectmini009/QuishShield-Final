"""Cautious brand-claim / destination-domain consistency check.

A brand is "claimed" ONLY when its name (or a brand-specific phrase) appears in
confidently-read OCR text. Brand keywords inside the URL, and page appearance,
are never used to establish a claim. If no single brand can be established the
result is UNKNOWN and no mismatch is ever asserted.

The mapping below is intentionally small and human-maintainable. It is NOT
exhaustive: a brand missing from the table is simply not checked.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from urllib.parse import urlsplit

# brand -> (aliases found in text, official registrable domains)
# Ambiguous English words (apple, amazon, chase, ups) use phrase aliases only.
BRANDS: dict[str, dict] = {
    "PayPal": {"aliases": ["paypal"], "domains": ["paypal.com", "paypal.me"]},
    "Microsoft": {"aliases": ["microsoft", "office 365", "outlook.com", "onedrive"],
                  "domains": ["microsoft.com", "office.com", "live.com", "outlook.com", "microsoftonline.com", "onedrive.com"]},
    "Google": {"aliases": ["google account", "gmail", "google drive", "google pay"],
               "domains": ["google.com", "gmail.com", "goo.gl", "withgoogle.com"]},
    "Apple": {"aliases": ["apple id", "icloud", "apple pay", "app store"],
              "domains": ["apple.com", "icloud.com"]},
    "Amazon": {"aliases": ["amazon prime", "amazon account", "amazon.com", "amazon pay"],
               "domains": ["amazon.com", "amazon.co.uk", "amazon.in", "amazon.de", "amzn.to", "a.co"]},
    "Netflix": {"aliases": ["netflix"], "domains": ["netflix.com"]},
    "Facebook": {"aliases": ["facebook"], "domains": ["facebook.com", "fb.com", "fb.me"]},
    "Instagram": {"aliases": ["instagram"], "domains": ["instagram.com"]},
    "WhatsApp": {"aliases": ["whatsapp"], "domains": ["whatsapp.com", "wa.me"]},
    "LinkedIn": {"aliases": ["linkedin"], "domains": ["linkedin.com", "lnkd.in"]},
    "DHL": {"aliases": ["dhl express", "dhl delivery", "dhl parcel", "dhl.com"], "domains": ["dhl.com"]},
    "FedEx": {"aliases": ["fedex"], "domains": ["fedex.com"]},
    "UPS": {"aliases": ["ups tracking", "ups delivery", "united parcel service", "ups.com"], "domains": ["ups.com"]},
    "USPS": {"aliases": ["usps"], "domains": ["usps.com"]},
    "Chase": {"aliases": ["chase bank", "jpmorgan chase", "chase online"], "domains": ["chase.com", "jpmorgan.com"]},
    "Wells Fargo": {"aliases": ["wells fargo"], "domains": ["wellsfargo.com"]},
    "Bank of America": {"aliases": ["bank of america"], "domains": ["bankofamerica.com", "bofa.com"]},
    "HSBC": {"aliases": ["hsbc"], "domains": ["hsbc.com", "hsbc.co.uk"]},
    "DocuSign": {"aliases": ["docusign"], "domains": ["docusign.com", "docusign.net"]},
    "Dropbox": {"aliases": ["dropbox"], "domains": ["dropbox.com"]},
}

STATUS_UNKNOWN = "unknown"          # brand could not be established
STATUS_CONSISTENT = "consistent"
STATUS_MISMATCH = "mismatch"


@dataclass
class BrandResult:
    status: str                       # unknown | consistent | mismatch
    brand_claim_present: bool         # a single brand was established from text
    brand_domain_checked: bool
    brand_domain_mismatch: bool | None
    brand: str | None = None
    matched_text: str | None = None
    destination_host: str | None = None
    official_domains: tuple = ()
    detail: str = ""

    def to_dict(self):
        d = asdict(self)
        d["official_domains"] = list(self.official_domains)
        return d


def _compile():
    out = {}
    for brand, spec in BRANDS.items():
        out[brand] = [(a, re.compile(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])")) for a in spec["aliases"]]
    return out


_PATTERNS = _compile()


def host_matches_domain(host: str, domain: str) -> bool:
    host = (host or "").lower().rstrip(".")
    return host == domain or host.endswith("." + domain)


def check_brand_consistency(text: str, url: str) -> BrandResult:
    """``text`` must already be normalised, confident OCR text (may be empty)."""

    host = None
    try:
        host = urlsplit(url if "://" in url else "https://" + url).hostname
    except ValueError:
        host = None

    if not text or not text.strip():
        return BrandResult(STATUS_UNKNOWN, False, False, None, destination_host=host,
                           detail="No readable text was available, so no brand claim could be established.")

    lowered = text.lower()
    found: dict[str, str] = {}
    for brand, pats in _PATTERNS.items():
        for alias, rx in pats:
            if rx.search(lowered):
                found[brand] = alias
                break

    if not found:
        return BrandResult(STATUS_UNKNOWN, False, False, None, destination_host=host,
                           detail="No known brand was named in the visible text; brand consistency was not assessed.")

    if len(found) > 1:
        return BrandResult(STATUS_UNKNOWN, False, False, None, destination_host=host,
                           detail="More than one brand was named in the visible text ("
                                  + ", ".join(sorted(found))
                                  + "), so a single claimed brand could not be established.")

    brand, alias = next(iter(found.items()))
    official = tuple(BRANDS[brand]["domains"])

    if not host:
        return BrandResult(STATUS_UNKNOWN, False, False, None, brand, alias, None, official,
                           "The destination host could not be determined.")

    if any(host_matches_domain(host, d) for d in official):
        return BrandResult(STATUS_CONSISTENT, True, True, False, brand, alias, host, official,
                           f"The text names {brand} and the destination ({host}) is an official {brand} domain.")

    return BrandResult(STATUS_MISMATCH, True, True, True, brand, alias, host, official,
                       f"The text names {brand}, but the destination ({host}) is not one of its known official domains "
                       f"({', '.join(official)}). This is a warning sign, not proof; the table of official domains is not exhaustive.")
