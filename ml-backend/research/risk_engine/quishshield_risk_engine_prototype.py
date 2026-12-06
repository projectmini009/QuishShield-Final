
"""QuishShield standalone explainable risk-engine prototype.

Diagnostic prototype only. It does not load, modify, or retrain the
production model and does not perform QR decoding, OCR, network reputation
lookups, or live website verification.

Run from ml-backend:
    python research/risk_engine/quishshield_risk_engine_prototype.py
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple


PHISHING_THRESHOLD = 0.45
POLICY_VERSION = "prototype-2.0"


class Category(str, Enum):
    SAFE = "Safe"
    SUSPICIOUS = "Suspicious"
    HIGH_RISK = "High Risk"
    CRITICAL = "Critical"


@dataclass
class Evidence:
    """Evidence supplied by upstream analyzers; no evidence is inferred."""

    qr_input: bool = False
    qr_decode: Optional[bool] = None
    url_valid: Optional[bool] = None
    phishing_probability: Optional[float] = None
    ocr_completed: Optional[bool] = None
    social_engineering_cues: Tuple[str, ...] = field(default_factory=tuple)
    brand_claim_present: bool = False
    brand_domain_checked: Optional[bool] = None
    brand_domain_mismatch: Optional[bool] = None
    brand_name: Optional[str] = None


@dataclass
class Assessment:
    category: Category
    reasons: list
    warnings: list
    evidence_summary: dict
    policy_version: str = POLICY_VERSION
    disclaimer: str = (
        "Assessment based on available local evidence. Safe means no warning "
        "indicators were detected by the completed checks; it is not a "
        "guarantee that a website is safe."
    )

    def to_dict(self):
        return {
            "category": self.category.value,
            "reasons": self.reasons,
            "warnings": self.warnings,
            "evidence_summary": self.evidence_summary,
            "policy_version": self.policy_version,
            "disclaimer": self.disclaimer,
        }


def assess(evidence: Evidence) -> Assessment:
    """Apply transparent, local-evidence risk-assessment rules."""

    reasons = []
    warnings = []
    limitations = []
    warning_families = set()

    # Input failures are not risk categories.
    if evidence.qr_input and evidence.qr_decode is not True:
        raise ValueError("The uploaded QR code was not successfully decoded.")

    if evidence.url_valid is not True:
        raise ValueError(
            "A valid HTTP/HTTPS destination URL has not been established."
        )

    probability = evidence.phishing_probability
    if (
        probability is None
        or isinstance(probability, bool)
        or not isinstance(probability, (int, float))
        or not 0 <= probability <= 1
    ):
        raise ValueError("A valid URL-model phishing probability is unavailable.")

    # Warning family 1: URL model.
    if probability >= PHISHING_THRESHOLD:
        warning_families.add("url_model")
        warnings.append(
            f"The URL model flagged this URL (phishing probability "
            f"{probability:.1%}; signal threshold {PHISHING_THRESHOLD:.0%})."
        )

    # Warning family 2: OCR social-engineering cues.
    if evidence.social_engineering_cues:
        warning_families.add("ocr_context")
        warnings.append(
            "Potential social-engineering language was identified: "
            + ", ".join(evidence.social_engineering_cues)
            + "."
        )

    # Warning family 3: claimed brand does not match destination domain.
    if evidence.brand_claim_present:
        if evidence.brand_domain_checked is True:
            if evidence.brand_domain_mismatch is True:
                warning_families.add("brand_mismatch")
                who = (
                    f" ({evidence.brand_name})"
                    if evidence.brand_name
                    else ""
                )
                warnings.append(
                    f"The brand named in the visible text{who} does not "
                    "match the destination domain."
                )
            elif evidence.brand_domain_mismatch is not False:
                limitations.append(
                    "The brand/domain consistency result is unavailable."
                )
        else:
            limitations.append(
                "A claimed brand was detected, but its destination-domain "
                "check is incomplete."
            )

    # Missing OCR evidence must never be treated as evidence of no cues.
    if evidence.qr_input and evidence.ocr_completed is not True:
        limitations.append(
            "OCR/context analysis was incomplete, so visible-text "
            "social-engineering cues were not fully evaluated."
        )

    # Preserve limitations in the explanation.
    warnings.extend(limitations)

    warning_count = len(warning_families)

    # Three independent warning families: strongest local evidence.
    if warning_count == 3:
        reasons.append(
            "All three independent warning-signal families were detected."
        )
        reasons.extend(warnings)
        return _assessment(
            Category.CRITICAL, reasons, warnings, evidence,
            warning_families, limitations
        )

    # Two independent warning families.
    if warning_count == 2:
        reasons.append(
            "Two independent warning-signal families were detected."
        )
        reasons.extend(warnings)
        return _assessment(
            Category.HIGH_RISK, reasons, warnings, evidence,
            warning_families, limitations
        )

    # One warning family, or incomplete evidence without stronger warnings.
    if warning_count == 1:
        reasons.append(
            "One warning-signal family was detected; further verification "
            "is warranted."
        )
        reasons.extend(warnings)
        return _assessment(
            Category.SUSPICIOUS, reasons, warnings, evidence,
            warning_families, limitations
        )

    if limitations:
        reasons.append(
            "No warning indicators were detected in the available evidence, "
            "but one or more applicable checks were incomplete."
        )
        reasons.extend(limitations)
        return _assessment(
            Category.SUSPICIOUS, reasons, warnings, evidence,
            warning_families, limitations
        )

    # No warning families and all applicable checks completed.
    reasons.append(
        "No local warning indicators were detected by the completed checks."
    )
    reasons.append(
        "This is not a guarantee of safety; new or unknown threats may not "
        "be detected."
    )
    return _assessment(
        Category.SAFE, reasons, warnings, evidence,
        warning_families, limitations
    )


def _assessment(
    category,
    reasons,
    warnings,
    evidence,
    warning_families,
    limitations,
):
    summary = {
        "qr_input": evidence.qr_input,
        "qr_decode": evidence.qr_decode,
        "url_valid": evidence.url_valid,
        "phishing_probability": evidence.phishing_probability,
        "url_model_threshold": PHISHING_THRESHOLD,
        "ocr_completed": evidence.ocr_completed,
        "social_engineering_cue_count": len(
            evidence.social_engineering_cues
        ),
        "brand_claim_present": evidence.brand_claim_present,
        "brand_domain_checked": evidence.brand_domain_checked,
        "brand_domain_mismatch": evidence.brand_domain_mismatch,
        "warning_families": sorted(warning_families),
        "warning_family_count": len(warning_families),
        "incomplete_evidence": bool(limitations),
        "limitations": list(limitations),
    }

    return Assessment(category, reasons, warnings, summary)


def run_demo():
    """Synthetic examples; these do not assess real websites."""

    examples = [
        (
            "Safe: no warnings and all applicable checks complete",
            Evidence(
                url_valid=True,
                phishing_probability=0.10,
            ),
        ),
        (
            "Suspicious: one URL-model warning",
            Evidence(
                url_valid=True,
                phishing_probability=0.80,
            ),
        ),
        (
            "High Risk: URL-model and OCR warnings",
            Evidence(
                qr_input=True,
                qr_decode=True,
                url_valid=True,
                phishing_probability=0.80,
                ocr_completed=True,
                social_engineering_cues=("urgent_payment_request",),
            ),
        ),
        (
            "Critical: all three warning families",
            Evidence(
                qr_input=True,
                qr_decode=True,
                url_valid=True,
                phishing_probability=0.80,
                ocr_completed=True,
                social_engineering_cues=("urgent_payment_request",),
                brand_claim_present=True,
                brand_domain_checked=True,
                brand_domain_mismatch=True,
                brand_name="Example Bank",
            ),
        ),
    ]

    print("QUISHSHIELD - RISK ENGINE PROTOTYPE DEMO")
    print("Synthetic examples only; no real websites are assessed.\n")

    for title, evidence in examples:
        result = assess(evidence)
        print(f"{title}: {result.category.value}")
        for reason in result.reasons:
            print(f"  - {reason}")
        print()


if __name__ == "__main__":
    run_demo()
