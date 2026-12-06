
"""QuishShield OCR and social-engineering context analysis prototype.

This module is deliberately separate from app.py and the production ML model.
It reads visible text in an image (including text surrounding a QR code),
then reports cautious phrase-based social-engineering indicators.

It does NOT decode QR payloads, visit URLs, verify brands, or establish that a
message or website is malicious. QR decoding remains the responsibility of the
existing OpenCV QR endpoint. EasyOCR may download its model weights the first
time it is initialized.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


MAX_IMAGE_BYTES = 5 * 1024 * 1024

# Large images are downscaled before OCR to keep scan time predictable.
MAX_OCR_SIDE = 1600

# Minimum EasyOCR confidence required for a line to contribute
# to social-engineering cue detection.
# This is a provisional threshold that must be validated experimentally.
MIN_OCR_CUE_CONFIDENCE = 0.50

# Phrase patterns are grouped into evidence families. A family is counted at
# most once, even if several phrases from that family appear in the image.
CUE_PATTERNS: dict[str, tuple[str, ...]] = {
    "urgency_or_pressure": (
        r"\bact\s+now\b",
        r"\bimmediately\b",
        r"\burgent(?:ly)?\b",
        r"\bwithin\s+\d+\s*(?:minutes?|mins?|hours?|hrs?|days?)\b",
        r"\bexpires?\s+(?:today|soon|tonight|in\s+\d+)\b",
        r"\blast\s+chance\b",
        r"\bfinal\s+(?:notice|warning|reminder)\b",
        r"\btime[- ]sensitive\b",
        r"\bas\s+soon\s+as\s+possible\b",
    ),
    "account_verification_language": (
        r"\bverify\s+(?:your\s+)?(?:account|identity|login|email)\b",
        r"\bconfirm\s+(?:your\s+)?(?:account|identity|email)\b",
        r"\bsign[- ]?\s*in\s+to\s+(?:verify|unlock|secure)\s+(?:your\s+)?(?:account|identity|email)\b",
        r"\blog[- ]?\s*in\s+to\s+(?:verify|unlock|secure)\s+(?:your\s+)?(?:account|identity|email)\b",
    ),
    "credential_request": (
        r"\b(?:enter|provide|re-?enter)\s+(?:your\s+)?(?:password|credentials|login\s+(?:details|credentials))\b",
        r"\breset\s+your\s+password\b",
    ),
    "sensitive_code_request": (
        r"\b(?:enter|share|send|provide)\s+(?:your\s+|the\s+)?(?:otp|one[- ]time\s+(?:password|code)|verification\s+code|security\s+code|pin)\b",
        r"\bseed\s+phrase\b",
        r"\brecovery\s+phrase\b",
        r"\b(?:cvv|card\s+number)\b",
    ),
    "threat_or_account_consequence": (
        r"\baccount\s+(?:will\s+be|has\s+been|is)\s+(?:suspended|blocked|locked|disabled|closed|limited)\b",
        r"\baccount\s+(?:termination|suspension)\b",
        r"\baccess\s+will\s+be\s+(?:restricted|revoked|removed)\b",
        r"\bavoid\s+(?:account\s+)?(?:suspension|closure|penalt(?:y|ies))\b",
        r"\blegal\s+action\b",
        r"\b(?:suspicious|unusual|unauthori[sz]ed)\s+(?:activity|login|sign[- ]?in|access)\b",
        r"\bsecurity\s+alert\b",
    ),
    "payment_or_financial_request": (
        r"\bpayment\s+(?:required|overdue|failed|declined|pending)\b",
        r"\bpay\s+now\b",
        r"\bconfirm\s+(?:your\s+)?(?:card|bank|payment|billing)\b",
        r"\bupdate\s+(?:your\s+)?(?:payment|billing)\s+(?:method|details|information)\b",
        r"\brefund\s+(?:is\s+)?(?:waiting|pending|available)\b",
        r"\boutstanding\s+(?:balance|invoice|fee)\b",
        r"\bgift\s+cards?\b",
    ),
    "prize_or_reward_lure": (
        r"\bclaim\s+(?:your\s+)?(?:prize|reward|gift|bonus|cashback)\b",
        r"\byou(?:\s+have|'ve|\s+just)?\s+won\b",
        r"\bfree\s+(?:gift|prize|reward|iphone|voucher)\b",
        r"\bcongratulations\b.{0,40}\b(?:winner|selected|won)\b",
        r"\bexclusive\s+(?:offer|reward)\b",
    ),
    "delivery_or_parcel_lure": (
        r"\b(?:parcel|package|delivery|shipment)\b.{0,40}\b(?:could\s+not|couldn't|failed|undeliverable|on\s+hold|held)\b",
        r"\bfailed\s+delivery\b",
        r"\b(?:reschedule|confirm)\s+(?:your\s+)?delivery\b",
        r"\bpay\s+(?:a\s+)?(?:small\s+)?(?:customs|shipping|redelivery)\s+fee\b",
    ),
}

def normalize_ocr_text(text: str) -> str:
    """Normalise OCR text for matching: Unicode NFKC, remove zero-width
    characters, straighten quotes/dashes, collapse whitespace, lower-case.

    This does not "correct" OCR mistakes and makes no multilingual claims:
    patterns are English-only.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"[\u200b\u200c\u200d\u2060\ufeff]", "", text)
    text = (text.replace("\u2019", "'").replace("\u2018", "'")
                .replace("\u201c", '"').replace("\u201d", '"')
                .replace("\u2013", "-").replace("\u2014", "-"))
    return " ".join(text.split()).lower()


@dataclass
class OCRTextLine:
    text: str
    confidence: float


@dataclass
class OCRContextResult:
    ocr_completed: bool
    text_found: bool
    extracted_text: str
    lines: list[dict[str, Any]]
    social_engineering_cues: list[str]
    cue_details: dict[str, list[str]]
    warning: str | None
    confident_text: str = ""
    disclaimer: str = (
        "OCR phrase matches are contextual warning indicators only. "
        "They do not prove that a QR code, URL, or website is malicious."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class OCRContextAnalyzer:
    """Lazy EasyOCR analyzer. Create one instance and reuse it per process."""

    def __init__(self, languages: list[str] | None = None, gpu: bool = False):
        self.languages = languages or ["en"]
        self.gpu = gpu
        self._reader = None

    def _get_reader(self):
        if self._reader is None:
            # Import lazily so phrase-matching tests can run without loading
            # EasyOCR or downloading its model weights.
            import easyocr

            self._reader = easyocr.Reader(self.languages, gpu=self.gpu)
        return self._reader

    @staticmethod
    def _empty_result(warning: str) -> OCRContextResult:
        return OCRContextResult(
            ocr_completed=False,
            text_found=False,
            extracted_text="",
            lines=[],
            social_engineering_cues=[],
            cue_details={},
            warning=warning,
        )

    @staticmethod
    def _detect_cues(text: str) -> dict[str, list[str]]:
        normalized = normalize_ocr_text(text)
        matches: dict[str, list[str]] = {}

        for family, patterns in CUE_PATTERNS.items():
            found = [
                pattern
                for pattern in patterns
                if re.search(pattern, normalized, re.IGNORECASE)
            ]
            if found:
                matches[family] = found

        return matches

    def warm_up(self) -> None:
        """Load the OCR model now (optional) instead of on the first scan."""
        self._get_reader()

    def analyze_image_bytes(self, image_bytes: bytes) -> OCRContextResult:
        """Extract visible text and phrase cues from uploaded image bytes."""

        if not image_bytes:
            return self._empty_result("The uploaded image is empty.")

        if len(image_bytes) > MAX_IMAGE_BYTES:
            return self._empty_result("Image must be smaller than 5 MB.")

        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if image is None:
            return self._empty_result(
                "The image could not be decoded. Use a valid PNG or JPEG."
            )

        height, width = image.shape[:2]
        longest = max(height, width)
        if longest > MAX_OCR_SIDE:
            scale = MAX_OCR_SIDE / longest
            image = cv2.resize(
                image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )

        try:
            # detail=1 returns (bounding box, text, confidence) tuples.
            raw_results = self._get_reader().readtext(
                image,
                detail=1,
                paragraph=False
            )
        except Exception as exc:
            # Do not expose internal exception details in an API response.
            return self._empty_result(
                f"OCR processing failed ({type(exc).__name__}). "
                "Check the EasyOCR model setup."
            )

        lines: list[OCRTextLine] = []

        for item in raw_results:
            if len(item) < 3:
                continue

            text = str(item[1]).strip()
            if not text:
                continue

            try:
                confidence = float(item[2])
            except (TypeError, ValueError):
                confidence = 0.0

            lines.append(
                OCRTextLine(
                    text=text,
                    confidence=round(confidence, 4)
                )
            )

        # Preserve every OCR-detected line for transparency and debugging.
        extracted_text = "\n".join(line.text for line in lines)

        # Only sufficiently confident OCR lines contribute to cue detection.
        confident_text = "\n".join(
            line.text
            for line in lines
            if line.confidence >= MIN_OCR_CUE_CONFIDENCE
        )

        cue_details = self._detect_cues(confident_text)

        return OCRContextResult(
            ocr_completed=True,
            text_found=bool(lines),
            extracted_text=extracted_text,
            lines=[asdict(line) for line in lines],
            social_engineering_cues=list(cue_details.keys()),
            cue_details=cue_details,
            warning=None,
            confident_text=normalize_ocr_text(confident_text),
        )


# Phrase-only helper for quick unit testing without initializing OCR weights.
def detect_social_engineering_cues(text: str) -> dict[str, list[str]]:
    """Return matched cue families for supplied text; does not run OCR."""
    return OCRContextAnalyzer._detect_cues(text)


if __name__ == "__main__":
    print("QUISHSHIELD — OCR CONTEXT MODULE CHECK")

    sample = (
        "URGENT: Verify your account immediately. "
        "Your account will be suspended. Enter your password."
    )

    detected = detect_social_engineering_cues(sample)

    print("Phrase-only test input:", sample)
    print("Detected cue families:", ", ".join(detected) if detected else "None")

    for family, patterns in detected.items():
        print(f"  - {family}: {len(patterns)} matching phrase pattern(s)")

    print("\nMinimum OCR cue confidence:", MIN_OCR_CUE_CONFIDENCE)
    print(
        "\nThis check tests phrase matching only; "
        "it does not initialize OCR or assess a real QR image."
    )
