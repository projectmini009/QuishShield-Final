
import importlib.util
import os
import re
from pathlib import Path
from urllib.parse import urlsplit
from decimal import Decimal, ROUND_DOWN

import cv2
import numpy as np
import pandas as pd
import joblib

from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from train_model import extract_url_features

from brand_context import check_brand_consistency

from research.risk_engine.quishshield_ocr_context import (
    OCRContextAnalyzer
)

from research.risk_engine.quishshield_risk_engine_prototype import (
    Evidence,
    assess
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "quishshield_model.joblib"

PHISHING_THRESHOLD = 0.45

# Informational OCR wording retained in results but not
# counted as an independent risk-escalation signal.
NON_ESCALATING_OCR_CUES = frozenset({
    "account_verification_language",
})

# Match the digit_ratio precision used in the
# original training and validation feature data.
DIGIT_RATIO_QUANTUM = Decimal("0.0000000000000001")

MAX_IMAGE_SIZE = 5 * 1024 * 1024
MAX_URL_LENGTH = 2048
MAX_IMAGE_PIXELS = 25_000_000  # guards against decompression-bomb images

app = Flask(__name__)

# Reject oversized request bodies before they are buffered in memory.
# A small allowance covers multipart framing overhead.
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_SIZE + 64 * 1024

# Only the local development frontend may call this API from a browser.
CORS(
    app,
    resources={
        r"/api/*": {
            "origins": [
                r"^http://(localhost|127\.0\.0\.1)(:\d+)?$"
            ]
        }
    },
)

# OCR analyzer is initialized lazily.
# EasyOCR weights load only when an image is analyzed.
ocr_analyzer = OCRContextAnalyzer(gpu=False)
OCR_AVAILABLE = importlib.util.find_spec("easyocr") is not None

# Optional: QUISHSHIELD_PRELOAD_OCR=1 loads the OCR model at startup so the
# first image scan is not slow. Failure here is non-fatal.
if OCR_AVAILABLE and os.environ.get("QUISHSHIELD_PRELOAD_OCR") == "1":
    try:
        ocr_analyzer.warm_up()
        print("OCR model preloaded.")
    except Exception as exc:  # pragma: no cover
        print("OCR preload failed:", type(exc).__name__)


# --------------------------------------------------
# LOAD SELECTED MODEL
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Selected model not found: {MODEL_PATH}"
    )

artifact = joblib.load(MODEL_PATH)

if not isinstance(artifact, dict):
    raise ValueError(
        "Unexpected model artifact format. "
        "Expected a dictionary containing model and feature_names."
    )

model = artifact["model"]
feature_names = artifact["feature_names"]

if not hasattr(model, "predict_proba"):
    raise ValueError(
        "The selected model does not support predict_proba."
    )

if 0 not in list(model.classes_):
    raise ValueError(
        "Phishing class 0 is missing from the model."
    )

if "digit_ratio" not in feature_names:
    raise ValueError(
        "The digit_ratio feature is missing from the model."
    )

print("QuishShield ML model loaded successfully.")
print("Model:", type(model).__name__)
print("Features:", len(feature_names))
print("Phishing threshold:", PHISHING_THRESHOLD)
print("digit_ratio normalization: truncation to 16 decimal places")
print("OCR analyzer: initialized (lazy loading enabled)")


# --------------------------------------------------
# DIGIT RATIO NORMALIZATION
# --------------------------------------------------

def normalize_digit_ratio(value):
    """
    Truncate digit_ratio to 16 decimal places.

    This reproduces the numerical representation
    verified against the stored training and validation
    feature data.
    """

    if pd.isna(value):
        return np.nan

    return float(
        Decimal(str(float(value))).quantize(
            DIGIT_RATIO_QUANTUM,
            rounding=ROUND_DOWN
        )
    )


# --------------------------------------------------
# URL VALIDATION
# --------------------------------------------------

_EXPLICIT_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://")

# "scheme:" without "//" (mailto:, javascript:, tel:, data: ...) but not
# "host:port" such as example.com:8080/path.
_OPAQUE_SCHEME = re.compile(
    r"^[A-Za-z][A-Za-z0-9+.\-]*:(?!\d+(?:[/?#]|$))"
)


def validate_url(value):
    """Validate and lightly normalise a user-supplied web address.

    Returns (url, None) on success or (None, message) on failure.
    A bare domain such as "example.com/login" is accepted and analysed as
    "https://example.com/login". Only HTTP(S) URLs are supported.
    """

    if not isinstance(value, str):
        return None, "Please provide a URL as text."

    value = value.strip()

    if not value:
        return None, "Please enter a web address."

    if len(value) > MAX_URL_LENGTH:
        return None, (
            f"The URL is too long. Enter a URL of at most "
            f"{MAX_URL_LENGTH} characters."
        )

    if any(
        ch.isspace() or ord(ch) < 32 or ord(ch) == 127
        for ch in value
    ):
        return None, "The URL must not contain spaces or control characters."

    if _EXPLICIT_SCHEME.match(value):
        scheme = value.split("://", 1)[0].lower()

        if scheme not in ("http", "https"):
            return None, "Only HTTP and HTTPS web addresses are supported."

        candidate = value

    elif _OPAQUE_SCHEME.match(value) or value.startswith("//"):
        return None, "Only HTTP and HTTPS web addresses are supported."

    else:
        candidate = "https://" + value

    try:
        parsed = urlsplit(candidate)
        hostname = parsed.hostname

        if not hostname or "." not in hostname or hostname.endswith("."):
            return None, (
                "Enter a valid web address, such as https://example.com."
            )

        if parsed.username is not None and not parsed.hostname:
            return None, "The URL format is invalid."

        # Raises ValueError for malformed or out-of-range ports.
        _ = parsed.port

        return value, None

    except (ValueError, UnicodeError):
        return None, "The URL format is invalid."


# --------------------------------------------------
# URL ML PREDICTION
# --------------------------------------------------

def analyze_url_with_model(url):

    features = extract_url_features(url)

    # Reproduce the digit_ratio representation
    # used during model training and validation.
    features["digit_ratio"] = normalize_digit_ratio(
        features["digit_ratio"]
    )

    # Preserve the exact feature order used during training.
    row = pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names
    )

    probabilities = model.predict_proba(row)[0]

    classes = list(model.classes_)
    phishing_index = classes.index(0)

    # Model class 0 represents phishing.
    phishing_probability = float(
        probabilities[phishing_index]
    )

    # Apply the frozen validation-selected threshold.
    if phishing_probability >= PHISHING_THRESHOLD:
        prediction = 0
        verdict = "Potential phishing"
        risk_level = "High Risk"
    else:
        prediction = 1
        verdict = "Likely legitimate"
        risk_level = "Lower Risk"

    return {
        "prediction": prediction,
        "verdict": verdict,
        "risk_level": risk_level,
        "phishing_probability": round(
            phishing_probability, 6
        ),
        "threshold": PHISHING_THRESHOLD,
        "model_type": "HistGradientBoosting",
        "features_analyzed": len(feature_names),
    }


# --------------------------------------------------
# OCR IMAGE ANALYSIS
# --------------------------------------------------

def analyze_image_with_ocr(image_bytes):
    """
    Extract visible text from the original uploaded image.

    This does not decode the QR payload or visit the
    destination URL. OCR phrase matches are contextual
    indicators, not proof of malicious activity.
    """

    try:
        result = ocr_analyzer.analyze_image_bytes(image_bytes)
        return result.to_dict()

    except Exception as exc:

        app.logger.exception("OCR image analysis failed")

        # Return explicit incomplete evidence instead of
        # treating an OCR failure as an image with no cues.
        return {
            "ocr_completed": False,
            "text_found": False,
            "extracted_text": "",
            "lines": [],
            "social_engineering_cues": [],
            "cue_details": {},
            "warning": (
                "OCR processing could not be completed. "
                f"Error type: {type(exc).__name__}"
            ),
            "disclaimer": (
                "OCR phrase matches are contextual warning "
                "indicators only. They do not prove that a "
                "QR code, URL, or website is malicious."
            )
        }


# --------------------------------------------------
# EXPLAINABLE MULTI-SIGNAL RISK ASSESSMENT
# --------------------------------------------------

def create_risk_assessment(url_analysis, ocr_context, qr_input=True,
                           brand=None):
    """Combine URL-model, OCR and brand evidence."""

    ocr_context = ocr_context or {}

    cue_families = tuple(
        cue for cue in ocr_context.get("social_engineering_cues", [])
        if cue not in NON_ESCALATING_OCR_CUES
    )

    evidence = Evidence(
        qr_input=qr_input,
        qr_decode=True if qr_input else None,
        url_valid=True,
        phishing_probability=float(url_analysis["phishing_probability"]),
        ocr_completed=bool(ocr_context.get("ocr_completed", False)),
        social_engineering_cues=cue_families,
        brand_claim_present=bool(brand and brand.brand_claim_present),
        brand_domain_checked=(
            brand.brand_domain_checked
            if brand and brand.brand_claim_present else None
        ),
        brand_domain_mismatch=(
            brand.brand_domain_mismatch
            if brand and brand.brand_claim_present else None
        ),
        brand_name=(
            brand.brand
            if brand and brand.brand_claim_present else None
        )
    )

    return assess(evidence).to_dict()


def build_checks(url_analysis, qr_input, ocr_context=None, brand=None):
    p = round(float(url_analysis["phishing_probability"]) * 100)

    checks = [{
        "id": "url_model",
        "name": "URL machine-learning model",
        "status": "completed",
        "detail": (
            f"{p}% estimated phishing probability "
            f"(flag threshold {round(PHISHING_THRESHOLD * 100)}%)."
        ),
    }]

    ocr_context = ocr_context or {}

    if qr_input:
        checks.append({
            "id": "qr_decode",
            "name": "QR decoding",
            "status": "completed",
            "detail": "A web address was decoded from the image.",
        })

        if ocr_context.get("ocr_completed"):
            cues = ocr_context.get("social_engineering_cues", [])
            warning_cues = [
                cue for cue in cues
                if cue not in NON_ESCALATING_OCR_CUES
            ]
            contextual_cues = [
                cue for cue in cues
                if cue in NON_ESCALATING_OCR_CUES
            ]

            if not ocr_context.get("text_found"):
                detail = "No readable text was found."
            elif warning_cues:
                detail = (
                    f"{len(warning_cues)} social-engineering "
                    "warning cue families found."
                )
            elif contextual_cues:
                detail = (
                    "Account-verification wording was detected. "
                    "This wording alone does not increase the risk category."
                )
            else:
                detail = (
                    "Readable text found; no listed "
                    "social-engineering cues detected."
                )

            checks.append({
                "id": "ocr",
                "name": "Visible-text analysis (OCR)",
                "status": "completed",
                "detail": detail,
            })
        else:
            checks.append({
                "id": "ocr",
                "name": "Visible-text analysis (OCR)",
                "status": "unavailable" if not OCR_AVAILABLE else "failed",
                "detail": (
                    "OCR did not complete. Text cues were not evaluated; "
                    "missing evidence is not a clean result."
                ),
            })

        if not ocr_context.get("ocr_completed"):
            checks.append({
                "id": "brand",
                "name": "Brand / domain consistency",
                "status": "unavailable",
                "detail": "Needs OCR text, which was not available.",
            })
        elif brand and brand.brand_claim_present:
            checks.append({
                "id": "brand",
                "name": "Brand / domain consistency",
                "status": (
                    "completed" if brand.brand_domain_checked
                    else "unavailable"
                ),
                "detail": brand.detail,
            })
        else:
            checks.append({
                "id": "brand",
                "name": "Brand / domain consistency",
                "status": "completed",
                "detail": (
                    brand.detail if brand
                    else "No brand claim requiring a consistency check was found."
                ),
            })
    else:
        checks.extend([
            {
                "id": "ocr",
                "name": "Visible-text analysis (OCR)",
                "status": "not_applicable",
                "detail": "Only applies to uploaded QR images.",
            },
            {
                "id": "brand",
                "name": "Brand / domain consistency",
                "status": "not_applicable",
                "detail": "Only applies to visible brand claims in QR images.",
            },
        ])

    return checks


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/api/health")
def health():

    return jsonify({
        "status": "ok",
        "model_loaded": True,
        "model_type": "HistGradientBoosting",
        "phishing_threshold": PHISHING_THRESHOLD,
        "feature_count": len(feature_names),

        # True only if EasyOCR is installed; model weights load lazily
        # on the first image scan.
        "ocr_available": OCR_AVAILABLE,
        "ocr_module_loaded": OCR_AVAILABLE,
        "risk_engine_loaded": True,
        "supported_image_formats": ["png", "jpeg", "webp"],
    })


# --------------------------------------------------
# MANUAL URL ANALYSIS
# --------------------------------------------------

@app.post("/api/analyze")
def analyze():
    body = request.get_json(silent=True)

    if not isinstance(body, dict):
        return jsonify({
            "error": "Request body must be a JSON object containing a URL.",
            "status": "invalid_input",
        }), 400

    url, error = validate_url(body.get("url"))

    if error:
        return jsonify({
            "error": error,
            "status": "invalid_input",
        }), 400

    try:
        result = analyze_url_with_model(url)
        risk_assessment = create_risk_assessment(
            result, None, qr_input=False
        )

        return jsonify({
            "url": url,
            **result,
            "risk_assessment": risk_assessment,
            "checks": build_checks(result, False),
            "disclaimer": (
                "This is an automated local assessment based on URL "
                "features. It cannot guarantee that a website is safe."
            ),
        })

    except Exception:
        app.logger.exception("URL analysis failed")
        return jsonify({
            "error": "Unable to analyse this URL.",
        }), 500


# --------------------------------------------------
# QR CODE IMAGE DECODING HELPER
# --------------------------------------------------

def detect_image_format(image_bytes):
    """Identify PNG/JPEG/WebP from magic bytes (the filename is not trusted)."""

    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"

    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "jpeg"

    if image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        return "webp"

    return None


def declared_image_dimensions(image_bytes, fmt):
    """Read (width, height) from the file header WITHOUT decoding pixels.

    Highly compressed images (e.g. a blank 100-megapixel PNG of ~100 KB)
    can force very large allocations during decoding, so the pixel limit
    must be checked from the header first. Returns None if the header
    cannot be parsed.
    """

    try:
        if fmt == "png":
            if len(image_bytes) < 24 or image_bytes[12:16] != b"IHDR":
                return None
            return (
                int.from_bytes(image_bytes[16:20], "big"),
                int.from_bytes(image_bytes[20:24], "big"),
            )

        if fmt == "jpeg":
            i = 2
            n = len(image_bytes)
            while i + 4 <= n:
                if image_bytes[i] != 0xFF:
                    i += 1
                    continue
                marker = image_bytes[i + 1]
                if marker == 0xFF:
                    i += 1
                    continue
                if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                    i += 2
                    continue
                length = int.from_bytes(image_bytes[i + 2:i + 4], "big")
                # SOF0-SOF15 except DHT (C4), JPG (C8) and DAC (CC)
                if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                    return (
                        int.from_bytes(image_bytes[i + 7:i + 9], "big"),
                        int.from_bytes(image_bytes[i + 5:i + 7], "big"),
                    )
                if length < 2:
                    return None
                i += 2 + length
            return None

        if fmt == "webp":
            if len(image_bytes) < 30:
                return None
            chunk = image_bytes[12:16]
            if chunk == b"VP8X":
                return (
                    int.from_bytes(image_bytes[24:27], "little") + 1,
                    int.from_bytes(image_bytes[27:30], "little") + 1,
                )
            if chunk == b"VP8 ":
                if image_bytes[23:26] != b"\x9d\x01\x2a":
                    return None
                return (
                    int.from_bytes(image_bytes[26:28], "little") & 0x3FFF,
                    int.from_bytes(image_bytes[28:30], "little") & 0x3FFF,
                )
            if chunk == b"VP8L":
                if image_bytes[20:21] != b"\x2f":
                    return None
                bits = int.from_bytes(image_bytes[21:25], "little")
                return ((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1)
    except (IndexError, ValueError):
        return None

    return None


def decode_image(image_bytes):
    """Return (image, error). Enforces format and pixel limits."""

    fmt = detect_image_format(image_bytes)

    if fmt is None:
        return None, (
            "Unsupported file format. Please upload a PNG, JPEG or WebP image."
        )

    # Check declared size BEFORE decoding (decompression-bomb guard).
    dimensions = declared_image_dimensions(image_bytes, fmt)

    if dimensions is None or min(dimensions) < 1:
        return None, "The image is corrupted or could not be read."

    if dimensions[0] * dimensions[1] > MAX_IMAGE_PIXELS:
        return None, "The image dimensions are too large to process."

    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        return None, "The image is corrupted or could not be read."

    height, width = image.shape[:2]

    if height * width > MAX_IMAGE_PIXELS:
        return None, "The image dimensions are too large to process."

    return image, None


def _try_decode_qr(image):
    detector = cv2.QRCodeDetector()
    decoded_text, _points, _ = detector.detectAndDecode(image)

    return decoded_text or ""


def decode_qr_image(image_bytes):

    image, error = decode_image(image_bytes)

    if error:
        return None, error

    # First attempt on the original image, then fall back to simple
    # pre-processing variants for low-contrast or small QR codes.
    decoded_text = ""

    try:
        decoded_text = _try_decode_qr(image)

        if not decoded_text:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            variants = [
                gray,
                cv2.resize(
                    gray,
                    None,
                    fx=2,
                    fy=2,
                    interpolation=cv2.INTER_CUBIC
                ),
                cv2.copyMakeBorder(
                    gray,
                    40,
                    40,
                    40,
                    40,
                    cv2.BORDER_CONSTANT,
                    value=255
                ),
            ]

            for variant in variants:
                decoded_text = _try_decode_qr(variant)

                if decoded_text:
                    break

    except cv2.error:
        decoded_text = ""

    if not decoded_text:
        return None, (
            "No readable QR code was found. "
            "Try a clearer image."
        )

    url, error = validate_url(decoded_text)

    if error:
        return None, (
            "The QR code does not contain a valid website URL. "
            "Only HTTP and HTTPS website links can be analyzed."
        )

    return url, None


def read_uploaded_image():
    """Validate the multipart upload. Returns (bytes, error_response)."""

    if "image" not in request.files:
        return None, (jsonify({
            "error": "Please upload a QR code image."
        }), 400)

    image_file = request.files["image"]

    if not image_file.filename:
        return None, (jsonify({
            "error": "No image file was selected."
        }), 400)

    # Read at most one byte past the limit.
    image_bytes = image_file.read(MAX_IMAGE_SIZE + 1)

    if not image_bytes:
        return None, (jsonify({
            "error": "The uploaded image is empty."
        }), 400)

    if len(image_bytes) > MAX_IMAGE_SIZE:
        return None, (jsonify({
            "error": "Image must be smaller than 5 MB."
        }), 413)

    return image_bytes, None


# --------------------------------------------------
# QR CODE SCANNING
# --------------------------------------------------

@app.post("/api/scan/qr")
def scan_qr():

    image_bytes, upload_error = read_uploaded_image()

    if upload_error:
        return upload_error

    try:
        url, error = decode_qr_image(image_bytes)

    except Exception:
        app.logger.exception("QR decoding failed")

        return jsonify({
            "error": "Unable to decode the uploaded image."
        }), 500

    if error:
        return jsonify({
            "error": error
        }), 400

    return jsonify({
        "url": url,
        "message": "QR code decoded successfully."
    })


# --------------------------------------------------
# COMBINED QR + URL ML + OCR + RISK ANALYSIS
# --------------------------------------------------

@app.post("/api/scan/qr/analyze")
def scan_qr_and_analyze():

    image_bytes, upload_error = read_uploaded_image()

    if upload_error:
        return upload_error

    try:

        # Step 1: Decode the QR code using the existing
        # OpenCV QR decoder.
        url, error = decode_qr_image(image_bytes)

        if error:
            return jsonify({
                "error": error,
                "qr_decoding": "Failed"
            }), 400

        # Step 2: Analyze the decoded URL using the
        # existing production ML model.
        analysis = analyze_url_with_model(url)

        # Step 3: Extract visible text from the original
        # uploaded poster or QR image.
        ocr_context = analyze_image_with_ocr(image_bytes)

        # Step 3b: Brand claim (from confident OCR text only) vs domain.
        brand = check_brand_consistency(
            ocr_context.get("confident_text", ""),
            url
        ) if ocr_context.get("ocr_completed") else None

        # Step 4: Combine all evidence in the explainable risk engine.
        risk_assessment = create_risk_assessment(
            analysis,
            ocr_context,
            qr_input=True,
            brand=brand
        )

        # Step 5: Return the combined response.
        return jsonify({
            "message": (
                "QR code decoded and analyzed successfully."
            ),

            "qr_decoding": "Success",

            "url": url,

            # Original production URL-model output.
            "analysis": {
                **analysis,
                "disclaimer": (
                    "This is an automated URL-only assessment. "
                    "It cannot guarantee that a website is safe."
                )
            },

            # Original OCR output is preserved, including
            # account_verification_language.
            "ocr_context": ocr_context,

            # Explainable multi-signal assessment.
            "risk_assessment": risk_assessment,
            "brand_context": brand.to_dict() if brand else None,

            "checks": build_checks(
                analysis,
                True,
                ocr_context,
                brand
            ),

            "disclaimer": (
                "QuishShield combines URL-model and visible-text "
                "evidence to produce a prototype risk assessment. "
                "OCR phrase matches and model predictions are "
                "indicators, not proof. The website is never opened. "
                "No external reputation service is used."
            )

        }), 200

    except Exception:

        app.logger.exception(
            "Combined QR, URL, OCR and risk analysis failed"
        )

        return jsonify({
            "error": "Unable to analyze the uploaded QR code."
        }), 500


# --------------------------------------------------
# JSON ERROR HANDLERS (never expose stack traces)
# --------------------------------------------------

@app.errorhandler(RequestEntityTooLarge)
def handle_too_large(_exc):

    return jsonify({
        "error": "Image must be smaller than 5 MB."
    }), 413


@app.errorhandler(HTTPException)
def handle_http_exception(exc):

    return jsonify({
        "error": exc.description or exc.name
    }), exc.code


@app.errorhandler(Exception)
def handle_unexpected_exception(_exc):

    app.logger.exception("Unhandled server error")

    return jsonify({
        "error": "An unexpected server error occurred."
    }), 500


# --------------------------------------------------
# RUN FLASK SERVER
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
