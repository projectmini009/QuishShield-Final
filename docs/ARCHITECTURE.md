# QuishShield Architecture

## Request flows

### Direct URL
`POST /api/analyze`

1. The API validates the submitted URL. Only supported HTTP/HTTPS URLs are accepted.
2. The frozen 23-feature HistGradientBoosting model analyses URL characteristics.
3. The phishing probability is compared with the configured threshold of 0.45.
4. The risk engine evaluates the available URL-model evidence.
5. The API returns the URL analysis, risk category, score, reasons, and check results.

A direct URL scan does not provide QR-image OCR or brand-claim evidence.

### QR image
`POST /api/scan/qr/analyze`

1. The API validates the uploaded image, including file type, size, and image dimensions.
2. OpenCV attempts to decode the QR code.
3. The decoded payload is validated as an HTTP/HTTPS URL. The destination URL is not opened or fetched.
4. The URL model analyses the decoded URL using 23 features.
5. EasyOCR extracts readable text from the QR image.
6. The context analysis checks OCR text for social-engineering cue families.
7. Brand-context analysis checks a confidently recognised brand claim against the destination domain.
8. The risk engine combines the available independent warning families and produces an explainable assessment.

## Risk engine

The active risk engine is located at:

`ml-backend/research/risk_engine/quishshield_risk_engine_prototype.py`

It evaluates three independent warning families:

- `url_model`: the URL model flags the URL at or above the configured phishing threshold.
- `ocr_context`: OCR text contains one or more recognised social-engineering cue families. Multiple OCR cue families count as one independent warning family.
- `brand_domain`: a recognised brand claim does not match the destination domain according to the configured official-domain information.

The number of independent warning families determines the risk category:

| Independent warning families | Risk category |
|---:|---|
| 0, with applicable checks complete | Safe |
| 1 | Suspicious |
| 2 | High Risk |
| 3 | Critical |

If required evidence is unavailable or incomplete, the engine does not treat missing evidence as proof of safety. The result is handled cautiously according to the available evidence.

Direct URL scans normally use only the URL-model warning family because OCR and brand evidence are unavailable.

## Reputation module status

`ml-backend/reputation.py` contains an optional Google Web Risk lookup implementation with separate tests. It is retained as research/optional code, but the active Flask application does not currently invoke it. The active scanning workflow does not depend on a Google Web Risk API key or a VirusTotal lookup.

## Trust boundaries and limitations

- The application analyses submitted URLs and QR-image content; it does not open or browse the destination website.
- A Safe result is not a guarantee that a URL or destination is harmless.
- OCR may fail to read text accurately. Missing OCR evidence must not be interpreted as proof that no social-engineering cues exist.
- Brand recognition depends on the available OCR text and configured official-domain information.
- The application is an academic research prototype and its results should be interpreted with these limitations in mind.
