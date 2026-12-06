# QuishShield: An Explainable Context-Aware Framework for QR Code Phishing Detection

*Final project report. Every figure below comes from the project's stored experiment records or from tests executed during the final audit; statements about what was not verified are explicit.*

## 1. Abstract
QR-code phishing ("quishing") hides a malicious web address inside an image, so users cannot inspect the link before scanning. QuishShield is a web
application that accepts either a typed URL or a QR-code image, decodes the QR payload with OpenCV, scores the destination URL with a machine-learning model
(HistGradientBoosting on 23 lexical features, decision threshold 0.45), reads visible text around the code with OCR to look for social-engineering language,
checks whether a named brand matches the destination domain, optionally consults Google Web Risk (with explicit user consent), and combines this evidence in a
rule-based, explainable risk engine that outputs one of five categories: Safe, Suspicious, High Risk, Critical or Inconclusive. On a hostname-grouped held-out
split of 59,859 URLs the URL model reaches accuracy 0.9938, phishing precision 0.9977 and recall 0.9909. These are offline dataset results and do not measure real-world QR-phishing detection.
The system never opens the scanned URL and never reports a site as safe without verified evidence.

## 2. Problem statement and motivation
Traditional URL filters assume the user sees the link. A QR code removes that visibility, and attackers add persuasive printed text (urgency, "verify your account")
around it. A useful defence must (a) analyse the hidden URL, (b) consider the surrounding context, and (c) explain its reasoning honestly, including what it could not check.

## 3. Objectives and scope
Objectives: URL and QR scanning; ML URL classification; OCR-based cue detection; brand/domain consistency; optional reputation lookup; five-category explainable output; a responsive web UI; automated tests.
Out of scope / not implemented: VirusTotal, redirect-chain analysis, page-content analysis, multilingual cue detection, multiple QR codes per image, mobile app, user accounts.

## 4. System architecture and workflow
React frontend ⇄ Flask API (`/api/health`, `/api/analyze`, `/api/scan/qr`, `/api/scan/qr/analyze`). Workflow for a QR image: size cap (5 MB) → file-type check by magic bytes (PNG/JPEG/WebP) →
declared-dimension check (≤ 25 megapixels, added in the final audit) → OpenCV decode with grayscale/upscale/padding retries → payload must be a valid HTTP(S) URL → 23-feature extraction →
model probability → OCR (EasyOCR) → cue families and brand check → optional consented reputation lookup → risk engine → response containing the category, reasons, warnings and a per-check status list. The URL is never fetched.

## 5. Technologies
Python 3.12, Flask 3.1.3, flask-cors, scikit-learn 1.9.1 (HistGradientBoostingClassifier in a Pipeline with an imputer), pandas, numpy, joblib, OpenCV (headless), EasyOCR with PyTorch; React, TanStack Start/Router, Vite, Tailwind CSS, Vitest, TypeScript.

## 6. Dataset and preprocessing (from `combined_group_split.csv`)
| Source (as labelled in the project files) | Phishing (label 0) | Legitimate (label 1) | Total |
|---|---|---|---|
| PhiUSIIL | 100,508 | 134,850 | 235,358 |
| LegitPhish | 63,492 | 445 | 63,937 |
| **Total** | **164,000** | **135,295** | **299,295** (246,068 unique hostnames) |

Each URL is converted to 23 lexical features (URL/hostname/path/query lengths, subdomain count, HTTPS flag, IP-address host, digit count and ratio, special-character, `@`, hyphen, dot, slash, `?`, `=`, `&` and percent-encoding counts, punycode, suspicious-term flag, double-dot and hyphen in hostname, "https" token in hostname).
The split is **grouped by hostname**, 60/20/20: train 179,577 · validation 59,859 · test 59,859 (test: 32,800 phishing / 27,059 legitimate). An audit check found **no hostname shared between train and test**.
`digit_ratio` is truncated (not rounded) to 16 decimals so inference matches the stored training representation; a 4,000-row audit sample showed zero feature mismatches between the live extractor and the stored features.
*Caveat:* 99.7 % of legitimate URLs come from one source while phishing URLs come from two, so a model can partly learn source style rather than maliciousness; the project's own bias/ablation experiments (`training models/bias_investigation`, `research/risk_engine`) examine related effects but were not re-evaluated in the audit.
Cite the datasets from their original publication pages in the submitted version; no citations are invented here.

## 7. Model selection methodology and recorded comparison
Seven classifiers were compared on the **validation** split (`validation_comparison.csv`):

| Model | Val. F1 | Val. precision | Val. recall |
|---|---|---|---|
| HistGradientBoosting | 0.99626 | 0.99777 | 0.99476 |
| Random Forest | 0.99625 | 0.99755 | 0.99494 |
| Extra Trees | 0.99621 | 0.99777 | 0.99466 |
| Gradient Boosting | 0.99600 | 0.99764 | 0.99436 |
| Decision Tree | 0.99483 | 0.99749 | 0.99220 |
| Linear SVM | 0.99366 | 0.99776 | 0.98960 |
| Logistic Regression | 0.99365 | 0.99748 | 0.98985 |

Selection rule (`selection_report.txt`): highest validation F1, PR-AUC as tie-breaker. The margin between the top models is in the fourth decimal and should not be over-interpreted.
Thresholds 0.10–0.60 were compared on validation; **0.45** gave the highest validation F1 (0.99628) of those listed and was frozen before test evaluation.

## 8. Production model and verified configuration
Artifact `training models/combined_group_experiment/selected_grouped_model.joblib`, SHA-256 `3b98305696b912268f33372fa4c24789cc900be6c9d7146acfb562b7c08f7c5a` (verified).
Pipeline(imputer → HistGradientBoostingClassifier), 23 features in extractor order, class 0 = phishing, threshold 0.45.
Test results at threshold 0.45 (recorded, and **independently reproduced** in the audit): TP 32,502 · FN 298 · FP 74 · TN 26,985; accuracy 0.9938, phishing precision 0.9977, recall 0.9909, F1 0.9943.

## 9. QR decoding, OCR, context and brand consistency
QR decoding uses OpenCV `QRCodeDetector` with fallbacks. OCR uses EasyOCR (English); lines below confidence 0.50 are ignored for cue detection; text is Unicode-normalised.
Eight English cue families: urgency, account-verification language, credential request, sensitive-code request, threat/account consequence, payment request, prize lure, delivery lure.
`account_verification_language` ("verify your account") is **informational**: it is displayed but does not raise the category; explicit credential requests are a separate, scored family.
Brand check: a brand is "claimed" only when exactly one of 20 mapped brands is named in confidently read OCR text; the destination host is compared with its official domains. URL keywords or page appearance never create a claim; unclear cases are "unknown", never "mismatch".
A failed or unavailable OCR is recorded as missing evidence, never as "no cues".

## 10. Explainable risk assessment (policy `prototype-1.0`)
| Category | Rule |
|---|---|
| Safe | no warning family, verified clean reputation from a named source, complete evidence |
| Suspicious | exactly one warning family (URL model ≥ 0.45, scored OCR cue, or brand mismatch) |
| High Risk | two or more independent families, or a verified malicious listing with no corroboration |
| Critical | verified malicious listing corroborated by another family |
| Inconclusive | insufficient, missing, failed or unavailable evidence (including "nothing flagged but nothing verified") |

A clean reputation never lowers a warning. All five categories are exercised by deterministic unit and mocked-integration tests using **synthetic** evidence; these are not assessments of real websites.

## 11. Backend API and frontend integration
Endpoints and JSON error contract as in §4; the frontend reads `risk_assessment` and a `checks[]` list (Completed / Failed / Unavailable / Not requested / Not applicable), shows loading and error states, validates input client-side, and uses `VITE_API_URL` (default `http://127.0.0.1:5000`).

## 12. Security, privacy and reputation lookup
Input validation (HTTP/HTTPS only, ≤ 2048 characters, control characters rejected, `javascript:`/`mailto:`/`ftp:`/`file:` rejected); 5 MB upload cap with 413; decompression-bomb guard; JSON-only error messages without stack traces; CORS limited to localhost; `debug=False`.
Reputation uses the Google Web Risk Lookup API with the key read only from `GOOGLE_WEB_RISK_API_KEY`. The URL is sent to Google **only** after the user ticks a checkbox (shown only when a key is configured); the image is never sent. No key, timeout (5 s), rate limit, HTTP error or malformed response → `unknown`.
An empty successful response means only "no match at the time of lookup". Google's pricing page lists the Lookup API as free up to 100,000 calls per month, then paid; the application works fully without a key.

## 13. Testing methodology and actual results
(Full detail: `docs/TESTING_REPORT.md`.) Unit tests, mocked integration tests (Flask test client; React components with mocked `fetch`), and a live HTTP run were executed; live provider tests, real OCR, the production build and browser tests were **not** run in the audit environment.
| Suite | Result |
|---|---|
| Backend (`test_api`, `test_risk_engine`, `test_v2`, `test_audit_fixes`, `test_live_reputation`) | 124 run, 122 passed, 0 failed, 2 skipped (live provider, no key) |
| Frontend (Vitest) | 56 passed, 0 failed |
| TypeScript `tsc --noEmit` | passed |
Offline ML evaluation (separate from software tests): see §8.

## 14. Demonstrated functionality (executed evidence)
Live server run: `/api/health` → 23 features, threshold 0.45, OCR unavailable in the audit sandbox, reputation not configured. `https://www.wikipedia.org` → probability 0.003, **Inconclusive** (no verification).
Consent without a key → reputation `not_configured`, unknown, not clean. QR image encoding `https://example.com/` → decoded correctly, model flagged it (≥ 0.45) → **Suspicious**, OCR shown as *unavailable*, brand *unavailable*.
GIF → 400, 6 MB file → 413, malformed JSON/array/`javascript:` URL → 400. No screenshots are included because none were captured in the audit.

## 15. Limitations and known error risks
* Offline accuracy ≠ real-world accuracy; the URL model sees only lexical features, not page content or age. Residual errors on the test split: 298 missed phishing URLs and 74 legitimate URLs flagged.
* Source confounding in the dataset (§6); some root-path URLs such as `https://example.com/` are flagged.
* Safe and Critical need a live reputation key and consent; without them the system returns at most Suspicious/High Risk, or Inconclusive.
* A new phishing site is often not yet on any blocklist: "no match" is weak evidence.
* OCR cues are English phrase patterns; no multilingual accuracy is claimed. OCR and brand/cue layers have no labelled benchmark, so no precision/recall is claimed for them. The brand table is small (20 brands).
* Stylised, rotated or low-contrast text can defeat OCR; damaged QR codes may not decode.

## 16. Ethical considerations and responsible use
QuishShield is an educational aid, not a security guarantee; users must not rely on it alone. It analyses submitted data only, does not store images or URLs, never visits links, and shares a URL with a third party only with explicit consent.
It must not be used to harass, profile or surveil. False positives can wrongly discredit legitimate sites and false negatives can create false confidence; the interface therefore states its uncertainty.

## 17. Future scope (not implemented)
VirusTotal integration; redirect-chain/destination analysis; multilingual cue detection with labelled data; quantitative evaluation of OCR, brand and engine layers on a labelled QR corpus; larger audited brand table; content-based features; batch/multi-QR scanning.

## 18. Conclusion
The project delivers a working, tested, explainable QR-phishing analysis pipeline built around a validated URL model and conservative, evidence-based risk logic. Its claims are limited to what was measured, and its limitations are stated rather than hidden.

## 19. Setup and execution
```bash
# Backend (Python 3.12)
cd ml-backend && python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt            # EasyOCR downloads its English model on the first image scan
python app.py                              # http://127.0.0.1:5000   (optional: QUISHSHIELD_PRELOAD_OCR=1)
# Optional reputation lookup (never commit the key):
export GOOGLE_WEB_RISK_API_KEY="your-key"  # PowerShell: $env:GOOGLE_WEB_RISK_API_KEY = "your-key"
# Frontend (Node 20+)
cd quishshield-security-dashboard-main && npm install && npm run dev
# Tests
cd ml-backend && python -m unittest test_api test_risk_engine test_v2 test_audit_fixes test_live_reputation -v
cd quishshield-security-dashboard-main && npm test && npx tsc --noEmit && npm run build
```

## 20. Free deployment readiness and recommendations
* **Frontend:** the project builds as a TanStack Start **server-side-rendered bundle targeting Cloudflare** (`.output/server/wrangler.json`). **GitHub Pages serves static files only**, so this build is not directly compatible; using it would need a static/SPA (or prerender) build configuration, `VITE_API_URL` pointing at the backend, and a correct base path — a change that was **not made or tested**. Deploying the existing build to Cloudflare's free tier is the closest fit (free-tier limits not re-verified).
* **Backend:** needs Python, a 12 MB model, and — for OCR — PyTorch + EasyOCR (hundreds of MB of dependencies plus a model download). Per Hugging Face's current documentation, Docker Spaces require a paid plan to create; third-party sources report Render's free web service as 512 MB RAM with sleep after about 15 minutes of inactivity, which cannot hold PyTorch/EasyOCR. **No free host was verified for the full OCR backend.** A reduced backend without OCR would run (the app reports OCR as unavailable) but would need production changes not made here: configurable CORS origins, a production WSGI server (gunicorn/waitress), a trimmed requirements file, and a `PORT` setting.
* **Recommendation for assessment:** run both parts locally for the live demonstration (no cost, full functionality, no data leaves the machine). Publish the *source* to GitHub using the supplied `.gitignore`; check the licence of each dataset before publishing it; never publish an API key.
