# QuishShield v2 — Final Audit Report

## A. Executive summary
**Condition:** healthy and functionally complete. The supplied archive matches the protected production configuration exactly, all documented
tests pass, and the core workflows (URL scan, QR decode, ML scoring, risk assessment, consent-gated reputation, honest degraded OCR) work.

| Severity | Finding | Status |
|---|---|---|
| Critical | none | — |
| **Major** | Decompression-bomb: pixel limit checked *after* decoding; a 114 KB upload forced +574 MB RAM (a 5 MB file could exhaust a small host) | **Fixed** (`app.py`) |
| **Major (docs)** | README/ARCHITECTURE named Google *Safe Browsing* and `GOOGLE_SAFE_BROWSING_API_KEY`; code uses *Web Risk* and `GOOGLE_WEB_RISK_API_KEY` — following the docs would silently leave lookup "not configured" | **Fixed** |
| **Major (deployment)** | Frontend builds as a Cloudflare SSR bundle (`.output/server/wrangler.json`), not a static site → not GitHub-Pages-ready; backend CORS allows `localhost` only; full backend (PyTorch + EasyOCR) cannot run on a 512 MB free host | Reported, not changed |
| Minor | Frontend printed "Social-engineering cues detected: N" counting the informational account-verification family that the backend excludes from scoring | **Fixed** (`scanApi.ts`) |
| Minor | `test_v2_before_ocr_refinement.py` (archived old tests) fails under `unittest discover`; `test_ocr_image.py` errors on import under discovery | Not changed (recommend moving to an `archive/` folder) |
| Minor | ZIP hygiene: `.venv314` (1.1 GB, Windows), `node_modules` (387 MB), `__pycache__`, `.output`, `.wrangler`; 5 `app_before_*.py` copies; no root `.gitignore` | `.gitignore` added; corrected ZIP omits regenerable folders |
| Minor | 48 Prettier lint errors in source/tests | Not changed (cosmetic) |
| Info | Safe/Critical cannot occur without a Web Risk key + user consent (by design) | — |
| Info | Dataset: legitimate class is 99.7 % PhiUSIIL (134,850 / 135,295); phishing is mixed PhiUSIIL/LegitPhish → source-confounding risk | documented |
| Info | `https://example.com/` scores above 0.45 in the model (QR demo shows Suspicious) — a model sensitivity, not changed | documented |

**Corrections necessary?** Yes — one security fix, one UI wording fix, and documentation corrections. No protected component was touched.

### Change log (modified/added files)
| File | Change | Reason |
|---|---|---|
| `ml-backend/app.py` | added `declared_image_dimensions()`; `decode_image()` now checks header dimensions before any pixel decode (PNG/JPEG/WebP) and rejects unparseable headers | bomb fix; removed 1 line, added ~75 |
| `ml-backend/test_audit_fixes.py` (new) | 8 tests: header parsing vs real decodes, truncated headers, bomb never decoded, API 400 | cover the fix |
| `quishshield-…/src/lib/scanApi.ts` | `describeOcrCues()`; OCR line now separates "counted in the risk assessment" from "informational, not counted" | frontend/backend count consistency |
| `quishshield-…/src/test/audit-fixes.test.tsx` (new) | 4 tests | cover the fix |
| `README.md`, `docs/ARCHITECTURE.md` | Safe Browsing → Web Risk, env var name, test command | accuracy |
| `docs/TESTING_REPORT.md` (replaced), `docs/FINAL_AUDIT_REPORT.md`, `docs/FINAL_PROJECT_REPORT.md` (new) | documentation | deliverables |
| `.gitignore` (new, project root) | ignore venvs, node_modules, caches, env files | GitHub readiness |

## B. Technical audit
**Structure:** `ml-backend/` (Flask `app.py`, `train_model.py`, `reputation.py`, `brand_context.py`, `research/risk_engine/` OCR + risk engine, `training models/`, datasets,
backups, 5 test files) and `quishshield-security-dashboard-main/` (React/TanStack Start/Vite/Tailwind; routes `/`, `/about`, `/how-it-works`; `src/test/`).

**Flow (traced and executed):** validate → (QR: size cap 5 MB → format by magic bytes → *[fix: header size check]* → OpenCV decode + fallbacks → payload must be http(s)) →
23-feature extraction + `digit_ratio` truncation → HistGradientBoosting probability (≥0.45 flags) → (QR) OCR → cues + confident-text brand check →
optional consent-gated Web Risk lookup → risk engine → `risk_assessment` + `checks[]` → UI.

**Component findings:** ML ✔ (verified above). URL validation ✔. Upload handling ✔ after fix (413 for >5 MB, 400 for GIF/PDF/corrupt/no-QR/non-URL payload). Reputation ✔ (env-only key,
`consent is True` gate, every failure → `unknown`, `{}` → "no match at time of lookup", key never in responses; no key anywhere in source — a regex scan matched only domain names inside the dataset).
OCR/cues ✔ (`account_verification_language` informational; explicit credential requests distinct; OCR failure → missing evidence). Risk engine ✔ all five categories reachable and tested with synthetic fixtures.
Frontend ✔ (consent checkbox off by default and hidden without a configured key; checks panel; scanned URL never a link). Server binds `127.0.0.1`, `debug=False`.

**Security/deployment readiness:** no secrets found; `.env` absent; datasets (largest 54 MB) and models are below GitHub's 100 MB file limit but should only be published after checking each source dataset's licence;
Flask development server (use gunicorn/waitress in production); CORS regex allows only `http://localhost|127.0.0.1[:port]`.

## C. Verification results
See `docs/TESTING_REPORT.md` (commands, counts, hash, protected-configuration checks, items not run).

## F. Final verdict
* **Complete?** Yes — development-complete after the fixes above.
* **Matches protected configuration?** Yes: hash, 23 features/order, 0.45, `digit_ratio` truncation, split, research records all verified; independent re-measurement reproduced the recorded confusion matrix exactly.
* **Core workflows working?** Yes (executed). Not independently verified: real EasyOCR, live Web Risk, production build, real browser.
* **Must fix before submission?** Nothing blocking. Run `npm run build`, one real OCR scan, and (optionally) the live test locally, and note the results in your report.
* **Free deployment?** Frontend: only with the right target (see report §20). Full backend: no verified free host runs PyTorch+EasyOCR. Safest for assessment: live demo locally.
* **Next steps:** (1) run the three local checks; (2) replace the stale ZIP contents with the corrected one; (3) move archived `*_before_*` files and the stale test into `archive/`; (4) cite the datasets from their original pages; (5) decide the deployment route.
