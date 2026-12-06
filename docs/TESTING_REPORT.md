# QuishShield — Testing Report (final audit)

Independent verification of the supplied `QuishShield_v2.1` archive. Only executed results are listed as passed.
Environment: Linux sandbox, Python 3.12.3, Node 22, Flask 3.1.3, numpy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1,
joblib 1.6.0, OpenCV 5.0.0 (pinned in requirements: 5.1.0.95). **Not installed:** EasyOCR, PyTorch, flask-cors, pytest.

## Commands and results
| Test type | Command | Result |
|---|---|---|
| Backend, supplied ZIP (documented suite) | `python -m unittest test_api test_risk_engine test_v2 test_live_reputation` | **116 run, 114 passed, 0 failed, 2 skipped** |
| Backend, after audit fix (documented + new) | `python -m unittest test_api test_risk_engine test_v2 test_audit_fixes test_live_reputation` | **124 run, 122 passed, 0 failed, 2 skipped** |
| Frontend, supplied ZIP | `vitest run` | **52/52 passed** (4 files) |
| Frontend, after audit fix | `vitest run` | **56/56 passed** (5 files) |
| TypeScript | `tsc --noEmit` | passed (both) |
| Live HTTP run of the supplied server | `curl` against a real Flask process | health, URL scan, consent-without-key, QR decode, 400/413 cases behaved as designed; no tracebacks |

**Skips:** both are `test_live_reputation.py` (no `GOOGLE_WEB_RISK_API_KEY`). Your recorded baseline had 3 skips; the third is
`test_api.py:793`, which skips itself when EasyOCR is installed. It did **not** skip here only because EasyOCR is absent, so it ran
and exercised the OCR-unavailable path. Counts are therefore consistent with your baseline.

**Warnings:** 2 `ResourceWarning: unclosed file` raised inside `unittest.mock` during tests; test-only, no effect on the application.
`npm run lint`: 48 Prettier formatting errors + 7 `react-refresh` warnings (stock UI components); no functional errors.

**Test-discovery caveat:** `python -m unittest discover` additionally collects `test_v2_before_ocr_refinement.py` (an archived
copy of older tests; 5 failures + 1 error against current behaviour) and `test_ocr_image.py` (a manual script that exits at import).
Use the documented module list above.

## NOT executed (and why)
| Item | Reason |
|---|---|
| Real EasyOCR on an image | not installed; no network for weights. OCR success/failure paths were tested with stubs. Your manual real-OCR test is **not independently verified** here. |
| Live Google Web Risk lookup | no API key. Provider logic is verified against mocked responses only. |
| `npm run build` | sandbox `node_modules` holds Windows-only native binaries (`lightningcss`); build fails with a missing `lightningcss.linux-x64-gnu.node`. Unverified. |
| Real browser / responsive layout | no browser binary available. |
| Real `flask-cors` | not installed; a no-op stand-in was used, so the CORS origin restriction is untested. |

## Protected configuration (verified by execution)
* Model SHA-256 `3b98305696b912268f33372fa4c24789cc900be6c9d7146acfb562b7c08f7c5a` — **matches**.
* Final estimator `HistGradientBoostingClassifier` inside a `Pipeline(imputer, classifier)`; class 0 = phishing.
* 23 features; order = extractor output order; threshold `0.45`; `digit_ratio` uses `Decimal.quantize(1e-16, ROUND_DOWN)`.
* Independent re-measurement on the frozen `test` split (59,859 URLs, stored features, threshold 0.45):
  TP 32,502 · FN 298 · FP 74 · TN 26,985 → accuracy 0.9938, phishing precision 0.9977, recall 0.9909, F1 0.9943.
  **Identical to the recorded `final_test_threshold_045.json`.** Train∩test hostname overlap: 0.
* Live extractor + truncation vs stored features on 4,000 random test rows: 0 mismatches.
* `training models/`, `baseline_backup/`, `backup_before_model_integration/`, `research/`, all three CSV datasets, `train_model.py`,
  `reputation.py`, `brand_context.py`, the risk engine and OCR module: **byte-identical** to the supplied ZIP.

## Behavioural checks of the cue policy (API path, OCR stubbed)
| Scenario | Category | Scored cues / raw OCR cues |
|---|---|---|
| "verify your account" only, p=0.02 | Inconclusive | 0 / 1 |
| same, p=0.90 | Suspicious (URL model only) | 0 / 1 |
| explicit credential request, p=0.02 | Suspicious | 1 / 1 |
| verification + credential request, p=0.90 | High Risk | 1 / 2 |

## Defect found and reproduced
Decompression-bomb: a 114 KB PNG declaring 100 megapixels raised process memory 184 MB → 758 MB before being rejected (the pixel limit was checked
after decoding). After the fix the header is checked first: 184 MB → 182 MB. New tests: `test_audit_fixes.py` (8).
