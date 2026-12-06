
"""v2 backend tests: reputation provider, brand context, five categories, WebP, OCR text.

TEST TYPES (see docs/TESTING_REPORT.md):
  * Unit tests ............ reputation / brand / OCR-normalisation / engine
  * Mocked integration .... Flask test client with the model score, OCR and the
                            Google Web Risk transport replaced by deterministic stubs
  * Live provider tests ... NONE here (needs a real API key; see test_live_reputation.py)

IMPORTANT: every URL, probability and provider answer below is a SYNTHETIC FIXTURE
used to exercise decision logic. None of them is an assessment of a real website.
"""
import io
import json
import os
import socket
import sys
import types
import unittest
import urllib.error
import urllib.parse
from unittest import mock

import cv2
import numpy as np

try:
    import flask_cors  # noqa: F401
except ImportError:  # pragma: no cover
    shim = types.ModuleType("flask_cors")
    shim.CORS = lambda app, *a, **k: app
    sys.modules["flask_cors"] = shim

import app as qs  # noqa: E402
import reputation as rep  # noqa: E402
from brand_context import check_brand_consistency, BRANDS  # noqa: E402
from research.risk_engine.quishshield_ocr_context import (  # noqa: E402
    OCRContextResult, detect_social_engineering_cues, normalize_ocr_text)
from research.risk_engine.quishshield_risk_engine_prototype import (  # noqa: E402
    Evidence, Reputation, Category, assess)
from test_api import qr_png, blank_png  # noqa: E402

KEY_ENV = {rep.ENV_KEY: "TEST-KEY-NOT-REAL"}


def ok(body):
    return lambda url, data, timeout: (200, json.dumps(body).encode())


def raising(exc):
    def f(url, data, timeout):
        raise exc
    return f


def status(code):
    return lambda url, data, timeout: (code, b"{}")


# ----------------------------------------------------------------- provider
class TestReputationProvider(unittest.TestCase):
    URL = "https://example.com/synthetic"

    def test_no_consent_never_calls_transport(self):
        t = mock.Mock()
        r = rep.check_url_reputation(self.URL, False, env=KEY_ENV, transport=t)
        t.assert_not_called()
        self.assertEqual((r.status, r.state, r.verified), ("unknown", "not_requested", False))

    def test_consent_must_be_literal_true(self):
        t = mock.Mock()
        for v in ("true", 1, "yes", None):
            rep.check_url_reputation(self.URL, v, env=KEY_ENV, transport=t)
        t.assert_not_called()

    def test_no_key_never_calls_transport(self):
        t = mock.Mock()
        r = rep.check_url_reputation(self.URL, True, env={}, transport=t)
        t.assert_not_called()
        self.assertEqual((r.status, r.state), ("unknown", "not_configured"))

    def test_clean(self):
        r = rep.check_url_reputation(self.URL, True, env=KEY_ENV, transport=ok({}))
        self.assertEqual((r.status, r.state, r.verified), ("clean", "ok", True))
        self.assertIn("not a guarantee", r.detail)

    def test_malicious(self):
        body = {
            "threat": {
                "threatTypes": ["SOCIAL_ENGINEERING", "MALWARE"],
                "expireTime": "2027-01-01T00:00:00Z",
            }
        }
        r = rep.check_url_reputation(self.URL, True, env=KEY_ENV, transport=ok(body))
        self.assertEqual((r.status, r.verified), ("malicious", True))
        self.assertEqual(r.threat_types, ("MALWARE", "SOCIAL_ENGINEERING"))

    def test_request_contains_url_and_key_only_from_env(self):
        seen = {}

        def t(url, data, timeout):
            seen.update(url=url, body=data, timeout=timeout)
            return 200, b"{}"

        rep.check_url_reputation(self.URL, True, env=KEY_ENV, transport=t, timeout=3)

        parsed = urllib.parse.urlparse(seen["url"])
        params = urllib.parse.parse_qs(parsed.query)

        self.assertEqual(parsed.scheme, "https")
        self.assertEqual(parsed.netloc, "webrisk.googleapis.com")
        self.assertEqual(parsed.path, "/v1/uris:search")
        self.assertEqual(params["uri"], [self.URL])
        self.assertEqual(params["key"], ["TEST-KEY-NOT-REAL"])
        self.assertEqual(
            params["threatTypes"],
            ["MALWARE", "SOCIAL_ENGINEERING", "UNWANTED_SOFTWARE"],
        )
        self.assertIsNone(seen["body"])
        self.assertEqual(seen["timeout"], 3)

    def test_failures_are_unknown_never_clean(self):
        cases = {
            "timeout": (raising(socket.timeout()), "timeout"),
            "urlerror-timeout": (raising(urllib.error.URLError(socket.timeout())), "timeout"),
            "unreachable": (raising(urllib.error.URLError("dns")), "error"),
            "429-http-error": (raising(urllib.error.HTTPError("u", 429, "x", {}, None)), "rate_limited"),
            "429-status": (status(429), "rate_limited"),
            "403": (status(403), "error"),
            "500": (status(500), "error"),
            "bad-json": (lambda u, d, t: (200, b"<html>"), "error"),
            "json-list": (ok([]), "error"),
            "unexpected-object": (ok({"foo": 1}), "error"),
            "malformed-threat": (ok({"threat": {}}), "error"),
            "empty-threat-types": (ok({"threat": {"threatTypes": []}}), "error"),
            "crash": (raising(RuntimeError("boom")), "error"),
        }

        for name, (t, state) in cases.items():
            r = rep.check_url_reputation(self.URL, True, env=KEY_ENV, transport=t)
            self.assertEqual(r.status, "unknown", name)
            self.assertEqual(r.state, state, name)
            self.assertFalse(r.verified, name)
            self.assertNotIn("TEST-KEY", r.detail, name)

    def test_no_hardcoded_credentials_in_source(self):
        with open(rep.__file__, encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotRegex(src, r"AIza[0-9A-Za-z_\-]{20,}")


# -------------------------------------------------------------------- brand
class TestBrandContext(unittest.TestCase):
    def test_mismatch_positive(self):
        r = check_brand_consistency("log in to paypal to verify", "https://paypal-secure.example.xyz/login")
        self.assertEqual((r.status, r.brand, r.brand_domain_mismatch), ("mismatch", "PayPal", True))
        self.assertTrue(r.brand_claim_present and r.brand_domain_checked)
        self.assertIn("not proof", r.detail)

    def test_consistent_including_subdomain(self):
        for u in ("https://www.paypal.com/signin", "https://paypal.com", "paypal.com/x"):
            r = check_brand_consistency("PayPal login", u)
            self.assertEqual(r.status, "consistent", u)
            self.assertFalse(r.brand_domain_mismatch)

    def test_lookalike_suffix_is_not_official(self):
        r = check_brand_consistency("paypal", "https://notpaypal.com")
        self.assertEqual(r.status, "mismatch")
        r = check_brand_consistency("paypal", "https://paypal.com.evil.example")
        self.assertEqual(r.status, "mismatch")

    def test_url_keyword_alone_never_claims_brand(self):
        r = check_brand_consistency("Scan to view our menu", "https://paypal-login.example.com")
        self.assertEqual((r.status, r.brand_claim_present, r.brand_domain_mismatch), ("unknown", False, None))

    def test_empty_text_is_unknown(self):
        for t in ("", "   ", None):
            r = check_brand_consistency(t, "https://example.com")
            self.assertEqual((r.status, r.brand_domain_mismatch), ("unknown", None))

    def test_ambiguous_common_words_not_a_claim(self):
        for t in ("fresh apple pie recipe", "the amazon river", "chase the dream", "ups and downs"):
            self.assertEqual(check_brand_consistency(t, "https://example.com").status, "unknown", t)

    def test_multiple_brands_unknown(self):
        r = check_brand_consistency("paypal or netflix", "https://example.com")
        self.assertEqual((r.status, r.brand_claim_present, r.brand_domain_mismatch), ("unknown", False, None))

    def test_phrase_alias_and_word_boundaries(self):
        self.assertEqual(check_brand_consistency("your apple id is locked", "https://example.com").brand, "Apple")
        self.assertEqual(check_brand_consistency("paypalish", "https://example.com").status, "unknown")

    def test_table_is_well_formed(self):
        for b, spec in BRANDS.items():
            self.assertTrue(spec["aliases"] and spec["domains"], b)
            for d in spec["domains"]:
                self.assertEqual(d, d.lower())
                self.assertNotIn("/", d)


# --------------------------------------------------------------- OCR text
class TestOcrText(unittest.TestCase):
    def test_normalisation(self):
        self.assertEqual(normalize_ocr_text("Log\u200b  IN\u2019s\n now"), "log in's now")
        self.assertEqual(normalize_ocr_text(""), "")
        self.assertEqual(normalize_ocr_text(None), "")
        self.assertEqual(normalize_ocr_text("\uff35\uff32\uff27\uff25\uff2e\uff34"), "urgent")  # full-width

    def test_cue_families(self):
        cases = {
            "urgency_or_pressure": "Final notice: act now",
            "account_verification_language": "Please sign-in to verify your account",
            "credential_request": "Enter your password",
            "sensitive_code_request": "Enter your one-time password",
            "threat_or_account_consequence": "Unusual activity detected on your account",
            "payment_or_financial_request": "Payment failed. Update your billing information",
            "prize_or_reward_lure": "Congratulations! You have won a free gift",
            "delivery_or_parcel_lure": "Your parcel could not be delivered. Reschedule delivery",
        }
        for fam, text in cases.items():
            with self.subTest(family=fam):
                self.assertIn(fam, detect_social_engineering_cues(text), text)

    def test_account_verification_is_not_credential_request(self):
        for text in (
            "Verify your account now",
            "Please sign-in to verify your account",
            "Confirm your email",
        ):
            with self.subTest(text=text):
                found = detect_social_engineering_cues(text)
                self.assertIn("account_verification_language", found)
                self.assertNotIn("credential_request", found)

    def test_explicit_credential_requests_are_detected(self):
        for text in (
            "Enter your password",
            "Provide your login credentials",
            "Re-enter your password",
        ):
            with self.subTest(text=text):
                self.assertIn(
                    "credential_request",
                    detect_social_engineering_cues(text),
                )

    def test_benign_text_has_no_cues(self):
        for t in ("Scan to see today's lunch menu", "Welcome to the library. Opening hours 9-5",
                  "Free parking for customers", "Join our newsletter"):
            self.assertEqual(detect_social_engineering_cues(t), {}, t)

    def test_noisy_whitespace_and_case(self):
        self.assertIn("urgency_or_pressure", detect_social_engineering_cues("  URGENT \n\n  "))

    def test_no_multilingual_claim(self):
        # Patterns are English-only; this documents (not endorses) that behaviour.
        self.assertEqual(detect_social_engineering_cues("Verifique su cuenta inmediatamente"), {})


# ----------------------------------------------------------------- formats
def webp_bytes(text="https://example.com/w"):
    img = cv2.imdecode(np.frombuffer(qr_png(text), np.uint8), cv2.IMREAD_COLOR)
    ok_, buf = cv2.imencode(".webp", img)
    assert ok_
    return buf.tobytes()


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        qs.app.testing = False
        cls.c = qs.app.test_client()

    def upload(self, data, fields=None, name="q.png"):
        d = {"image": (io.BytesIO(data), name)}
        d.update(fields or {})
        return self.c.post("/api/scan/qr/analyze", data=d, content_type="multipart/form-data")


class TestWebp(Base):
    def test_webp_detected_and_decoded(self):
        data = webp_bytes()
        self.assertEqual(qs.detect_image_format(data), "webp")
        r = self.c.post("/api/scan/qr", data={"image": (io.BytesIO(data), "q.webp")},
                        content_type="multipart/form-data")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["url"], "https://example.com/w")

    def test_fake_riff_rejected(self):
        for data in (b"RIFF\x00\x00\x00\x00WAVEfmt " + b"\0" * 40, b"RIFF" + b"\0" * 30):
            r = self.upload(data)
            self.assertEqual(r.status_code, 400)
        r = self.upload(b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\0" * 20)  # truncated WebP
        self.assertEqual(r.status_code, 400)

    def test_other_formats_still_rejected(self):
        for data in (b"GIF89a" + b"\0" * 30, b"BM" + b"\0" * 60, b"%PDF-1.7", b"<svg></svg>"):
            self.assertEqual(self.upload(data).status_code, 400)


# ------------------------------------------------- five categories (mocked)
def model_stub(p):
    return mock.patch.object(qs, "analyze_url_with_model", return_value={
        "phishing_probability": p, "threshold": 0.45, "prediction": 0 if p >= 0.45 else 1,
        "verdict": "synthetic", "risk_level": "High Risk" if p >= 0.45 else "Lower Risk",
        "model_type": "HistGradientBoosting", "features_analyzed": 23})


def ocr_stub(cues=(), text="scan for the cafe menu", completed=True):
    class S:
        def analyze_image_bytes(self, _b):
            return OCRContextResult(
                ocr_completed=completed, text_found=completed and bool(text),
                extracted_text=text if completed else "", lines=[],
                social_engineering_cues=list(cues), cue_details={c: [] for c in cues},
                warning=None if completed else "stub failure",
                confident_text=text.lower() if completed else "")
    return mock.patch.object(qs, "ocr_analyzer", S())


def provider(transport):
    """Patch the network transport and give the server a (fake) key."""
    return mock.patch.multiple(rep, _default_transport=transport), mock.patch.dict(os.environ, KEY_ENV)


class TestFiveCategoriesDirectUrl(Base):
    """SYNTHETIC fixtures: probabilities and provider answers are injected."""

    def scan(self, p, consent, transport=None):
        with model_stub(p):
            if transport is None:
                return self.c.post("/api/analyze", json={"url": "https://example.com", "check_reputation": consent}).get_json()
            a, b = provider(transport)
            with a, b:
                return self.c.post("/api/analyze", json={"url": "https://example.com", "check_reputation": consent}).get_json()

    def test_safe(self):
        j = self.scan(0.02, True, ok({}))
        self.assertEqual(j["risk_assessment"]["category"], "Safe")
        self.assertTrue(j["reputation"]["verified"])
        self.assertIn("not a guarantee", " ".join(j["risk_assessment"]["reasons"]))

    def test_suspicious(self):
        self.assertEqual(self.scan(0.90, False)["risk_assessment"]["category"], "Suspicious")

    def test_high_risk_verified_listing_uncorroborated(self):
        j = self.scan(0.02, True, ok({"threat": {"threatTypes": ["MALWARE"]}}))
        self.assertEqual(j["risk_assessment"]["category"], "High Risk")

    def test_critical(self):
        j = self.scan(0.90, True, ok({"threat": {"threatTypes": ["SOCIAL_ENGINEERING"]}}))
        self.assertEqual(j["risk_assessment"]["category"], "Critical")

    def test_inconclusive(self):
        j = self.scan(0.02, False)
        self.assertEqual(j["risk_assessment"]["category"], "Inconclusive")
        self.assertFalse(j["risk_assessment"]["evidence_summary"]["reputation_verified"])

    def test_clean_reputation_does_not_override_model_warning(self):
        j = self.scan(0.90, True, ok({}))
        self.assertEqual(j["risk_assessment"]["category"], "Suspicious")
        self.assertTrue(any("does not override" in w for w in j["risk_assessment"]["warnings"]))

    def test_provider_failures_never_yield_safe(self):
        for name, t in {"timeout": raising(socket.timeout()), "429": status(429),
                        "500": status(500), "garbage": lambda u, d, tt: (200, b"?")}.items():
            j = self.scan(0.02, True, t)
            self.assertEqual(j["risk_assessment"]["category"], "Inconclusive", name)
            rc = [c for c in j["checks"] if c["id"] == "reputation"][0]
            self.assertEqual(rc["status"], "failed", name)
            self.assertFalse(j["reputation"]["verified"], name)

    def test_unconfigured_is_unavailable_not_clean(self):
        with model_stub(0.02), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(rep.ENV_KEY, None)
            j = self.c.post("/api/analyze", json={"url": "https://example.com", "check_reputation": True}).get_json()
        self.assertEqual(j["risk_assessment"]["category"], "Inconclusive")
        self.assertEqual([c for c in j["checks"] if c["id"] == "reputation"][0]["status"], "unavailable")

    def test_no_consent_means_no_outbound_call(self):
        t = mock.Mock()
        a, b = provider(t)
        with model_stub(0.02), a, b:
            for body in ({"url": "https://example.com"},
                         {"url": "https://example.com", "check_reputation": False},
                         {"url": "https://example.com", "check_reputation": "true"},
                         {"url": "https://example.com", "check_reputation": 1}):
                self.c.post("/api/analyze", json=body)
        t.assert_not_called()


class TestFiveCategoriesQr(Base):
    """SYNTHETIC fixtures for the QR path (stub OCR + stub model + stub provider)."""

    def scan(self, p, ocr, consent=False, transport=None, payload="https://example.com/x"):
        fields = {"check_reputation": "true"} if consent else {}
        with model_stub(p), ocr:
            if transport is None:
                return self.upload(qr_png(payload), fields).get_json()
            a, b = provider(transport)
            with a, b:
                return self.upload(qr_png(payload), fields).get_json()

    def cat(self, j):
        return j["risk_assessment"]["category"]

    def test_safe_requires_ocr_completed_and_clean_reputation(self):
        self.assertEqual(self.cat(self.scan(0.02, ocr_stub(), True, ok({}))), "Safe")

    def test_ocr_failure_blocks_safe(self):
        j = self.scan(0.02, ocr_stub(completed=False), True, ok({}))
        self.assertEqual(self.cat(j), "Inconclusive")
        self.assertIn(self.cat(j), {"Inconclusive"})

    def test_suspicious_single_ocr_family(self):
        self.assertEqual(self.cat(self.scan(0.02, ocr_stub(("urgency_or_pressure",), "act now"))), "Suspicious")

    def test_high_risk_model_plus_cue(self):
        j = self.scan(0.90, ocr_stub(("credential_request",), "verify your account"))
        self.assertEqual(self.cat(j), "High Risk")

    def test_high_risk_brand_mismatch_plus_cue(self):
        j = self.scan(0.02, ocr_stub(("credential_request",), "log in to paypal verify your account"))
        self.assertEqual(self.cat(j), "High Risk")
        self.assertEqual(j["brand_context"]["status"], "mismatch")

    def test_critical_listing_plus_warning(self):
        j = self.scan(0.90, ocr_stub(), True, ok({"threat": {"threatTypes": ["MALWARE"]}}))
        self.assertEqual(self.cat(j), "Critical")

    def test_inconclusive_no_verification(self):
        self.assertEqual(self.cat(self.scan(0.02, ocr_stub())), "Inconclusive")

    def test_brand_consistent_allows_safe(self):
        j = self.scan(0.02, ocr_stub(text="sign in to paypal"), True, ok({}), "https://www.paypal.com/signin")
        self.assertEqual(j["brand_context"]["status"], "consistent")
        self.assertEqual(self.cat(j), "Safe")

    def test_brand_unknown_is_not_a_mismatch(self):
        j = self.scan(0.02, ocr_stub(text="lunch menu"))
        self.assertEqual(j["brand_context"]["status"], "unknown")
        self.assertIsNone(j["brand_context"]["brand_domain_mismatch"])
        self.assertFalse(j["risk_assessment"]["evidence_summary"]["brand_claim_present"])

    def test_checks_report_status_of_each_step(self):
        j = self.scan(0.02, ocr_stub(completed=False))
        by = {c["id"]: c["status"] for c in j["checks"]}
        self.assertEqual(by["url_model"], "completed")
        self.assertEqual(by["qr_decode"], "completed")
        self.assertIn(by["ocr"], {"failed", "unavailable"})
        self.assertEqual(by["brand"], "unavailable")
        self.assertEqual(by["reputation"], "not_requested")

    def test_qr_payload_is_never_fetched(self):
        with mock.patch("urllib.request.urlopen") as uo, model_stub(0.5), ocr_stub():
            self.upload(qr_png("https://example.com/x"))
        uo.assert_not_called()

    def test_account_verification_wording_alone_does_not_escalate(self):
        j = self.scan(
            0.02,
            ocr_stub(
                ("account_verification_language",),
                "Verify your account now",
            ),
        )

        # The OCR result must preserve the detected wording.
        self.assertIn(
            "account_verification_language",
            j["ocr_context"]["social_engineering_cues"],
        )

        # Informational verification wording alone must not
        # become an independent risk warning.
        self.assertEqual(self.cat(j), "Inconclusive")

        ocr_check = next(c for c in j["checks"] if c["id"] == "ocr")
        self.assertIn(
            "does not increase the risk category",
            ocr_check["detail"],
        )

    def test_account_verification_plus_model_warning_is_suspicious(self):
        j = self.scan(
            0.90,
            ocr_stub(
                ("account_verification_language",),
                "Verify your account now",
            ),
        )

        # Only the URL model contributes a risk-warning family here.
        self.assertEqual(self.cat(j), "Suspicious")

        # The original OCR evidence remains available.
        self.assertIn(
            "account_verification_language",
            j["ocr_context"]["social_engineering_cues"],
        )


class TestEngineSyntheticFixtures(unittest.TestCase):
    """Pure engine fixtures (no app). SYNTHETIC evidence, not real websites."""

    def test_all_five_categories_deterministic(self):
        base = dict(url_valid=True, phishing_probability=0.1)
        fx = {
            Category.SAFE: dict(reputation=Reputation.CLEAN, reputation_source="SYNTHETIC", reputation_verified=True),
            Category.SUSPICIOUS: dict(phishing_probability=0.9),
            Category.HIGH_RISK: dict(phishing_probability=0.9, qr_input=True, qr_decode=True, ocr_completed=True,
                                     social_engineering_cues=("urgency_or_pressure",)),
            Category.CRITICAL: dict(phishing_probability=0.9, reputation=Reputation.MALICIOUS,
                                    reputation_source="SYNTHETIC", reputation_verified=True),
            Category.INCONCLUSIVE: dict(),
        }
        for cat, extra in fx.items():
            for _ in range(3):  # determinism
                self.assertEqual(assess(Evidence(**{**base, **extra})).category, cat)

    def test_unverified_or_unsourced_reputation_never_upgrades(self):
        for rep_, src, ver in [(Reputation.CLEAN, None, True), (Reputation.CLEAN, "S", False),
                               (Reputation.MALICIOUS, "S", False)]:
            r = assess(Evidence(url_valid=True, phishing_probability=0.1, reputation=rep_,
                                reputation_source=src, reputation_verified=ver))
            self.assertEqual(r.category, Category.INCONCLUSIVE)
            self.assertNotIn(r.category, (Category.SAFE, Category.CRITICAL))

    def test_brand_incomplete_is_inconclusive(self):
        r = assess(Evidence(url_valid=True, phishing_probability=0.9, brand_claim_present=True,
                            brand_domain_checked=False))
        self.assertEqual(r.category, Category.INCONCLUSIVE)


class TestHealth(Base):
    def test_health_reports_reputation_config_honestly(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(rep.ENV_KEY, None)
            j = self.c.get("/api/health").get_json()
        self.assertFalse(j["reputation_configured"])
        self.assertIn("webp", j["supported_image_formats"])
        with mock.patch.dict(os.environ, KEY_ENV):
            self.assertTrue(self.c.get("/api/health").get_json()["reputation_configured"])
        self.assertNotIn("TEST-KEY", json.dumps(j))


if __name__ == "__main__":
    unittest.main()
