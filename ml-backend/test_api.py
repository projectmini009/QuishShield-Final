
"""Backend API tests for QuishShield (unittest; run from ml-backend).

    python -m unittest test_api test_risk_engine -v

The production model is loaded read-only. EasyOCR is NOT required: the OCR
failure path is exercised for real when EasyOCR is absent, and the OCR success
path uses a stub analyzer so no model weights are downloaded.
"""

import hashlib
import io
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

# flask-cors is listed in requirements.txt. Only if it is not installed in the
# current environment, use a no-op stand-in so the API logic can be tested.
try:
    import flask_cors  # noqa: F401
except ImportError:  # pragma: no cover
    shim = types.ModuleType("flask_cors")
    shim.CORS = lambda app, *a, **k: app
    sys.modules["flask_cors"] = shim

import app as qs  # noqa: E402

from research.risk_engine.quishshield_ocr_context import (  # noqa: E402
    OCRContextResult,
    detect_social_engineering_cues,
)

MODEL = Path(qs.MODEL_PATH)

MODEL_SHA256 = (
    "3b98305696b912268f33372fa4c24789cc900be6c9d7146acfb562b7c08f7c5a"
)

CATEGORIES = {
    "Safe",
    "Suspicious",
    "High Risk",
    "Critical",
    "Inconclusive",
}


# ---------------------------------------------------------------
# TEST HELPERS
# ---------------------------------------------------------------

def qr_png(text, scale=10, border=4):
    enc = cv2.QRCodeEncoder.create()
    code = enc.encode(text)

    code = cv2.resize(
        code,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_NEAREST
    )

    code = cv2.copyMakeBorder(
        code,
        border * scale,
        border * scale,
        border * scale,
        border * scale,
        cv2.BORDER_CONSTANT,
        value=255
    )

    ok, buf = cv2.imencode(".png", code)
    assert ok

    return buf.tobytes()


def blank_png():
    ok, buf = cv2.imencode(
        ".png",
        np.full((200, 200, 3), 255, np.uint8)
    )

    return buf.tobytes()


def fake_ocr(completed=True, cues=()):
    class Stub:

        def analyze_image_bytes(self, _b):
            return OCRContextResult(
                ocr_completed=completed,
                text_found=completed,
                extracted_text="stub" if completed else "",
                lines=[],
                social_engineering_cues=list(cues),
                cue_details={c: [] for c in cues},
                warning=None if completed else "stub failure"
            )

    return Stub()


class ApiBase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        qs.app.testing = False
        cls.c = qs.app.test_client()

    def upload(
        self,
        data,
        name="q.png",
        path="/api/scan/qr/analyze",
        field="image"
    ):
        return self.c.post(
            path,
            data={field: (io.BytesIO(data), name)},
            content_type="multipart/form-data"
        )


# ---------------------------------------------------------------
# MODEL AND HEALTH TESTS
# ---------------------------------------------------------------

class TestModelAndHealth(ApiBase):

    def test_protected_model_unchanged(self):
        self.assertEqual(
            hashlib.sha256(MODEL.read_bytes()).hexdigest(),
            MODEL_SHA256
        )

    def test_model_configuration_frozen(self):
        final = (
            qs.model.steps[-1][1]
            if hasattr(qs.model, "steps")
            else qs.model
        )

        self.assertEqual(
            type(final).__name__,
            "HistGradientBoostingClassifier"
        )

        self.assertEqual(len(qs.feature_names), 23)
        self.assertEqual(qs.PHISHING_THRESHOLD, 0.45)

    def test_digit_ratio_truncation(self):
        self.assertEqual(
            qs.normalize_digit_ratio(1 / 3),
            0.3333333333333333
        )

        self.assertEqual(
            qs.normalize_digit_ratio(0.123456789012345678),
            0.1234567890123456
        )

        self.assertTrue(
            np.isnan(qs.normalize_digit_ratio(np.nan))
        )

    def test_health(self):
        r = self.c.get("/api/health")
        j = r.get_json()

        self.assertEqual(r.status_code, 200)
        self.assertEqual(j["status"], "ok")
        self.assertEqual(j["feature_count"], 23)
        self.assertEqual(j["phishing_threshold"], 0.45)
        self.assertIsInstance(j["ocr_available"], bool)


# ---------------------------------------------------------------
# URL VALIDATION TESTS
# ---------------------------------------------------------------

class TestUrlValidation(unittest.TestCase):

    def test_valid(self):
        valid_urls = [
            "example.com",
            "https://example.com/a?b=1",
            "http://sub.example.co.uk:8080/x",
            "example.com:8080/path",
            "  https://example.com  ",
        ]

        for value in valid_urls:
            self.assertIsNone(
                qs.validate_url(value)[1],
                value
            )

    def test_invalid(self):
        bad_urls = [
            "",
            "   ",
            None,
            5,
            [],
            {},
            "localhost",
            "javascript:alert(1)",
            "mailto:a@b.com",
            "ftp://example.com",
            "file:///etc/passwd",
            "data:text/html,x",
            "//example.com",
            "https://",
            "http://exa mple.com",
            "https://example.com:99999",
            "https://example.com:abc",
            "tel:+123456789",
            "https://example.",
            "a" * 2049,
            "https://exa\x00mple.com",
        ]

        for value in bad_urls:
            self.assertIsNotNone(
                qs.validate_url(value)[1],
                repr(value)[:40]
            )

    def test_max_length_boundary(self):
        ok = (
            "https://example.com/"
            + "a" * (2048 - len("https://example.com/"))
        )

        self.assertIsNone(qs.validate_url(ok)[1])
        self.assertIsNotNone(qs.validate_url(ok + "a")[1])


# ---------------------------------------------------------------
# DIRECT URL API TESTS
# ---------------------------------------------------------------

class TestDirectUrlApi(ApiBase):

    def post(self, **kw):
        return self.c.post("/api/analyze", **kw)

    def test_valid_url(self):
        r = self.post(
            json={"url": "https://example.com/login"}
        )

        j = r.get_json()

        self.assertEqual(r.status_code, 200)
        self.assertTrue(
            0 <= j["phishing_probability"] <= 1
        )
        self.assertEqual(j["threshold"], 0.45)
        self.assertEqual(j["features_analyzed"], 23)

        self.assertIn(
            j["risk_assessment"]["category"],
            CATEGORIES
        )

    def test_direct_url_uses_only_safe_or_suspicious(self):
        urls = [
            "https://www.google.com",
            "http://paypa1-secure-login.verify-account.xyz/signin?id=1",
        ]

        for url in urls:
            j = self.post(json={"url": url}).get_json()
            flagged = j["phishing_probability"] >= 0.45
            self.assertEqual(
                j["risk_assessment"]["category"],
                "Suspicious" if flagged else "Safe",
                url,
            )
            self.assertNotIn(
                "reputation",
                j["risk_assessment"]["evidence_summary"],
            )
    def test_category_consistent_with_threshold(self):
        urls = [
            "https://www.google.com",
            "http://paypa1-secure-login.verify-account.xyz/signin?id=1",
            "https://example.com",
        ]

        for url in urls:
            j = self.post(json={"url": url}).get_json()
            flagged = j["phishing_probability"] >= 0.45
            self.assertEqual(
                j["risk_assessment"]["category"],
                "Suspicious" if flagged else "Safe",
                url,
            )
    def test_invalid_bodies(self):
        cases = [
            dict(data="{bad json", content_type="application/json"),
            dict(data="[]", content_type="application/json"),
            dict(data='["https://example.com"]', content_type="application/json"),
            dict(data='"https://example.com"', content_type="application/json"),
            dict(data="null", content_type="application/json"),
            dict(data="123", content_type="application/json"),
            dict(data="", content_type="application/json"),
            dict(data="url=https://example.com", content_type="text/plain"),
            dict(json={}),
            dict(json={"url": None}),
            dict(json={"url": 123}),
            dict(json={"url": ["https://example.com"]}),
            dict(json={"url": ""}),
            dict(json={"url": "javascript:alert(1)"}),
            dict(json={"url": "ftp://example.com"}),
            dict(json={"url": "x" * 5000}),
        ]

        for kw in cases:
            r = self.post(**kw)

            self.assertEqual(r.status_code, 400, kw)

            body = r.get_json()

            self.assertIn("error", body)

            self.assertNotIn(
                "Traceback",
                r.get_data(as_text=True)
            )

    def test_unexpected_exception_hides_internals(self):
        with mock.patch.object(
            qs,
            "analyze_url_with_model",
            side_effect=RuntimeError("secret/path")
        ):
            r = self.post(
                json={"url": "https://example.com"}
            )

        self.assertEqual(r.status_code, 500)

        self.assertNotIn(
            "secret",
            r.get_data(as_text=True)
        )

    def test_unknown_route_and_method_return_json(self):
        r = self.c.get("/nope")

        self.assertEqual(r.status_code, 404)
        self.assertIn("error", r.get_json())

        r = self.c.get("/api/analyze")

        self.assertEqual(r.status_code, 405)
        self.assertIn("error", r.get_json())


# ---------------------------------------------------------------
# QR DECODING TESTS
# ---------------------------------------------------------------

class TestQrDecode(ApiBase):

    def test_decode_endpoint(self):
        r = self.upload(
            qr_png("https://example.com/path?q=1"),
            path="/api/scan/qr"
        )

        self.assertEqual(r.status_code, 200)

        self.assertEqual(
            r.get_json()["url"],
            "https://example.com/path?q=1"
        )

    def test_repo_sample_images(self):
        base = (
            Path(__file__).parent
            / "research"
            / "risk_engine"
        )

        expected = {
            "test_valid_qr.png": "https://example.com/",
            "test_youtube_qr.png": (
                "https://www.youtube.com/shorts/78FQt1Lk-eA"
            ),
        }

        for name, url in expected.items():
            r = self.upload(
                (base / name).read_bytes(),
                name,
                "/api/scan/qr"
            )

            self.assertEqual(
                r.get_json().get("url"),
                url,
                name
            )

    def test_missing_field(self):
        r = self.c.post(
            "/api/scan/qr/analyze",
            data={},
            content_type="multipart/form-data"
        )

        self.assertEqual(r.status_code, 400)

        r = self.upload(
            qr_png("https://example.com"),
            field="file"
        )

        self.assertEqual(r.status_code, 400)

    def test_empty_file(self):
        self.assertEqual(
            self.upload(b"").status_code,
            400
        )

    def test_no_filename(self):
        r = self.c.post(
            "/api/scan/qr/analyze",
            data={"image": (io.BytesIO(b"x"), "")},
            content_type="multipart/form-data"
        )

        self.assertEqual(r.status_code, 400)

    def test_unsupported_formats(self):
        files = [
            ("a.txt", b"hello world"),
            ("a.gif", b"GIF89a" + b"\0" * 50),
            ("a.pdf", b"%PDF-1.4 ..."),
            ("a.png", b"not really a png"),
        ]

        for name, data in files:
            r = self.upload(data, name)

            self.assertEqual(r.status_code, 400, name)

            self.assertIn(
                "format",
                r.get_json()["error"].lower()
            )

    def test_corrupted_image(self):
        r = self.upload(
            qr_png("https://example.com")[:60]
        )

        self.assertEqual(r.status_code, 400)

        r = self.upload(
            b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
        )

        self.assertEqual(r.status_code, 400)

    def test_no_qr_in_image(self):
        r = self.upload(blank_png())

        self.assertEqual(r.status_code, 400)

        self.assertIn(
            "No readable QR",
            r.get_json()["error"]
        )

    def test_qr_with_non_url_payloads(self):
        payloads = [
            "hello world",
            "mailto:a@b.com",
            "WIFI:S:x;T:WPA;P:y;;",
            "ftp://example.com/x",
            "javascript:alert(1)",
        ]

        for payload in payloads:
            r = self.upload(qr_png(payload))

            self.assertEqual(
                r.status_code,
                400,
                payload
            )

            self.assertIn(
                "valid website URL",
                r.get_json()["error"]
            )

    def test_oversized_upload_rejected(self):
        big = (
            qr_png("https://example.com")
            + b"\0" * (5 * 1024 * 1024 + 10)
        )

        r = self.upload(big)

        self.assertEqual(r.status_code, 413)

        self.assertIn(
            "5 MB",
            r.get_json()["error"]
        )

    def test_far_oversized_body_rejected_before_buffering(self):
        r = self.upload(
            b"\0" * (6 * 1024 * 1024)
        )

        self.assertEqual(r.status_code, 413)

    def test_pixel_limit(self):
        with mock.patch.object(
            qs,
            "MAX_IMAGE_PIXELS",
            100
        ):
            r = self.upload(
                qr_png("https://example.com")
            )

        self.assertEqual(r.status_code, 400)

        self.assertIn(
            "too large",
            r.get_json()["error"]
        )


# ---------------------------------------------------------------
# COMBINED QR + URL + OCR + RISK TESTS
# ---------------------------------------------------------------

class TestCombinedAnalysis(ApiBase):

    def run_with(
        self,
        ocr,
        payload="https://example.com/login"
    ):
        with mock.patch.object(
            qs,
            "ocr_analyzer",
            ocr
        ):
            return self.upload(qr_png(payload))

    def test_success_no_cues(self):
        r = self.run_with(fake_ocr(True))

        j = r.get_json()

        self.assertEqual(r.status_code, 200)
        self.assertEqual(j["qr_decoding"], "Success")
        self.assertEqual(j["url"], "https://example.com/login")

        self.assertIn(
            j["risk_assessment"]["category"],
            {"Suspicious"}
        )

        self.assertNotEqual(
            j["risk_assessment"]["category"],
            "Safe"
        )

    def test_cues_plus_model_flag_is_high_risk(self):
        with mock.patch.object(
            qs,
            "analyze_url_with_model",
            return_value={
                "phishing_probability": 0.9,
                "threshold": 0.45,
                "prediction": 0,
                "verdict": "Potential phishing",
                "risk_level": "High Risk",
                "model_type": "HistGradientBoosting",
                "features_analyzed": 23,
            }
        ):
            j = self.run_with(
                fake_ocr(
                    True,
                    ("urgency_or_pressure",)
                )
            ).get_json()

        self.assertEqual(
            j["risk_assessment"]["category"],
            "High Risk"
        )

    def test_ocr_cue_alone_is_suspicious_not_safe(self):
        with mock.patch.object(
            qs,
            "analyze_url_with_model",
            return_value={
                "phishing_probability": 0.05,
                "threshold": 0.45,
                "prediction": 1,
                "verdict": "x",
                "risk_level": "Lower Risk",
                "model_type": "HistGradientBoosting",
                "features_analyzed": 23,
            }
        ):
            j = self.run_with(
                fake_ocr(
                    True,
                    ("credential_request",)
                )
            ).get_json()

        self.assertEqual(
            j["risk_assessment"]["category"],
            "Suspicious"
        )

    def test_account_verification_alone_does_not_escalate_risk(self):
        """
        Account-verification wording is retained in OCR output,
        but does not count as an independent risk warning family.
        """

        with mock.patch.object(
            qs,
            "analyze_url_with_model",
            return_value={
                "phishing_probability": 0.9,
                "threshold": 0.45,
                "prediction": 0,
                "verdict": "Potential phishing",
                "risk_level": "High Risk",
                "model_type": "HistGradientBoosting",
                "features_analyzed": 23,
            }
        ):
            j = self.run_with(
                fake_ocr(
                    True,
                    ("account_verification_language",)
                )
            ).get_json()

        self.assertEqual(
            j["risk_assessment"]["category"],
            "Suspicious"
        )

        self.assertIn(
            "account_verification_language",
            j["ocr_context"]["social_engineering_cues"]
        )

        ocr_check = next(
            check
            for check in j["checks"]
            if check["id"] == "ocr"
        )

        self.assertIn(
            "does not increase the risk category",
            ocr_check["detail"]
        )

    def test_ocr_failure_is_not_treated_as_no_cues(self):
        with mock.patch.object(
            qs,
            "analyze_url_with_model",
            return_value={
                "phishing_probability": 0.05,
                "threshold": 0.45,
                "prediction": 1,
                "verdict": "x",
                "risk_level": "Lower Risk",
                "model_type": "HistGradientBoosting",
                "features_analyzed": 23,
            }
        ):
            j = self.run_with(
                fake_ocr(False)
            ).get_json()

        self.assertEqual(
            j["risk_assessment"]["category"],
            "Suspicious"
        )

        self.assertFalse(
            j["ocr_context"]["ocr_completed"]
        )

    def test_ocr_failure_still_reports_url_model_flag(self):
        with mock.patch.object(
            qs,
            "analyze_url_with_model",
            return_value={
                "phishing_probability": 0.9,
                "threshold": 0.45,
                "prediction": 0,
                "verdict": "x",
                "risk_level": "High Risk",
                "model_type": "HistGradientBoosting",
                "features_analyzed": 23,
            }
        ):
            j = self.run_with(
                fake_ocr(False)
            ).get_json()

        ra = j["risk_assessment"]

        self.assertEqual(
            ra["category"],
            "Suspicious"
        )

        self.assertTrue(
            any(
                "incomplete" in message.lower()
                for message in ra["warnings"] + ra["reasons"]
            )
        )

    def test_ocr_exception_is_incomplete_evidence(self):

        class Boom:

            def analyze_image_bytes(self, _b):
                raise RuntimeError(
                    "weights missing at /secret/path"
                )

        j = self.run_with(Boom()).get_json()

        self.assertFalse(
            j["ocr_context"]["ocr_completed"]
        )

        self.assertEqual(
            j["ocr_context"]["social_engineering_cues"],
            []
        )

        self.assertNotIn(
            "/secret/path",
            str(j)
        )

        self.assertNotEqual(
            j["risk_assessment"]["category"],
            "Safe"
        )

    def test_real_ocr_unavailable_is_handled(self):
        if qs.OCR_AVAILABLE:
            self.skipTest(
                "EasyOCR installed; real-OCR path covered manually"
            )

        r = self.upload(
            qr_png("https://example.com")
        )

        j = r.get_json()

        self.assertEqual(r.status_code, 200)

        self.assertFalse(
            j["ocr_context"]["ocr_completed"]
        )

        ra = j["risk_assessment"]

        self.assertIn(
            ra["category"],
            {"Suspicious", "Inconclusive"}
        )

        self.assertTrue(
            any(
                "incomplete" in w or "NOT evaluated" in w
                for w in ra["warnings"] + ra["reasons"]
            )
        )

    def test_response_does_not_claim_brand_verification(self):
        j = self.run_with(fake_ocr(True)).get_json()
        es = j["risk_assessment"]["evidence_summary"]
        self.assertFalse(es["brand_claim_present"])
        self.assertNotIn("reputation", es)
    def test_decode_failure_returns_400(self):
        r = self.upload(blank_png())

        self.assertEqual(r.status_code, 400)

        self.assertEqual(
            r.get_json().get("qr_decoding"),
            "Failed"
        )

    def test_unexpected_exception(self):
        with mock.patch.object(
            qs,
            "analyze_url_with_model",
            side_effect=RuntimeError("boom-internal")
        ):
            r = self.upload(
                qr_png("https://example.com")
            )

        self.assertEqual(r.status_code, 500)

        self.assertNotIn(
            "boom-internal",
            r.get_data(as_text=True)
        )


# ---------------------------------------------------------------
# OCR CUE PHRASE TESTS
# ---------------------------------------------------------------

class TestOcrCuePhrases(unittest.TestCase):

    def test_cues(self):
        found = detect_social_engineering_cues(
            "URGENT: verify your account immediately. "
            "Your account will be suspended."
        )

        self.assertIn(
            "urgency_or_pressure",
            found
        )

        self.assertIn(
            "account_verification_language",
            found
        )

        self.assertNotIn(
            "credential_request",
            found
        )

        self.assertIn(
            "threat_or_account_consequence",
            found
        )

    def test_explicit_credential_request(self):
        found = detect_social_engineering_cues(
            "Please enter your password."
        )

        self.assertIn(
            "credential_request",
            found
        )

        self.assertNotIn(
            "account_verification_language",
            found
        )

    def test_no_cues_in_benign_text(self):
        self.assertEqual(
            detect_social_engineering_cues(
                "Scan to view our lunch menu"
            ),
            {}
        )

    def test_empty_text(self):
        self.assertEqual(
            detect_social_engineering_cues(""),
            {}
        )


if __name__ == "__main__":
    unittest.main()
