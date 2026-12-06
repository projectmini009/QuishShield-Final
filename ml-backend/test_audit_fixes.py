"""Tests for the final-audit correction: decompression-bomb guard.

The declared image size must be read from the file header and checked BEFORE
any pixel decoding, so a tiny highly-compressed upload cannot force a huge
allocation.
"""
import io
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

try:
    import flask_cors  # noqa: F401
except ImportError:  # pragma: no cover
    sys.modules["flask_cors"] = types.SimpleNamespace(CORS=lambda app, *a, **k: app)

import app as qs  # noqa: E402

SAMPLES = Path(__file__).parent / "research" / "risk_engine"


def encode(ext, h, w, params=()):
    img = np.random.RandomState(0).randint(0, 255, (h, w, 3), np.uint8)
    ok, buf = cv2.imencode(ext, img, list(params))
    assert ok
    return buf.tobytes()


class TestHeaderDimensions(unittest.TestCase):
    def check(self, data, h, w):
        fmt = qs.detect_image_format(data)
        self.assertEqual(qs.declared_image_dimensions(data, fmt), (w, h))

    def test_png(self):
        for h, w in [(1, 1), (37, 211), (300, 300)]:
            self.check(encode(".png", h, w), h, w)

    def test_jpeg_baseline_and_progressive(self):
        for h, w in [(8, 8), (123, 457), (300, 300)]:
            self.check(encode(".jpg", h, w), h, w)
            self.check(encode(".jpg", h, w, [cv2.IMWRITE_JPEG_PROGRESSIVE, 1]), h, w)

    def test_webp_lossy_and_lossless(self):
        for h, w in [(16, 16), (123, 457), (300, 300)]:
            self.check(encode(".webp", h, w, [cv2.IMWRITE_WEBP_QUALITY, 80]), h, w)
            self.check(encode(".webp", h, w, [cv2.IMWRITE_WEBP_QUALITY, 101]), h, w)

    def test_headers_match_actual_decode_for_repo_samples(self):
        for p in SAMPLES.glob("test_*.png"):
            data = p.read_bytes()
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(qs.declared_image_dimensions(data, "png"), (img.shape[1], img.shape[0]))
            self.assertIsNotNone(qs.decode_image(data)[0], p.name)

    def test_unparseable_headers_are_rejected_not_decoded(self):
        bad = [
            b"\x89PNG\r\n\x1a\n" + b"\x00" * 8,                       # no IHDR
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00" * 8,    # 0x0
            b"\xff\xd8\xff\xe0\x00\x10JFIF",                          # JPEG without SOF
            b"RIFF\x04\x00\x00\x00WEBPVP8X",                          # truncated WebP
            b"\xff\xd8\xff",
        ]
        with mock.patch.object(qs.cv2, "imdecode") as dec:
            for data in bad:
                img, err = qs.decode_image(data)
                self.assertIsNone(img)
                self.assertIn("corrupted", err)
            dec.assert_not_called()


class TestDecompressionBombGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        qs.app.testing = False
        cls.c = qs.app.test_client()

    def test_blank_png_over_limit_rejected_without_decoding(self):
        # 6000x6000 = 36 MP > 25 MP limit; compresses to a few tens of KB.
        ok, buf = cv2.imencode(".png", np.zeros((6000, 6000), np.uint8))
        data = buf.tobytes()
        self.assertLess(len(data), qs.MAX_IMAGE_SIZE)
        with mock.patch.object(qs.cv2, "imdecode") as dec:
            img, err = qs.decode_image(data)
        self.assertIsNone(img)
        self.assertIn("too large", err)
        dec.assert_not_called()

    def test_api_returns_400_and_never_decodes(self):
        ok, buf = cv2.imencode(".png", np.zeros((6000, 6000), np.uint8))
        with mock.patch.object(qs.cv2, "imdecode") as dec:
            for path in ("/api/scan/qr", "/api/scan/qr/analyze"):
                r = self.c.post(path, data={"image": (io.BytesIO(buf.tobytes()), "x.png")},
                                content_type="multipart/form-data")
                self.assertEqual(r.status_code, 400, path)
                self.assertIn("too large", r.get_json()["error"])
            dec.assert_not_called()

    def test_image_at_limit_still_accepted(self):
        data = encode(".png", 200, 200)
        with mock.patch.object(qs, "MAX_IMAGE_PIXELS", 200 * 200):
            self.assertIsNotNone(qs.decode_image(data)[0])
        with mock.patch.object(qs, "MAX_IMAGE_PIXELS", 200 * 200 - 1):
            self.assertIn("too large", qs.decode_image(data)[1])


if __name__ == "__main__":
    unittest.main()
