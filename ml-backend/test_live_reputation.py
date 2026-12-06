
"""
LIVE Google Web Risk provider tests.

These tests are skipped unless GOOGLE_WEB_RISK_API_KEY is configured.

PowerShell:
    $env:GOOGLE_WEB_RISK_API_KEY = "YOUR_API_KEY"

Run:
    .\.venv314\Scripts\python.exe -m unittest test_live_reputation -v

Uses Google's public Safe Browsing test URL, not a real malicious website.
"""

import unittest

import reputation as rep


# Google's public test URL for malware detection.
TEST_MALWARE_URL = "http://testsafebrowsing.appspot.com/s/malware.html"


@unittest.skipUnless(
    rep.is_configured(),
    "LIVE CHECK SKIPPED: no GOOGLE_WEB_RISK_API_KEY configured",
)
class TestLiveWebRisk(unittest.TestCase):

    def test_google_test_url_is_listed(self):
        result = rep.check_url_reputation(TEST_MALWARE_URL, True)

        self.assertEqual(
            (result.state, result.status, result.verified),
            ("ok", "malicious", True),
            result.detail,
        )

    def test_example_com_is_not_listed(self):
        result = rep.check_url_reputation(
            "https://example.com/",
            True,
        )

        self.assertEqual(
            (result.state, result.status, result.verified),
            ("ok", "clean", True),
            result.detail,
        )


if __name__ == "__main__":
    unittest.main()
