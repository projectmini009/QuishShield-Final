import unittest

from research.risk_engine.quishshield_risk_engine_prototype import (
    Evidence,
    Category,
    PHISHING_THRESHOLD,
    assess,
)


class TestQuishShieldRiskEngine(unittest.TestCase):

    def assess_case(self, **kwargs):
        defaults = {
            "url_valid": True,
            "phishing_probability": 0.10,
        }
        defaults.update(kwargs)
        return assess(Evidence(**defaults))

    def test_exactly_four_categories_exist(self):
        self.assertEqual(
            {category.value for category in Category},
            {"Safe", "Suspicious", "High Risk", "Critical"},
        )

    def test_safe_with_no_warnings_and_complete_checks(self):
        result = self.assess_case()
        self.assertEqual(result.category, Category.SAFE)

    def test_suspicious_with_one_url_warning(self):
        result = self.assess_case(phishing_probability=0.80)
        self.assertEqual(result.category, Category.SUSPICIOUS)

    def test_suspicious_when_qr_ocr_is_incomplete(self):
        result = self.assess_case(
            qr_input=True,
            qr_decode=True,
            ocr_completed=False,
        )
        self.assertEqual(result.category, Category.SUSPICIOUS)
        self.assertTrue(result.evidence_summary["incomplete_evidence"])

    def test_high_risk_with_two_warning_families(self):
        result = self.assess_case(
            qr_input=True,
            qr_decode=True,
            ocr_completed=True,
            phishing_probability=0.80,
            social_engineering_cues=("urgency_or_pressure",),
        )
        self.assertEqual(result.category, Category.HIGH_RISK)

    def test_critical_with_three_warning_families(self):
        result = self.assess_case(
            qr_input=True,
            qr_decode=True,
            url_valid=True,
            phishing_probability=0.80,
            ocr_completed=True,
            social_engineering_cues=("urgency_or_pressure",),
            brand_claim_present=True,
            brand_domain_checked=True,
            brand_domain_mismatch=True,
            brand_name="ExampleBank",
        )
        self.assertEqual(result.category, Category.CRITICAL)
        self.assertEqual(
            result.evidence_summary["warning_family_count"], 3
        )

    def test_probability_at_threshold_is_flagged(self):
        result = self.assess_case(
            phishing_probability=PHISHING_THRESHOLD
        )
        self.assertEqual(result.category, Category.SUSPICIOUS)

    def test_probability_below_threshold_has_no_url_warning(self):
        result = self.assess_case(
            phishing_probability=PHISHING_THRESHOLD - 0.001
        )
        self.assertEqual(result.category, Category.SAFE)

    def test_brand_mismatch_alone_is_suspicious(self):
        result = self.assess_case(
            brand_claim_present=True,
            brand_domain_checked=True,
            brand_domain_mismatch=True,
        )
        self.assertEqual(result.category, Category.SUSPICIOUS)

    def test_brand_check_incomplete_is_suspicious(self):
        result = self.assess_case(
            brand_claim_present=True,
            brand_domain_checked=False,
        )
        self.assertEqual(result.category, Category.SUSPICIOUS)

    def test_qr_decode_failure_raises_input_error(self):
        with self.assertRaises(ValueError):
            self.assess_case(qr_input=True, qr_decode=False)

    def test_missing_url_validation_raises_input_error(self):
        with self.assertRaises(ValueError):
            assess(Evidence(phishing_probability=0.10))

    def test_invalid_probability_raises_input_error(self):
        for value in (None, -0.01, 1.01, float("nan"), float("inf"), True):
            with self.subTest(probability=value):
                with self.assertRaises(ValueError):
                    self.assess_case(phishing_probability=value)

    def test_output_has_explanation_and_disclaimer(self):
        output = self.assess_case(phishing_probability=0.80).to_dict()
        for key in (
            "category", "reasons", "warnings", "evidence_summary",
            "policy_version", "disclaimer",
        ):
            self.assertIn(key, output)
        self.assertTrue(output["reasons"])
        self.assertTrue(output["warnings"])
        self.assertTrue(output["disclaimer"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
