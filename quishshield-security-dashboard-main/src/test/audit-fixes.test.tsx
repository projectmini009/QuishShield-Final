import { describe, it, expect, vi, afterEach } from "vitest";
import { describeOcrCues, scanQrImage } from "@/lib/scanApi";

describe("OCR cue wording distinguishes scored vs informational cues", () => {
  it("counts only warning families as scored", () => {
    const t = describeOcrCues(["urgency_or_pressure", "credential_request"]);
    expect(t).toContain("counted in the risk assessment: 2");
    expect(t).not.toMatch(/Informational/);
  });

  it("reports account-verification wording separately and not as a warning", () => {
    const t = describeOcrCues(["account_verification_language"]);
    expect(t).toContain("counted in the risk assessment: 0");
    expect(t).toMatch(/Informational account-verification wording.*not counted toward the risk category.*: 1/);
  });

  it("handles mixed cues and no cues", () => {
    const mixed = describeOcrCues(["account_verification_language", "payment_or_financial_request"]);
    expect(mixed).toContain("family counted in the risk assessment: 1");
    expect(mixed).toMatch(/: 1\.$/);
    expect(describeOcrCues([])).toContain("counted in the risk assessment: 0");
  });
});

describe("QR result OCR signal", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("does not present informational wording as a counted warning", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({
          qr_decoding: "Success",
          url: "https://example.com/x",
          analysis: {
            phishing_probability: 0.02,
            threshold: 0.45,
            features_analyzed: 23,
            model_type: "HistGradientBoosting",
            prediction: 1,
            verdict: "x",
            risk_level: "x",
          },
          ocr_context: {
            ocr_completed: true,
            text_found: true,
            extracted_text: "Verify your account",
            social_engineering_cues: ["account_verification_language"],
          },
          risk_assessment: { category: "Safe", reasons: [], warnings: [], evidence_summary: {} },
        }),
      })
    );
    const r = await scanQrImage(new File(["x"], "q.png", { type: "image/png" }));
    const ocr = r.signals.find((s) => s.name.includes("OCR"));
    expect(ocr?.detail).toContain("counted in the risk assessment: 0");
    expect(ocr?.detail).not.toMatch(/Social-engineering cues detected: 1/);
  });
});
