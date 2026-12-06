
import { describe, it, expect, vi, afterEach } from "vitest";
import {
  validateUrl,
  validateImage,
  scanUrl,
  EngineNotConnectedError,
} from "@/lib/scanApi";

describe("scan validation", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("rejects empty url", () => {
    expect(validateUrl(" ")).not.toBeNull();
  });

  it("rejects non-http schemes", () => {
    expect(validateUrl("javascript:alert(1)")).not.toBeNull();
  });

  it("accepts bare domains", () => {
    expect(validateUrl("example.com/login")).toBeNull();
  });

  it("accepts URLs with https", () => {
    expect(validateUrl("https://example.com/login")).toBeNull();
  });

  it("rejects gif images", () => {
    expect(
      validateImage(new File(["x"], "a.gif", { type: "image/gif" }))
    ).not.toBeNull();
  });

  it("accepts png images", () => {
    expect(
      validateImage(new File(["x"], "a.png", { type: "image/png" }))
    ).toBeNull();
  });

  it("reports engine not connected when the API request fails", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockRejectedValue(new TypeError("Failed to fetch"))
    );

    await expect(
      scanUrl("https://example.com")
    ).rejects.toBeInstanceOf(EngineNotConnectedError);
  });

  const urlResponse = (probability: number, category: string, extra = {}) =>
    vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        url: "https://example.com",
        prediction: probability >= 0.45 ? 0 : 1,
        verdict: "x",
        phishing_probability: probability,
        risk_level: probability >= 0.45 ? "High Risk" : "Lower Risk",
        threshold: 0.45,
        features_analyzed: 23,
        model_type: "HistGradientBoosting",
        risk_assessment: {
          category,
          reasons: ["Engine reason."],
          warnings: probability >= 0.45 ? ["The URL model flagged this URL."] : [],
          evidence_summary: {},
        },
        ...extra,
      }),
    });

  it("uses the backend Safe category for a below-threshold result without claiming verification", async () => {
    vi.stubGlobal("fetch", urlResponse(0.12, "Safe"));
    const result = await scanUrl("https://example.com");
    expect(result.category).toBe("Safe");
    expect(result.score).toBe(12);
    expect(result.explanation).toContain("not independent verification");
  });

  it("shows a single URL-model flag as Suspicious (consistent with the risk engine)", async () => {
    vi.stubGlobal("fetch", urlResponse(0.87, "Suspicious"));
    const result = await scanUrl("http://suspicious-example.com/login");
    expect(result.category).toBe("Suspicious");
    expect(result.score).toBe(87);
    expect(result.explanation).toContain("87%");
    expect(result.explanation).toContain("45%");
    expect(result.signals.some((s) => s.name === "Warning signal")).toBe(true);
  });

  it("rejects a response with no risk assessment", async () => {
    vi.stubGlobal("fetch", urlResponse(0.2, "x", { risk_assessment: undefined }));
    await expect(scanUrl("https://example.com")).rejects.toThrow(/valid risk assessment|incomplete/i);
  });

  it("rejects an out-of-range probability", async () => {
    vi.stubGlobal("fetch", urlResponse(1.7, "Suspicious"));
    await expect(scanUrl("https://example.com")).rejects.toThrow(/invalid probability/);
  });

  it("surfaces backend validation errors", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: false,
        status: 400,
        json: async () => ({ error: "Enter a valid web address." }),
      })
    );
    await expect(scanUrl("https://example.com")).rejects.toThrow("Enter a valid web address.");
  });

  it("handles an unreadable error body", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: false,
        status: 502,
        json: async () => {
          throw new Error("not json");
        },
      })
    );
    await expect(scanUrl("https://example.com")).rejects.toThrow("Request failed (502).");
  });

  it("validates URL edge cases", () => {
    expect(validateUrl("ftp://example.com")).not.toBeNull();
    expect(validateUrl("localhost")).not.toBeNull();
    expect(validateUrl("not a url")).not.toBeNull();
    expect(validateUrl("example.com:8080/x")).toBeNull();
  });

  it("validates image size and type", () => {
    const big = new File([new Uint8Array(5 * 1024 * 1024 + 1)], "a.png", { type: "image/png" });
    expect(validateImage(big)).not.toBeNull();
    expect(validateImage(new File(["x"], "a.jpg", { type: "image/jpeg" }))).toBeNull();
    expect(validateImage(new File(["x"], "a.pdf", { type: "application/pdf" }))).not.toBeNull();
  });
});
