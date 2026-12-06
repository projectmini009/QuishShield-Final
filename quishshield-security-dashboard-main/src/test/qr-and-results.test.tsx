import { describe, it, expect, vi, afterEach } from "vitest";
import { render, screen } from "@testing-library/react";
import { scanQrImage, type RiskCategory } from "@/lib/scanApi";
import { ResultsPanel, CATEGORIES } from "@/components/ResultsPanel";

const qrBody = (category: string, ocr: Record<string, unknown> = {}) => ({
  message: "ok",
  qr_decoding: "Success",
  url: "https://example.com/x",
  analysis: {
    phishing_probability: 0.8,
    threshold: 0.45,
    features_analyzed: 23,
    model_type: "HistGradientBoosting",
    prediction: 0,
    verdict: "x",
    risk_level: "High Risk",
  },
  ocr_context: {
    ocr_completed: true,
    text_found: true,
    extracted_text: "Scan now",
    social_engineering_cues: [],
    ...ocr,
  },
  risk_assessment: { category, reasons: ["Reason."], warnings: ["Warn."], evidence_summary: {} },
});

const png = () => new File(["x"], "q.png", { type: "image/png" });

describe("QR scan API", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("maps every backend risk category", async () => {
    for (const c of ["Safe", "Suspicious", "High Risk", "Critical"]) {
      vi.stubGlobal(
        "fetch",
        vi.fn().mockResolvedValue({ ok: true, json: async () => qrBody(c) })
      );
      expect((await scanQrImage(png())).category).toBe(c);
    }
  });

  it("rejects an unknown category", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({ ok: true, json: async () => qrBody("Totally Fine") })
    );
    await expect(scanQrImage(png())).rejects.toThrow(/unrecognised risk category/);
  });

  it("states that failed OCR is missing evidence, not a clean result", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => qrBody("Suspicious", { ocr_completed: false, text_found: false }),
      })
    );
    const r = await scanQrImage(png());
    const ocr = r.signals.find((s) => s.name.includes("OCR"));
    expect(ocr?.detail).toContain("missing evidence");
  });

  it("reports a failed decode returned by the backend", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: false,
        status: 400,
        json: async () => ({ error: "No readable QR code was found. Try a clearer image." }),
      })
    );
    await expect(scanQrImage(png())).rejects.toThrow("No readable QR code");
  });
});

describe("ResultsPanel states", () => {
  const cats: RiskCategory[] = ["Safe", "Suspicious", "High Risk", "Critical"];

  it("renders all four categories as legend badges", () => {
    render(<ResultsPanel state={{ kind: "idle" }} />);
    expect(CATEGORIES.map((c) => c.name)).toEqual(cats);
    for (const c of cats) expect(screen.getByText(c)).toBeTruthy();
  });

  it.each(cats)("renders the %s result without overclaiming", (category) => {
    render(
      <ResultsPanel
        state={{
          kind: "result",
          result: {
            category,
            score: 50,
            signals: [{ name: "Sig", detail: "Detail" }],
            explanation: "Because.",
            decodedUrl: "https://example.com",
          },
        }}
      />
    );
    expect(screen.getByText("Overall assessment")).toBeTruthy();
    expect(screen.getByText("Because.")).toBeTruthy();
    const text = document.body.textContent || "";
    expect(text).not.toMatch(/verified safe|100% safe|guaranteed safe/i);
    if (category !== "Safe") expect(text).not.toMatch(/(?<!not mean )the link is safe\./i);
  });

  it("renders loading, error and not-connected states", () => {
    const { unmount } = render(<ResultsPanel state={{ kind: "loading" }} />);
    expect(screen.getByText(/Analyzing your link/)).toBeTruthy();
    unmount();
    const e = render(<ResultsPanel state={{ kind: "error", message: "Bad input" }} />);
    expect(screen.getByRole("alert").textContent).toContain("Bad input");
    e.unmount();
    render(
      <ResultsPanel state={{ kind: "notConnected", message: "down", target: "example.com" }} />
    );
    expect(screen.getByText("Analysis service unavailable")).toBeTruthy();
  });
});
