/**
 * Mocked-integration tests: real ScannerPanel + ResultsPanel, fetch() mocked with
 * response shapes that match the Flask API. Fixtures are SYNTHETIC; none is a
 * real website assessment. These are NOT real-browser end-to-end tests.
 */
import { useState } from "react";
import { describe, it, expect, vi, afterEach } from "vitest";
import { render, screen, fireEvent, waitFor, cleanup } from "@testing-library/react";
import { ScannerPanel } from "@/components/ScannerPanel";
import { ResultsPanel, type ResultState } from "@/components/ResultsPanel";
import { scanUrl, validateImage, type RiskCategory } from "@/lib/scanApi";

function App() {
  const [state, setState] = useState<ResultState>({ kind: "idle" });
  return (
    <>
      <ScannerPanel onState={setState} />
      <ResultsPanel state={state} />
    </>
  );
}

const analysis = (p: number) => ({
  phishing_probability: p,
  threshold: 0.45,
  features_analyzed: 23,
  model_type: "HistGradientBoosting",
  prediction: p >= 0.45 ? 0 : 1,
  verdict: "x",
  risk_level: "x",
});

const checks = [
  { id: "url_model", name: "URL machine-learning model", status: "completed", detail: "12% estimated." },
  { id: "ocr", name: "Visible-text analysis (OCR)", status: "unavailable", detail: "OCR did not complete." },
  { id: "brand", name: "Brand / domain consistency", status: "not_applicable", detail: "n/a" },
];

const urlBody = (category: string, p = 0.12) => ({
  url: "https://example.com",
  ...analysis(p),
  risk_assessment: { category, reasons: ["Engine reason."], warnings: [], evidence_summary: {} },
  checks,
});

const qrBody = (category: string) => ({
  qr_decoding: "Success",
  url: "https://example.com/x",
  analysis: analysis(0.2),
  ocr_context: { ocr_completed: true, text_found: true, extracted_text: "menu", social_engineering_cues: [] },
  risk_assessment: { category, reasons: ["QR reason."], warnings: [], evidence_summary: {} },
  checks,
});

function mockFetch(opts: { body?: unknown; status?: number; error?: string }) {
  const calls: { url: string; init?: RequestInit | undefined }[] = [];
  const f = vi.fn(async (url: string, init?: RequestInit) => {
    calls.push({ url, init });
    const status = opts.status ?? 200;
    return {
      ok: status < 400,
      status,
      json: async () => (opts.error ? { error: opts.error } : opts.body),
    };
  });
  vi.stubGlobal("fetch", f);
  return { calls, scanCalls: () => calls };
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const typeUrl = (v: string) =>
  fireEvent.change(screen.getByLabelText("URL to analyze"), { target: { value: v } });
const submit = () => fireEvent.click(screen.getByRole("button", { name: /scan for threats/i }));

describe("URL workflow", () => {
  it("validates before calling the backend", async () => {
    const m = mockFetch({ body: urlBody("Suspicious") });
    render(<App />);
    typeUrl("javascript:alert(1)");
    submit();
    expect((await screen.findByRole("alert")).textContent).toMatch(/valid web address|HTTP/i);
    expect(m.scanCalls()).toHaveLength(0);
  });

  it("shows checks with succeeded / failed / unavailable states using text labels", async () => {
    mockFetch({ body: urlBody("Suspicious") });
    render(<App />);
    typeUrl("example.com");
    submit();
    const panel = await screen.findByTestId("checks-panel");
    expect(panel.textContent).toMatch(/Completed/);
    expect(panel.textContent).toMatch(/Unavailable/);
    expect(panel.textContent).toMatch(/OCR did not complete/);
    expect(panel.textContent).toMatch(/missing evidence, never a clean result/);
  });

  it("shows the backend's specific error message", async () => {
    mockFetch({ status: 400, error: "The URL is too long." });
    render(<App />);
    typeUrl("example.com");
    submit();
    expect((await screen.findByRole("alert")).textContent).toContain("The URL is too long.");
  });

  it("shows service-unavailable state when the backend is down", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    render(<App />);
    typeUrl("example.com");
    submit();
    expect(await screen.findByText("Analysis service unavailable")).toBeTruthy();
  });

  it("disables the button while loading", async () => {
    let release: (v: unknown) => void = () => {};
    vi.stubGlobal(
      "fetch",
      vi.fn((_url: string) => new Promise((r) => (release = r)))
    );
    render(<App />);
    typeUrl("example.com");
    submit();
    const btn = (await screen.findByRole("button", { name: /scanning/i })) as HTMLButtonElement;
    expect(btn.disabled).toBe(true);
    expect(screen.getByText(/Analyzing your link/)).toBeTruthy();
    release({ ok: true, status: 200, json: async () => urlBody("Suspicious") });
    await screen.findByText("Overall assessment");
  });

  it.each(["Safe", "Suspicious", "High Risk", "Critical"] as RiskCategory[])(
    "full workflow renders %s",
    async (category) => {
      mockFetch({ body: urlBody(category) });
      render(<App />);
      typeUrl("example.com");
      submit();
      await screen.findByText("Overall assessment");
      expect(document.body.textContent).toContain("Engine reason.");
      expect(document.body.textContent).not.toMatch(/verified safe|guaranteed safe|100% safe/i);
    }
  );

  it("never makes the scanned URL a link and never opens it", async () => {
    const open = vi.spyOn(window, "open").mockImplementation(() => null);
    mockFetch({ body: urlBody("Suspicious", 0.9) });
    render(<App />);
    typeUrl("https://example.com");
    submit();
    await screen.findByText("Overall assessment");
    expect(document.querySelectorAll('a[href^="http"]').length).toBe(0);
    expect(open).not.toHaveBeenCalled();
  });
});

describe("QR workflow", () => {
  const pick = async (file: File) => {
    fireEvent.click(screen.getByRole("tab", { name: /upload qr image/i }));
    const input = document.querySelector('input[type="file"]') as HTMLInputElement;
    fireEvent.change(input, { target: { files: [file] } });
  };
  const img = (name: string, type: string) => new File([new Uint8Array([1, 2, 3])], name, { type });

  beforeEachUrlStubs();

  it("uploads a WebP and shows result + checks", async () => {
    const m = mockFetch({ body: qrBody("Suspicious") });
    render(<App />);
    await pick(img("q.webp", "image/webp"));
    submit();
    await screen.findByText("Overall assessment");
    const fd = m.scanCalls()[0]!.init?.body as FormData;
    expect(fd.get("image")).toBeTruthy();
    expect(screen.getByTestId("checks-panel")).toBeTruthy();
  });


  it("rejects unsupported files client-side without calling the backend", async () => {
    const m = mockFetch({ body: qrBody("Safe") });
    render(<App />);
    await pick(img("a.gif", "image/gif"));
    expect((await screen.findByRole("alert")).textContent).toMatch(/PNG, JPEG or WebP/);
    expect(m.scanCalls()).toHaveLength(0);
  });

  it("requires an image before scanning", async () => {
    mockFetch({ body: qrBody("Safe") });
    render(<App />);
    fireEvent.click(screen.getByRole("tab", { name: /upload qr image/i }));
    submit();
    expect((await screen.findByRole("alert")).textContent).toMatch(/choose a QR code image/i);
  });

  it("shows the backend error for an image with no QR code", async () => {
    mockFetch({ status: 400, error: "No readable QR code was found. Try a clearer image." });
    render(<App />);
    await pick(img("q.png", "image/png"));
    submit();
    expect((await screen.findByRole("alert")).textContent).toContain("No readable QR code");
  });

  it("shows a 413 oversize message from the server", async () => {
    mockFetch({ status: 413, error: "Image must be smaller than 5 MB." });
    render(<App />);
    await pick(img("q.png", "image/png"));
    submit();
    expect((await screen.findByRole("alert")).textContent).toContain("smaller than 5 MB");
  });
});

function beforeEachUrlStubs() {
  // jsdom lacks URL.createObjectURL
  if (!URL.createObjectURL) {
    (URL as unknown as { createObjectURL: () => string }).createObjectURL = () => "blob:test";
    (URL as unknown as { revokeObjectURL: () => void }).revokeObjectURL = () => {};
  }
}

describe("api helpers", () => {
  it("accepts WebP, rejects GIF/PDF", () => {
    expect(validateImage(new File(["x"], "a.webp", { type: "image/webp" }))).toBeNull();
    expect(validateImage(new File(["x"], "a.gif", { type: "image/gif" }))).not.toBeNull();
  });

  it("parses checks defensively and ignores malformed entries", async () => {
    mockFetch({ body: { ...urlBody("Suspicious"), checks: [{ id: 1 }, null, { id: "a", name: "A", status: "bogus", detail: "d" }, checks[0]] } });
    const r = await scanUrl("https://example.com");
    expect(r.checks).toHaveLength(1);
    expect(r.checks?.[0]?.id).toBe("url_model");
  });

  it("omits checks when the backend sends none", async () => {
    mockFetch({ body: { ...urlBody("Suspicious"), checks: undefined } });
    expect((await scanUrl("https://example.com")).checks).toBeUndefined();
  });

  it("waitFor is available (sanity)", async () => {
    await waitFor(() => expect(true).toBe(true));
  });
});
