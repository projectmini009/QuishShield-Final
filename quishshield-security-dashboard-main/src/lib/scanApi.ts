
const API_URL: string =
  (import.meta.env?.["VITE_API_URL"] as string | undefined)?.replace(/\/+$/, "") ||
  "http://127.0.0.1:5000";

// OCR model loading on the first image scan can be slow.
const REQUEST_TIMEOUT_MS = 180_000;

async function apiFetch(path: string, init: RequestInit): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    return await fetch(`${API_URL}${path}`, { ...init, signal: controller.signal });
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") {
      throw new Error("The analysis took too long and was stopped. Please try again.");
    }
    throw new EngineNotConnectedError();
  } finally {
    clearTimeout(timer);
  }
}

export type RiskCategory =
  | "Safe"
  | "Suspicious"
  | "High Risk"
  | "Critical";

export interface ScanSignal {
  name: string;
  detail: string;
  weight?: number;
}

export type CheckStatus =
  | "completed"
  | "failed"
  | "unavailable"
  | "not_requested"
  | "not_applicable";

export interface ScanCheck {
  id: string;
  name: string;
  status: CheckStatus;
  detail: string;
}


export interface ScanResult {
  category: RiskCategory;
  score: number;
  signals: ScanSignal[];
  explanation: string;
  decodedUrl?: string;
  checks?: ScanCheck[] | undefined;
}

const CHECK_STATUSES: CheckStatus[] = [
  "completed",
  "failed",
  "unavailable",
  "not_requested",
  "not_applicable",
];

function parseChecks(value: unknown): ScanCheck[] | undefined {
  if (!Array.isArray(value)) return undefined;
  const out: ScanCheck[] = [];
  for (const c of value) {
    if (
      c &&
      typeof c.id === "string" &&
      typeof c.name === "string" &&
      typeof c.detail === "string" &&
      CHECK_STATUSES.includes(c.status)
    ) {
      out.push({ id: c.id, name: c.name, status: c.status, detail: c.detail });
    }
  }
  return out.length ? out : undefined;
}


export class EngineNotConnectedError extends Error {
  constructor() {
    super("The Python analysis service is unavailable.");
    this.name = "EngineNotConnectedError";
  }
}

interface UrlAnalysis {
  url?: string;
  prediction: number;
  verdict: string;
  phishing_probability: number;
  risk_level: string;
  threshold: number;
  features_analyzed: number;
  model_type: string;
  disclaimer?: string;
  risk_assessment?: RiskAssessment;
  checks?: unknown;
}

interface OCRContext {
  ocr_completed: boolean;
  text_found: boolean;
  extracted_text: string;
  social_engineering_cues: string[];
  warning?: string | null;
  disclaimer?: string;
}

interface RiskAssessment {
  category: RiskCategory;
  reasons: string[];
  warnings: string[];
  evidence_summary: {
    brand_claim_present?: boolean;
    brand_domain_mismatch?: boolean | null;
    ocr_completed?: boolean;
    phishing_probability?: number;
    qr_decode?: boolean;
    social_engineering_cue_count?: number;
    url_model_threshold?: number;
    url_valid?: boolean;
  };
  disclaimer?: string;
}

interface CombinedQrResponse {
  message?: string;
  qr_decoding: string;
  url: string;
  analysis: UrlAnalysis;
  ocr_context: OCRContext;
  risk_assessment: RiskAssessment;
  checks?: unknown;
  disclaimer?: string;
}

async function getErrorMessage(response: Response): Promise<string> {
  try {
    const data = await response.json();
    if (typeof data?.error === "string" && data.error) return data.error;
    return `Request failed (${response.status}).`;
  } catch {
    return `Request failed (${response.status}).`;
  }
}

function isRiskCategory(value: unknown): value is RiskCategory {
  return (
    value === "Safe" ||
    value === "Suspicious" ||
    value === "High Risk" ||
    value === "Critical"
  );
}

// Mirrors NON_ESCALATING_OCR_CUES in the backend: these cue families are shown
// as context but are NOT counted in the risk assessment.
const INFORMATIONAL_OCR_CUES = ["account_verification_language"];

export function describeOcrCues(cues: string[]): string {
  const scored = cues.filter((c) => !INFORMATIONAL_OCR_CUES.includes(c));
  const informational = cues.filter((c) => INFORMATIONAL_OCR_CUES.includes(c));
  const plural = (n: number) => (n === 1 ? "family" : "families");

  const parts = [
    `Warning cue ${plural(scored.length)} counted in the risk assessment: ${scored.length}.`,
  ];
  if (informational.length > 0) {
    parts.push(
      `Informational account-verification wording (shown for context, not counted toward the risk category): ${informational.length}.`
    );
  }
  return parts.join(" ");
}

function buildQrResult(data: CombinedQrResponse): ScanResult {
  if (data.qr_decoding !== "Success" || !data.url) {
    throw new Error("The QR code could not be decoded successfully.");
  }

  const probability = Number(data.analysis?.phishing_probability);

  if (!Number.isFinite(probability) || probability < 0 || probability > 1) {
    throw new Error("The analysis service returned an invalid probability.");
  }

  const threshold = Number(data.analysis?.threshold);

  if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) {
    throw new Error("The analysis service returned an invalid threshold.");
  }

  const category = data.risk_assessment?.category;

  if (!isRiskCategory(category)) {
    throw new Error("The risk engine returned an unrecognised risk category.");
  }

  const percentage = Math.round(probability * 100);
  const reasons = data.risk_assessment.reasons || [];
  const warnings = data.risk_assessment.warnings || [];
  const ocr = data.ocr_context;

  const explanation =
    reasons.length > 0
      ? reasons.join(" ")
      : "The risk engine completed its assessment using the available evidence.";

  const signals: ScanSignal[] = [
    {
      name: "QR code decoding",
      detail: `The uploaded image was decoded successfully. The extracted web address was ${data.url}.`,
    },
    {
      name: "Machine-learning URL analysis",
      detail:
        `The ${data.analysis.model_type || "machine-learning"} model analyzed ${data.analysis.features_analyzed} URL features and estimated a ${percentage}% phishing probability. The model threshold is ${Math.round(threshold * 100)}%.`,
    },
    {
      name: "Visible-text analysis (OCR)",
      detail: ocr?.ocr_completed
        ? ocr.text_found
          ? `Text extracted from the uploaded image: ${ocr.extracted_text || "Text detected"}. ${describeOcrCues(ocr.social_engineering_cues || [])}`
          : "OCR completed, but no readable surrounding text was found in the uploaded image."
        : "OCR could not be completed, so visible-text cues were not evaluated. This is missing evidence, not evidence that the image is free of warning text.",
    },
    {
      name: "Explainable risk assessment",
      detail: `The combined risk engine classified this QR scan as ${category}. ${
        warnings.length > 0
          ? warnings.join(" ")
          : "No additional warnings were returned."
      }`,
    },
  ];

  return {
    category,
    score: percentage,
    signals,
    explanation,
    decodedUrl: data.url,
    checks: parseChecks(data.checks),
  };
}

async function analyzeUrl(url: string): Promise<ScanResult> {
  const response = await apiFetch("/api/analyze", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ url }),
    });

  if (!response.ok) {
    throw new Error(await getErrorMessage(response));
  }

  let data: UrlAnalysis;
  try {
    data = (await response.json()) as UrlAnalysis;
  } catch {
    throw new Error("The analysis service returned an unreadable response.");
  }
  const probability = Number(data.phishing_probability);

  if (!Number.isFinite(probability) || probability < 0 || probability > 1) {
    throw new Error("The analysis service returned an invalid probability.");
  }

  const threshold = Number(data.threshold);

  if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) {
    throw new Error("The analysis service returned an invalid threshold.");
  }

  const percentage = Math.round(probability * 100);
  const thresholdPct = Math.round(threshold * 100);

  // Only accept one of the four categories returned by the backend risk engine.
  // Missing or malformed assessments are errors, never silently classified Safe.
  const assessment = data.risk_assessment;
  if (!assessment || !isRiskCategory(assessment.category)) {
    throw new Error(
      "The analysis service did not return a valid risk assessment. The available evidence is incomplete; treat this link cautiously."
    );
  }

  const category: RiskCategory = assessment.category;
  const reasons = (assessment.reasons || []).join(" ");
  const explanation =
    `The model estimates a ${percentage}% phishing probability for this web address ` +
    `(flag threshold ${thresholdPct}%). ` +
    (probability >= threshold
      ? "This meets or exceeds the threshold, so the address was flagged. "
      : "This is below the threshold. That is a lower-risk model prediction, not independent verification that the website is safe. ") +
    (reasons ? `${reasons} ` : "") +
    "This version does not open or independently verify the website's content.";

  return {
    category,
    score: percentage,
    signals: [
      {
        name: "Web address analysis",
        detail:
          `The ${data.model_type || "machine-learning"} model examined ${data.features_analyzed} URL features and estimated a ${percentage}% phishing probability. ` +
          `The classification threshold is ${thresholdPct}%. The website's actual content was not opened or verified.`,
      },
      ...((assessment?.warnings || []).map((w) => ({
        name: "Warning signal",
        detail: w,
      }))),
    ],
    explanation,
    decodedUrl: data.url || url,
    checks: parseChecks(data.checks),
  };
}

export const scanUrl = (url: string) => analyzeUrl(url);

export async function scanQrImage(file: File): Promise<ScanResult> {
  const formData = new FormData();
  formData.append("image", file);

  const response = await apiFetch("/api/scan/qr/analyze", {
      method: "POST",
      body: formData,
    });

  if (!response.ok) {
    throw new Error(await getErrorMessage(response));
  }

  let data: CombinedQrResponse;
  try {
    data = (await response.json()) as CombinedQrResponse;
  } catch {
    throw new Error("The analysis service returned an unreadable response.");
  }

  return buildQrResult(data);
}

export function normalizeUrl(input: string): string {
  const trimmed = input.trim();

  if (!trimmed) return trimmed;

  // Preserve explicit schemes ("https://", "ftp://") and opaque schemes
  // ("javascript:", "mailto:") so they are rejected rather than rewritten.
  // "host:8080/path" is a bare domain with a port, not a scheme.
  if (
    /^[a-zA-Z][a-zA-Z\d+.-]*:\/\//.test(trimmed) ||
    /^[a-zA-Z][a-zA-Z\d+.-]*:(?!\d+(?:[/?#]|$))/.test(trimmed) ||
    trimmed.startsWith("//")
  ) {
    return trimmed;
  }

  return `https://${trimmed}`;
}

export function validateUrl(input: string): string | null {
  const trimmed = input.trim();

  if (!trimmed) {
    return "Please enter a web address.";
  }

  const normalized = normalizeUrl(trimmed);

  try {
    const url = new URL(normalized);

    if (!["http:", "https:"].includes(url.protocol)) {
      return "Only HTTP and HTTPS web addresses are supported.";
    }

    if (!url.hostname || !url.hostname.includes(".")) {
      return "Please enter a valid web address, such as https://example.com.";
    }

    return null;
  } catch {
    return "Please enter a valid web address.";
  }
}

export const ACCEPTED_TYPES = ["image/png", "image/jpeg", "image/webp"];
export const MAX_FILE_MB = 5;

export function validateImage(file: File): string | null {
  if (!ACCEPTED_TYPES.includes(file.type)) {
    return "Please upload a PNG, JPEG or WebP image.";
  }

  if (file.size > MAX_FILE_MB * 1024 * 1024) {
    return `The image is too large. Please choose an image under ${MAX_FILE_MB} MB.`;
  }

  return null;
}
