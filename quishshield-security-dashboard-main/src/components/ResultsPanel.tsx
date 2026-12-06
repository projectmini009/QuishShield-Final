import type { CheckStatus, RiskCategory, ScanResult } from "@/lib/scanApi";

export const CATEGORIES: { name: RiskCategory; cls: string }[] = [
  { name: "Safe", cls: "text-safe border-safe/40 bg-safe/10" },
  { name: "Suspicious", cls: "text-suspicious border-suspicious/40 bg-suspicious/10" },
  { name: "High Risk", cls: "text-high border-high/40 bg-high/10" },
  { name: "Critical", cls: "text-critical border-critical/40 bg-critical/10" },
];

export type ResultState =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "notConnected"; message: string; target: string }
  | { kind: "error"; message: string }
  | { kind: "result"; result: ScanResult };

const CHECK_LABELS: Record<CheckStatus, { text: string; symbol: string; className: string }> = {
  completed: { text: "Completed", symbol: "✓", className: "border-primary/40 text-primary" },
  failed: { text: "Failed", symbol: "✕", className: "border-destructive/50 text-destructive" },
  unavailable: { text: "Unavailable", symbol: "!", className: "border-suspicious/50 text-suspicious" },
  not_requested: { text: "Not requested", symbol: "–", className: "text-muted-foreground" },
  not_applicable: { text: "Not applicable", symbol: "–", className: "text-muted-foreground" },
};

const categoryDescriptions: Record<RiskCategory, string> = {
  Safe: "No warning indicators were detected by the applicable checks. This is not a guarantee of safety; automated analysis can miss threats.",
  Suspicious:
    "One warning signal was found, or some applicable checks could not be completed. Check the address carefully before signing in, paying, or sharing personal information.",
  "High Risk":
    "Multiple independent warning signals were found. Avoid entering passwords, payment details, or verification codes until you verify the website independently.",
  Critical:
    "Strong, corroborating warning indicators were detected across multiple independent checks. Do not enter sensitive information. Visit the service's official website directly instead.",
};

const safetyAdvice: Record<RiskCategory, string[]> = {
  Safe: [
    "Check that the domain spelling matches the website you intended to visit.",
    "Be cautious if the page unexpectedly asks for passwords, payment details, or security codes.",
    "Remember that no automated check can guarantee that a website is safe.",
  ],
  Suspicious: [
    "Look for misspellings, unfamiliar domain names, and unexpected extra words.",
    "If the link came in an unexpected message, avoid opening it until you verify the sender.",
    "Visit the organisation's official website directly if you need to sign in.",
  ],
  "High Risk": [
    "Do not enter passwords, banking details, or one-time passwords on this page.",
    "Do not download files or approve unexpected requests from the link.",
    "Find the organisation's official website or app independently.",
  ],
  Critical: [
    "Do not enter sensitive information or continue with unexpected requests.",
    "Do not download files from or make payments through the suspicious link.",
    "If the link claims to be from a bank or service, contact that organisation through an official channel.",
  ],
};

export function ResultsPanel({ state }: { state: ResultState }) {
  const result = state.kind === "result" ? state.result : null;
  const active = result?.category;

  const score =
    result && Number.isFinite(result.score)
      ? Math.max(0, Math.min(100, Math.round(result.score)))
      : null;

  return (
    <section aria-live="polite" className="rounded-xl border bg-card p-5 sm:p-6">
      <div>
        <h2 className="text-lg font-semibold">Your Scan Results</h2>
        <p className="mt-1 text-sm text-muted-foreground">
          Understand the result and decide how to handle the link.
        </p>
      </div>

      <div className="mt-4 flex flex-wrap gap-2" aria-label="Risk categories">
        {CATEGORIES.map((category) => (
          <span
            key={category.name}
            className={`rounded-full border px-3 py-1 text-xs font-medium ${category.cls} ${
              active && active !== category.name ? "opacity-30" : ""
            } ${!active ? "opacity-60" : ""}`}
          >
            {category.name}
          </span>
        ))}
      </div>

      <div className="mt-5">
        {state.kind === "idle" && (
          <div className="rounded-lg border bg-secondary/30 p-4">
            <h3 className="font-medium">Ready to check a link?</h3>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">
              Submit a website address or a QR-code image. QuishShield will analyze the URL and show
              an estimated risk category, score, and safety guidance.
            </p>
          </div>
        )}

        {state.kind === "loading" && (
          <div className="rounded-lg border bg-secondary/30 p-4">
            <p className="font-medium">Analyzing your link…</p>
            <p className="mt-2 text-sm text-muted-foreground" role="status">
              The analysis service is checking URL patterns (and, for images, decoding the QR code
              and reading visible text). The first image scan can take a minute while the text
              reader loads. The website itself is never opened.
            </p>
          </div>
        )}

        {state.kind === "notConnected" && (
          <div className="rounded-lg border border-suspicious/40 bg-suspicious/10 p-4 text-sm">
            <p className="font-medium text-suspicious">Analysis service unavailable</p>
            <p className="mt-2 text-muted-foreground">{state.message}</p>
            <p className="mt-3 text-xs text-muted-foreground">
              Input received: <span className="break-all font-mono">{state.target}</span>
            </p>
            <p className="mt-2 text-xs text-muted-foreground">
              Check that the Python backend is running and try again.
            </p>
          </div>
        )}

        {state.kind === "error" && (
          <div
            className="rounded-lg border border-destructive/40 bg-destructive/10 p-4 text-sm"
            role="alert"
          >
            <p className="font-medium text-destructive">We couldn't complete the analysis</p>
            <p className="mt-2 text-destructive">{state.message}</p>
            <p className="mt-2 text-muted-foreground">
              Check the web address or image and try again.
            </p>
          </div>
        )}
      </div>

      {result && (
        <div className="mt-5 space-y-4">
          <div className="rounded-lg border bg-secondary/30 p-4">
            <p className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
              Overall assessment
            </p>
            <p className="mt-2 text-xl font-semibold">{result.category}</p>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">
              {categoryDescriptions[result.category]}
            </p>
          </div>

          <div className="rounded-lg border bg-secondary/30 p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="font-semibold">Model risk score</h3>
              <span className="font-mono text-lg font-semibold">
                {score === null ? "Unavailable" : `${score}/100`}
              </span>
            </div>

            {score !== null && (
              <div
                className="mt-3 h-2.5 overflow-hidden rounded-full bg-muted"
                role="progressbar"
                aria-label="Model risk score"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={score}
              >
                <div
                  className="h-full rounded-full bg-primary transition-all"
                  style={{ width: `${score}%` }}
                />
              </div>
            )}

            <p className="mt-3 text-sm leading-6 text-muted-foreground">
              The score represents the model's estimated phishing probability expressed on a 0–100
              scale. A higher score means the model estimates a higher phishing probability. It is
              not a confirmed measure of harm, and it does not guarantee that a website is safe or
              malicious.
            </p>
          </div>

          {result.checks && result.checks.length > 0 && (
            <div className="rounded-lg border bg-secondary/30 p-4" data-testid="checks-panel">
              <h3 className="font-semibold">Checks performed</h3>
              <p className="mt-1 text-xs text-muted-foreground">
                Which checks ran, which failed, and which were unavailable. A failed or unavailable
                check is missing evidence, never a clean result.
              </p>
              <ul className="mt-3 space-y-2">
                {result.checks.map((check) => {
                  const label = CHECK_LABELS[check.status];
                  return (
                    <li
                      key={check.id}
                      className="flex flex-col gap-1 rounded-md border bg-background/50 p-3 sm:flex-row sm:items-start sm:justify-between"
                    >
                      <div>
                        <p className="text-sm font-medium">{check.name}</p>
                        <p className="mt-1 text-sm leading-6 text-muted-foreground">
                          {check.detail}
                        </p>
                      </div>
                      <span
                        className={`shrink-0 self-start rounded-full border px-2.5 py-0.5 text-xs font-medium ${label.className}`}
                      >
                        {label.symbol} {label.text}
                      </span>
                    </li>
                  );
                })}
              </ul>
            </div>
          )}

          <div className="rounded-lg border bg-secondary/30 p-4">
            <h3 className="font-semibold">Why did QuishShield give this result?</h3>
            <p className="mt-2 text-sm leading-6">{result.explanation}</p>

            {result.signals.length > 0 ? (
              <div className="mt-4 space-y-3">
                <h4 className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
                  Information analyzed
                </h4>
                <ul className="space-y-3">
                  {result.signals.map((signal, index) => (
                    <li
                      key={`${signal.name}-${index}`}
                      className="rounded-md border bg-background/50 p-3"
                    >
                      <p className="text-sm font-medium">{signal.name}</p>
                      <p className="mt-1 text-sm leading-6 text-muted-foreground">
                        {signal.detail}
                      </p>
                    </li>
                  ))}
                </ul>
              </div>
            ) : (
              <p className="mt-3 text-sm text-muted-foreground">
                The service did not return any additional explanation for this result.
              </p>
            )}
          </div>

          <div className="rounded-lg border bg-secondary/30 p-4">
            <h3 className="font-semibold">What should you do next?</h3>
            <ul className="mt-3 list-disc space-y-2 pl-5 text-sm leading-6">
              {safetyAdvice[result.category].map((advice) => (
                <li key={advice}>{advice}</li>
              ))}
            </ul>
          </div>

          {result.decodedUrl && (
            <div className="rounded-lg border bg-secondary/30 p-4">
              <h3 className="font-semibold">Website address analyzed</h3>
              <p className="mt-2 break-all font-mono text-sm text-primary">{result.decodedUrl}</p>
              <p className="mt-2 text-xs leading-5 text-muted-foreground">
                Check the spelling and domain carefully. This display does not mean the website has
                been independently verified.
              </p>
            </div>
          )}

          <div className="rounded-lg border border-suspicious/30 p-4">
            <h3 className="text-sm font-semibold">Important safety note</h3>
            <p className="mt-2 text-xs leading-5 text-muted-foreground">
              QuishShield uses machine learning to estimate phishing risk from URL features.
              Predictions can be wrong. This version does not independently verify the live
              website's content or guarantee that a link is safe. Use the result as guidance and
              verify unfamiliar links through a trusted source.
            </p>
          </div>
        </div>
      )}
    </section>
  );
}
