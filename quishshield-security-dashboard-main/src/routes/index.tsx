import { createFileRoute } from "@tanstack/react-router";
import { useState } from "react";
import { ScannerPanel } from "@/components/ScannerPanel";
import { ResultsPanel, type ResultState } from "@/components/ResultsPanel";
import { HowItWorks } from "@/components/HowItWorks";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "QuishShield — Scan URLs & QR Codes for Phishing" },
      {
        name: "description",
        content: "Explainable, context-aware phishing analysis for direct URLs and QR-code images.",
      },
      { property: "og:title", content: "QuishShield — Scan Smart. Stay Safe." },
      {
        property: "og:description",
        content: "Explainable phishing analysis for URLs and QR codes.",
      },
    ],
  }),
  component: Index,
});

function Index() {
  const [state, setState] = useState<ResultState>({ kind: "idle" });
  return (
    <>
      <section className="relative overflow-hidden">
        <div className="pointer-events-none absolute inset-0 bg-hero" />
        <div className="pointer-events-none absolute inset-0 grid-bg opacity-40" />
        <div className="relative mx-auto max-w-6xl px-4 pb-10 pt-16 text-center sm:pt-24">
          <p className="font-mono text-xs uppercase tracking-[0.25em] text-primary">
            URL & QR phishing analysis
          </p>
          <h1 className="mt-4 text-4xl font-bold tracking-tight sm:text-6xl">
            Scan Smart. Stay Safe.
          </h1>
          <p className="mx-auto mt-4 max-w-2xl text-muted-foreground sm:text-lg">
            QuishShield analyzes URLs and QR codes for potential phishing threats, and explains why
            a link may be risky.
          </p>
        </div>
      </section>
      <section className="mx-auto grid max-w-6xl gap-6 px-4 lg:grid-cols-2">
        <ScannerPanel onState={setState} />
        <ResultsPanel state={state} />
      </section>
      <HowItWorks />
    </>
  );
}
