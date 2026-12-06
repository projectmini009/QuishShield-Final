const steps = [
  {
    n: "01",
    title: "URL Analysis",
    body: "Examines the structure of a link — domain, subdomains, path, and encoding — for patterns associated with phishing.",
  },
  {
    n: "02",
    title: "QR Decoding",
    body: "Extracts the embedded payload from an uploaded QR image so the hidden destination can be inspected before anyone visits it.",
  },
  {
    n: "03",
    title: "Context Analysis",
    body: "Considers the surrounding context of the link, such as brand impersonation cues and redirect behaviour.",
  },
  {
    n: "04",
    title: "Explainable Risk Scoring",
    body: "Combines signals into a risk category and score, with a plain-language explanation of which signals contributed.",
  },
];

export function HowItWorks() {
  return (
    <section className="mx-auto max-w-6xl px-4 py-16">
      <h2 className="text-2xl font-semibold sm:text-3xl">How QuishShield Works</h2>
      <p className="mt-2 max-w-2xl text-muted-foreground">
        The planned analysis pipeline. These stages run in the analysis service, which is not
        connected yet.
      </p>
      <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {steps.map((s) => (
          <article
            key={s.n}
            className="rounded-xl border bg-card p-5 transition-colors hover:border-primary/50"
          >
            <span className="font-mono text-sm text-primary">{s.n}</span>
            <h3 className="mt-2 font-semibold">{s.title}</h3>
            <p className="mt-2 text-sm text-muted-foreground">{s.body}</p>
          </article>
        ))}
      </div>
    </section>
  );
}
