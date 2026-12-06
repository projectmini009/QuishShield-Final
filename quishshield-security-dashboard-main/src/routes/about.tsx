import { createFileRoute } from "@tanstack/react-router";

export const Route = createFileRoute("/about")({
  head: () => ({
    meta: [
      { title: "About — QuishShield" },
      {
        name: "description",
        content:
          "QuishShield is a student research project designed to detect potential phishing threats in URLs and QR codes.",
      },
      { property: "og:title", content: "About QuishShield" },
      {
        property: "og:description",
        content: "A student research project aimed at helping users make safer decisions online.",
      },
    ],
  }),
  component: About,
});

function About() {
  return (
    <section className="mx-auto max-w-3xl px-4 py-16">
      <h1 className="text-3xl font-semibold">About QuishShield</h1>
      <div className="mt-6 space-y-4 text-muted-foreground">
        <p>
          QuishShield is a student research project designed to detect potential phishing threats in
          URLs and QR codes.
        </p>
        <p>It aims to identify suspicious links and help users make safer decisions online.</p>
      </div>
    </section>
  );
}
