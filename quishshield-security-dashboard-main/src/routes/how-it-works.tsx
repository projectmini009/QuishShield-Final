import { createFileRoute } from "@tanstack/react-router";
import { HowItWorks } from "@/components/HowItWorks";

export const Route = createFileRoute("/how-it-works")({
  head: () => ({
    meta: [
      { title: "How It Works — QuishShield" },
      {
        name: "description",
        content: "URL analysis, QR decoding, context analysis, and explainable risk scoring.",
      },
      { property: "og:title", content: "How QuishShield Works" },
      {
        property: "og:description",
        content: "The four-stage analysis pipeline behind QuishShield.",
      },
    ],
  }),
  component: HowItWorks,
});
