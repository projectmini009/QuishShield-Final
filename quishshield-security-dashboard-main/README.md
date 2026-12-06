# QuishShield Security Dashboard

Build a professional, modern, responsive cybersecurity web application named QuishShield.

Project purpose: QuishShield is an explainable, context-aware phishing detection system for direct URLs and QR-code images.

Design requirements

Use React and Tailwind CSS.

Create a polished cybersecurity dashboard with a dark navy background, subtle teal accents, clean typography, and accessible contrast.

Include a navbar with the QuishShield name, a shield-style logo, and navigation links for Home, How It Works, and About.

Add a hero section titled “Scan Smart. Stay Safe.” with a short description explaining that QuishShield analyzes URLs and QR codes for potential phishing threats.

Create a central scanner panel with two modes: “Enter URL” and “Upload QR Image.”

The URL mode should include a URL input field and a “Scan for Threats” button.

The QR mode should include a drag-and-drop image upload area that accepts PNG, JPG, and JPEG images, with a preview of the selected image.

Add a results panel designed to display a risk category, risk score, contributing signals, and a plain-language explanation.

Include the possible categories Safe, Suspicious, High Risk, Critical, and Inconclusive.

Add a “How QuishShield Works” section showing URL analysis, QR decoding, context analysis, and explainable risk scoring.

Make the page responsive for desktop, tablet, and mobile.

Use reusable React components, sensible component names, and a clear project structure.

Add basic client-side input validation and friendly error messages.

Important functionality rules

Do not pretend that phishing detection is implemented yet.

Do not invent scan results, risk scores, model accuracy, or security claims.

Until the backend is connected, show a clear message such as “Detection engine not connected yet — results will appear when the analysis service is integrated.”

Do not automatically open or navigate to submitted URLs.

Keep the interface ready for future integration with a Python Flask REST API.

Generate the working frontend and provide clear instructions for running it locally.

This project was built with [Lovable](https://lovable.dev).

## Build with Lovable

Continue developing this project in the [Lovable editor](https://lovable.dev/projects/e8105bc6-d8e1-57cf-91fb-469c1f558fa3).

- **Ship faster**: describe what you want to build and Lovable handles the code.
- **Stay in sync**: every change made in Lovable is committed straight to this repository.
- **Full ownership**: this code is yours. Push to `main` on GitHub and your changes sync back into Lovable, ready for your next prompt.

## Development

Prefer working locally? You need Node.js and npm — [install with nvm](https://github.com/nvm-sh/nvm#installing-and-updating).

```sh
git clone <this-repository-url>
cd <repository-name>
npm i
npm run dev
```
