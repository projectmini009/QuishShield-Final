import { useEffect, useRef, useState } from "react";
import {
  EngineNotConnectedError,
  scanQrImage,
  scanUrl,
  validateImage,
  validateUrl,
  normalizeUrl,
  MAX_FILE_MB,
} from "@/lib/scanApi";
import type { ResultState } from "./ResultsPanel";

type Mode = "url" | "qr";

export function ScannerPanel({ onState }: { onState: (s: ResultState) => void }) {
  const [mode, setMode] = useState<Mode>("url");
  const [url, setUrl] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  // Off by default: the URL is only sent to the provider after explicit opt-in.


  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview);
    };
  }, [preview]);

  const pick = (f: File | undefined) => {
    if (!f) return;

    const err = validateImage(f);

    if (err) {
      setError(err);
      return;
    }

    setError(null);
    setFile(f);
    setPreview(URL.createObjectURL(f));
  };

  const run = async (target: string, fn: () => Promise<import("@/lib/scanApi").ScanResult>) => {
    setBusy(true);
    onState({ kind: "loading" });

    try {
      onState({ kind: "result", result: await fn() });
    } catch (e) {
      if (e instanceof EngineNotConnectedError) {
        onState({
          kind: "notConnected",
          message: e.message,
          target,
        });
      } else {
        onState({
          kind: "error",
          message:
            e instanceof Error && e.message
              ? e.message
              : "Something went wrong while analysing this link. Please try again.",
        });
      }
    } finally {
      setBusy(false);
    }
  };


  const submit = (e: React.FormEvent) => {
    e.preventDefault();

    if (mode === "url") {
      const err = validateUrl(url);
      setError(err);

      if (!err) {
        const normalizedUrl = normalizeUrl(url);
        run(normalizedUrl, () => scanUrl(normalizedUrl));
      }
    } else {
      if (!file) {
        setError("Please choose a QR code image first.");
        return;
      }

      setError(null);
      run(file.name, () => scanQrImage(file));
    }
  };

  const tab = (m: Mode, label: string) => (
    <button
      type="button"
      role="tab"
      aria-selected={mode === m}
      onClick={() => {
        setMode(m);
        setError(null);
      }}
      className={`flex-1 rounded-md px-4 py-2 text-sm font-medium transition-colors ${
        mode === m
          ? "bg-primary text-primary-foreground"
          : "text-muted-foreground hover:text-foreground"
      }`}
    >
      {label}
    </button>
  );

  return (
    <form onSubmit={submit} noValidate className="rounded-xl border bg-card p-5 shadow-glow sm:p-6">
      <div role="tablist" className="flex gap-1 rounded-lg bg-secondary p-1">
        {tab("url", "Enter URL")}
        {tab("qr", "Upload QR Image")}
      </div>

      <div className="mt-5">
        {mode === "url" ? (
          <div>
            <label htmlFor="url" className="text-sm font-medium">
              URL to analyze
            </label>

            <input
              id="url"
              type="text"
              inputMode="url"
              autoComplete="off"
              spellCheck={false}
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              placeholder="https://example.com/login"
              aria-invalid={!!error}
              aria-describedby="scan-error"
              className="mt-2 w-full rounded-lg border bg-background px-4 py-3 font-mono text-sm outline-none focus:ring-2 focus:ring-ring"
            />

            <p className="mt-2 text-xs text-muted-foreground">
              The URL is never opened or visited by this page.
            </p>
          </div>
        ) : (
          <div>
            <div
              role="button"
              tabIndex={0}
              onClick={() => inputRef.current?.click()}
              onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && inputRef.current?.click()}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                pick(e.dataTransfer.files[0]);
              }}
              className={`flex min-h-48 cursor-pointer flex-col items-center justify-center gap-3 rounded-lg border-2 border-dashed p-6 text-center transition-colors ${
                dragging ? "border-primary bg-primary/10" : "hover:border-primary/60"
              }`}
            >
              {preview ? (
                <img src={preview} alt="Selected QR code preview" className="max-h-48 rounded-md" />
              ) : (
                <>
                  <p className="text-sm font-medium">
                    Drag & drop a QR image here, or click to browse
                  </p>
                  <p className="text-xs text-muted-foreground">
                    PNG, JPG, or WebP · up to {MAX_FILE_MB} MB
                  </p>
                </>
              )}

              {file && <p className="font-mono text-xs text-muted-foreground">{file.name}</p>}
            </div>

            <input
              ref={inputRef}
              type="file"
              accept=".png,.jpg,.jpeg,.webp,image/png,image/jpeg,image/webp"
              className="hidden"
              onChange={(e) => {
                pick(e.target.files?.[0]);
                e.target.value = "";
              }}
            />

            {file && (
              <button
                type="button"
                onClick={() => {
                  setFile(null);
                  setPreview(null);
                }}
                className="mt-2 text-xs text-muted-foreground underline hover:text-foreground"
              >
                Remove image
              </button>
            )}
          </div>
        )}
      </div>


      {error && (
        <p id="scan-error" role="alert" className="mt-3 text-sm text-destructive">
          {error}
        </p>
      )}

      <button
        type="submit"
        disabled={busy}
        className="mt-5 w-full rounded-lg bg-primary px-4 py-3 font-semibold text-primary-foreground transition-opacity hover:opacity-90 disabled:opacity-50"
      >
        {busy ? "Scanning..." : "Scan for Threats"}
      </button>
    </form>
  );
}
