export function Logo({ className = "h-8 w-8" }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden="true">
      <path
        d="M16 2 4 7v8c0 7.5 5.1 13.4 12 15 6.9-1.6 12-7.5 12-15V7L16 2Z"
        className="fill-primary/15 stroke-primary"
        strokeWidth="1.8"
      />
      <rect x="10" y="10" width="5" height="5" rx="1" className="fill-primary" />
      <rect x="17" y="10" width="5" height="5" rx="1" className="fill-primary/70" />
      <rect x="10" y="17" width="5" height="5" rx="1" className="fill-primary/70" />
      <path
        d="m17.5 19.5 1.8 1.8 3.2-3.6"
        className="stroke-primary"
        strokeWidth="1.8"
        fill="none"
        strokeLinecap="round"
      />
    </svg>
  );
}
