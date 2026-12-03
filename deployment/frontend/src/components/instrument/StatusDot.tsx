import type { ReactNode } from "react";

export type StatusTone = "live" | "annotate" | "muted";

interface StatusDotProps {
  tone: StatusTone;
  children: ReactNode;
}

export function StatusDot({ tone, children }: StatusDotProps) {
  return (
    <span className="status">
      <span className={`dot dot--${tone}`} aria-hidden="true" />
      {children}
    </span>
  );
}
