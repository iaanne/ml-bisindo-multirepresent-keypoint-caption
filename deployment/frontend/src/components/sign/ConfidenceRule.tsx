import { pct } from "../../lib/format";

interface ConfidenceRuleProps {
  value: number | null;
  ragu?: boolean;
}

export function ConfidenceRule({ value, ragu = false }: ConfidenceRuleProps) {
  const width = value === null ? 0 : Math.min(1, Math.max(0, value)) * 100;

  return (
    <div className="confidence">
      <div
        className="confidence__bar"
        role="img"
        aria-label={value === null ? "Confidence belum tersedia" : `Confidence ${pct(value)}`}
      >
        <span className={ragu ? "is-ragu" : undefined} style={{ width: `${width}%` }} />
      </div>
      <span className="confidence__value num" aria-hidden="true">
        {pct(value)}
      </span>
    </div>
  );
}
