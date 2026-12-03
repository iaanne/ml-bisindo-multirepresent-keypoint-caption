import type { SignRow } from "../../lib/contract";
import { clock, pct } from "../../lib/format";

interface TranscriptRowProps {
  row: SignRow;
}

export function TranscriptRow({ row }: TranscriptRowProps) {
  const ragu = row.margin < 0.15;

  return (
    <li className="t-row">
      <span className="t-time num">{clock(row.ts)}</span>
      <span className="t-label">
        {row.label}
        {row.count > 1 ? <span className="t-count num">×{row.count}</span> : null}
        {ragu ? <span className="t-ragu">ragu</span> : null}
      </span>
      <span className="t-p num">{pct(row.confidence)}</span>
    </li>
  );
}
