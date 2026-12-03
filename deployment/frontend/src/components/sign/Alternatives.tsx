import type { Alternative } from "../../lib/contract";
import { pct } from "../../lib/format";

interface AlternativesProps {
  alternatives: Alternative[];
}

export function Alternatives({ alternatives }: AlternativesProps) {
  const others = alternatives.slice(1, 3);

  return (
    <div className="alts">
      <div className="section-head">
        <h3 className="section-title">PEMBACAAN LAIN</h3>
        <span className="micro">top 3</span>
      </div>

      {others.length === 0 ? (
        <p className="entry__pending">Belum ada pembanding.</p>
      ) : (
        others.map((alternative, index) => (
          <div className="alt" key={alternative.label}>
            <span className="alt__rank num" aria-hidden="true">
              {index + 1}
            </span>
            <div className="alt__body">
              <span className="alt__label">{alternative.label}</span>
              <div className="alt__bar" aria-hidden="true">
                <span style={{ width: `${Math.max(1, alternative.p * 100)}%` }} />
              </div>
            </div>
            <span className="alt__p">{pct(alternative.p)}</span>
          </div>
        ))
      )}
    </div>
  );
}
