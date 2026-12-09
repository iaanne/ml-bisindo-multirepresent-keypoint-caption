import type { Prediction } from "../../lib/contract";
import { milliseconds } from "../../lib/format";

interface InstrumentStripProps {
  prediction: Prediction;
  /** Fold aktif dari backend, dipakai saat stream belum pernah mengirim data. */
  fold?: number;
  subject?: string | null;
}

const STAGES = [
  { key: "preprocess", label: "preprocess" },
  { key: "inference", label: "inference" },
  { key: "fusion", label: "fusion" },
  { key: "total", label: "total" },
] as const;

export function InstrumentStrip({ prediction, fold, subject }: InstrumentStripProps) {
  const { latency, system } = prediction;
  const foldLabel = system.fold ?? fold ?? 0;
  const subjectLabel = system.test_subject ?? subject ?? "—";

  return (
    <section aria-labelledby="instrument-heading">
      <div className="section-head">
        <h2 className="section-title" id="instrument-heading">
          ALAT UKUR
        </h2>
        <span className="micro">latency</span>
      </div>

      <div className="metrics">
        {STAGES.map((stage) => (
          <div className="metric" key={stage.key}>
            <p className="metric__label">{stage.label}</p>
            <p
              className={
                stage.key === "total"
                  ? "metric__value metric__value--total num"
                  : "metric__value num"
              }
            >
              {milliseconds(latency[stage.key])}
            </p>
          </div>
        ))}
      </div>

      <div className="instrument__meta">
        <span>
          p50 {milliseconds(latency.p50)} · p95 {milliseconds(latency.p95)}
        </span>
        <span>
          {system.device} · {system.models_loaded} model · fold {foldLabel}
        </span>
        <span>subjek uji {subjectLabel}</span>
      </div>

      <p className="instrument__note">
        Total adalah waktu dinding dari frame diterima sampai prediksi dikirim, bukan
        jumlah tahap.
      </p>
    </section>
  );
}
