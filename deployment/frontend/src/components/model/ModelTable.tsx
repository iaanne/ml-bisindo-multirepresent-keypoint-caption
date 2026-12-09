import { useEffect, useState } from "react";
import type { ModelEvalRow, ModelsResponse } from "../../lib/contract";
import { pct } from "../../lib/format";
import { MODEL_SPECS } from "../../lib/mock";
import { BackIcon } from "../Icons";

function Missing() {
  return (
    <>
      <span aria-hidden="true">—</span>
      <span className="sr-only">belum ada</span>
    </>
  );
}

const FALLBACK_ROWS: ModelEvalRow[] = MODEL_SPECS.map((spec) => ({
  name: spec.name,
  kind: spec.kind,
  arch: spec.arch,
  available: false,
  params: null,
  macro_f1: null,
  accuracy: null,
  median_latency_ms: null,
  fold: 0,
  test_subject: "ian",
}));

function formatParams(params: number | null): string {
  if (params === null || Number.isNaN(params)) return "—";
  if (params >= 1_000_000) {
    return `${(params / 1_000_000).toFixed(2).replace(".", ",")} jt`;
  }
  return `${Math.round(params / 1_000)} rb`;
}

export function ModelTable({ fold }: { fold: number }) {
  const [data, setData] = useState<ModelsResponse | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetch(`/api/models?fold=${fold}`)
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error("HTTP " + res.status))))
      .then((json: ModelsResponse) => {
        if (!cancelled) setData(json);
      })
      .catch(() => {
        if (!cancelled) setData(null);
      });
    return () => {
      cancelled = true;
    };
  }, [fold]);

  const rows = data?.models ?? FALLBACK_ROWS;
  const shownFold = data?.fold ?? fold;
  const testSubject = data?.test_subject ?? "ian";

  return (
    <div className="page">
      <div className="page__head">
        <a className="back" href="#/">
          <BackIcon />
          Kembali ke realtime
        </a>
        <h1 className="page__title">Perbandingan model</h1>
        <p className="page__note">
          Tabel ini diisi dari ekspor evaluasi offline (Section 15) atau dari{" "}
          <code>deploy_meta.json</code> bila ekspor terpisah tidak ada. Sel yang metriknya memang
          tidak tersedia ditulis <strong>—</strong>. Tidak ada angka contoh, dan browser tidak
          menghitung ulang metrik atau memuat <code>.pth</code>.
        </p>
        <p className="page__meta">
          6 arsitektur · 3 frame · 3 keypoint · fold {shownFold} · subjek uji {testSubject}
        </p>
      </div>

      <div className="table-wrap">
        <table className="model-table">
          <caption className="sr-only">
            Perbandingan arsitektur frame dan keypoint beserta ketersediaan checkpoint.
          </caption>
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Status</th>
              <th scope="col" className="col-num">
                Parameter
              </th>
              <th scope="col" className="col-num">
                Macro-F1
              </th>
              <th scope="col" className="col-num">
                Akurasi
              </th>
              <th scope="col" className="col-num">
                Median latency
              </th>
              <th scope="col" className="col-num">
                Fold
              </th>
              <th scope="col">Subjek uji</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((model) => (
              <tr key={model.name}>
                <td>
                  <div className="model-cell">
                    <span className="model-name">{model.name}</span>
                    <span className="model-kind">
                      {model.kind} · {model.arch}
                    </span>
                  </div>
                </td>
                <td>
                  <span className="table-status">
                    <span
                      className={model.available ? "dot dot--live" : "dot dot--muted"}
                      aria-hidden="true"
                    />
                    {model.available ? "tersedia" : "menunggu"}
                  </span>
                </td>
                <td className="col-num num">
                  {model.params !== null ? formatParams(model.params) : <Missing />}
                </td>
                <td className="col-num num">
                  {model.macro_f1 !== null ? pct(model.macro_f1) : <Missing />}
                </td>
                <td className="col-num num">
                  {model.accuracy !== null ? pct(model.accuracy) : <Missing />}
                </td>
                <td className="col-num num">
                  {model.median_latency_ms !== null
                    ? `${Math.round(model.median_latency_ms)} ms`
                    : <Missing />}
                </td>
                <td className="col-num num">{model.fold}</td>
                <td>{model.test_subject}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <p className="model-page__foot">
        Sumber angka: JSON evaluasi Section 15 (macro-F1, accuracy, confusion matrix,
        latency per model). Status tersedia baru diisi setelah <code>deploy_bundle</code>{" "}
        berisi checkpoint yang sesuai.
      </p>
    </div>
  );
}
