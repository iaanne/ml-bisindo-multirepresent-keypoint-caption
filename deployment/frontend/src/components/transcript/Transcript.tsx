import { useEffect, useMemo, useState } from "react";
import type { Session } from "../../hooks/useSession";
import { useNow } from "../../hooks/useNow";
import { minutesLabel } from "../../lib/format";
import { TranscriptRow } from "./TranscriptRow";

interface TranscriptProps {
  session: Session;
}

const PAGE_SIZE = 5;

export function Transcript({ session }: TranscriptProps) {
  const now = useNow(1000);
  const [confirming, setConfirming] = useState(false);
  const [page, setPage] = useState(1);
  const { rows, stats } = session;

  // Tampilkan urutan terbaru di halaman 1 supaya tidak perlu scroll ke bawah.
  const orderedRows = useMemo(() => [...rows].reverse(), [rows]);
  const totalPages = Math.max(1, Math.ceil(orderedRows.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const visibleRows = orderedRows.slice((safePage - 1) * PAGE_SIZE, safePage * PAGE_SIZE);

  useEffect(() => {
    if (stats.signs === 0) {
      setConfirming(false);
      setPage(1);
    }
  }, [stats.signs]);

  useEffect(() => {
    if (page > totalPages) setPage(totalPages);
  }, [page, totalPages]);

  return (
    <section aria-labelledby="transcript-heading">
      <div className="section-head">
        <h2 className="section-title" id="transcript-heading">
          TRANSKRIP
          <span className="section-count num">{stats.signs}</span>
        </h2>

        {totalPages > 1 ? (
          <div className="transcript__pager" aria-label="Halaman transkrip">
            <button
              type="button"
              className="btn-text"
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              disabled={safePage <= 1}
              aria-label="Halaman sebelumnya"
            >
              ‹
            </button>
            <span className="num">
              {safePage} / {totalPages}
            </span>
            <button
              type="button"
              className="btn-text"
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              disabled={safePage >= totalPages}
              aria-label="Halaman berikutnya"
            >
              ›
            </button>
          </div>
        ) : null}
      </div>

      {stats.signs === 0 ? (
        <div className="transcript__empty">
          <p>Belum ada isyarat stabil.</p>
          <p className="entry__pending">Pembacaan sementara tidak dicatat.</p>
        </div>
      ) : (
        <ul className="transcript__list">
          {visibleRows.map((row) =>
            row.kind === "sep" ? (
              <li className="t-sep" key={row.id}>
                mode: {row.mode}
              </li>
            ) : (
              <TranscriptRow key={row.id} row={row} />
            ),
          )}
        </ul>
      )}

      <div className="transcript__foot">
        <span>
          {stats.signs} isyarat · {stats.ragu} ragu · sesi{" "}
          {minutesLabel(session.startedAt, now)}
        </span>

        {confirming ? (
          <div className="confirm" role="status">
            <span>
              Hapus <strong>{stats.signs} isyarat</strong>?
            </span>
            <button
              type="button"
              className="btn-text"
              onClick={() => {
                session.clear();
                setConfirming(false);
              }}
            >
              Ya
            </button>
            <button type="button" className="btn-text" onClick={() => setConfirming(false)}>
              Batal
            </button>
          </div>
        ) : (
          <div className="transcript__actions">
            <button
              type="button"
              className="btn-text"
              onClick={() => setConfirming(true)}
              disabled={stats.signs === 0}
            >
              Bersihkan
            </button>
            <button
              type="button"
              className="btn-text"
              onClick={session.exportCsv}
              disabled={stats.signs === 0}
            >
              Ekspor CSV
            </button>
          </div>
        )}
      </div>
    </section>
  );
}
