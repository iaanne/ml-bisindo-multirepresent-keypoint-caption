import type { Mode, Prediction, SignState } from "../../lib/contract";
import { useNow } from "../../hooks/useNow";
import { ago, clock, entryTier, pct, secondsSince, signed } from "../../lib/format";
import { Alternatives } from "./Alternatives";
import { ConfidenceRule } from "./ConfidenceRule";

interface CurrentEntryProps {
  state: SignState;
  prediction: Prediction;
  hands: number;
  buffer: number;
  bundleReady?: boolean;
  modelMissing?: string | null;
}

const MODE_LABEL: Record<Mode, string> = {
  frame: "frame",
  keypoint: "keypoint",
  fusion: "fusion",
};

export function CurrentEntry({
  state,
  prediction,
  hands,
  buffer,
  bundleReady = true,
  modelMissing = null,
}: CurrentEntryProps) {
  const now = useNow(500);
  const sign = prediction.sign;
  const disabled = state === "disabled";
  const missingBundleOrModel = !disabled && (!bundleReady || Boolean(modelMissing));
  const waiting = state === "waiting" && !missingBundleOrModel;
  const settled = state === "stable";
  const ragu = sign !== null && sign.margin < 0.15;
  const word = disabled || missingBundleOrModel
    ? "—"
    : waiting
      ? "menunggu bukti"
      : sign?.label ?? "menunggu bukti";
  const tier = entryTier(word);
  const showReading = sign !== null && !waiting && !disabled && !missingBundleOrModel;
  const age = secondsSince(prediction.ts, now).toFixed(1).replace(".", ",");

  const classes = ["entry__word"];
  if (waiting || disabled || missingBundleOrModel) classes.push("entry__word--waiting");
  if (state === "tentative") classes.push("entry__word--tentative");
  if (settled) classes.push("entry__word--setting");
  if (state === "stale") classes.push("entry__word--stale");

  const pending = disabled
    ? "Kamera belum aktif."
    : !bundleReady
      ? "deploy_bundle tidak ditemukan."
      : modelMissing
        ? "Model belum dimuat. Periksa deploy_bundle."
        : buffer < 16
          ? `Buffer ${buffer}/16 frame. Tahan isyarat sebentar.`
          : "Menunggu bukti dari buffer.";

  const parts = prediction.parts;

  return (
    <section className="entry" data-state={state} aria-labelledby="entry-heading">
      <span className="sr-only" aria-live="polite">
        {settled && sign ? `Isyarat stabil: ${sign.label}` : ""}
      </span>

      <div className="section-head">
        <h2 className="section-title" id="entry-heading">
          ISYARAT
        </h2>
        <span className="micro">{MODE_LABEL[prediction.mode]}</span>
      </div>

      <p className={classes.join(" ")} data-len={tier}>
        {word}
      </p>

      {settled || state === "stale" ? (
        <div className="entry__mark" aria-hidden="true" />
      ) : null}

      {showReading && sign ? (
        <>
          <ConfidenceRule value={sign.confidence} ragu={ragu} />
          <div className="entry__stats">
            <span>
              selisih <span className="num">{signed(sign.margin)}</span>
            </span>
            <span className="entry__time num">
              {clock(prediction.ts)} · {ago(prediction.ts, now)}
            </span>
          </div>
          {ragu ? (
            <p className="entry__note">
              <span className="ragu">ragu</span> Pembacaan ragu, selisih di bawah 0,15.
            </p>
          ) : null}
          {state === "tentative" ? (
            <p className="entry__note">
              Membaca… label sama berturut-turut sebelum stabil.
            </p>
          ) : null}
        </>
      ) : (
        <p className="entry__pending">{pending}</p>
      )}

      {waiting && hands === 0 ? (
        <p className="entry__note">Tangan belum terdeteksi.</p>
      ) : null}

      {!disabled && hands === 1 ? (
        <p className="entry__note">
          Satu tangan terdeteksi. Beberapa isyarat memerlukan dua tangan.
        </p>
      ) : null}

      {state === "stale" ? (
        <p className="entry__note">terakhir {age} dtk lalu.</p>
      ) : null}

      {showReading ? <Alternatives alternatives={prediction.alternatives} /> : null}

      {showReading && prediction.mode === "fusion" && parts.frame && parts.keypoint ? (
        <div className="fusion">
          <div className="fusion__row">
            <span className="fusion__name">fusi 50 : 50</span>
            <span className="num">bobot frame / keypoint</span>
          </div>
          <div className="fusion__row">
            <span className="fusion__name">
              frame · {prediction.models.frame}
            </span>
            <span className="num">{pct(parts.frame.p)}</span>
          </div>
          <div className="fusion__row">
            <span className="fusion__name">
              keypoint · {prediction.models.keypoint}
            </span>
            <span className="num">{pct(parts.keypoint.p)}</span>
          </div>
        </div>
      ) : null}
    </section>
  );
}
