import { useState } from "react";
import type { Mode, Prediction, Settings, SignState } from "../../lib/contract";
import type { Camera } from "../../hooks/useCamera";
import { useNow } from "../../hooks/useNow";
import { entryTier, milliseconds, pct, secondsSince, signed } from "../../lib/format";
import type { ModelCatalog } from "../../hooks/useModelCatalog";
import { GearIcon, ResetIcon } from "../Icons";
import { BufferRule } from "./BufferRule";
import { HandOverlay } from "./HandOverlay";

interface FullscreenStageProps {
  camera: Camera;
  settings: Settings;
  catalog: ModelCatalog;
  state: SignState;
  prediction: Prediction;
  buffer: number;
  hands: number;
  landmarks?: number[][][];
  isLiveBackend: boolean;
  backendDown: boolean;
  bundleReady: boolean;
  modelMissing: string | null;
  onModeChange: (mode: Mode) => void;
  onUpdateSetting: <K extends keyof Settings>(key: K, value: Settings[K]) => void;
  onReset: () => void;
  onExitFullscreen: () => void;
  onOpenSettings: () => void;
}

const MODES: Array<{ value: Mode; label: string }> = [
  { value: "frame", label: "Frame" },
  { value: "keypoint", label: "Keypoint" },
  { value: "fusion", label: "Fusion" },
];

export function FullscreenStage({
  camera,
  settings,
  catalog,
  state,
  prediction,
  buffer,
  hands,
  landmarks,
  isLiveBackend,
  backendDown,
  bundleReady,
  modelMissing,
  onModeChange,
  onUpdateSetting,
  onReset,
  onExitFullscreen,
  onOpenSettings,
}: FullscreenStageProps) {
  const [showGuide, setShowGuide] = useState(true);
  const now = useNow(500);
  const sign = prediction.sign;
  const disabled = state === "disabled";
  const missingBundleOrModel = !disabled && (!bundleReady || Boolean(modelMissing));
  const waiting = state === "waiting" && !missingBundleOrModel;
  const settled = state === "stable";
  const ragu = sign !== null && sign.margin < 0.15;

  const word =
    disabled || missingBundleOrModel
      ? "—"
      : waiting
        ? "menunggu bukti"
        : sign?.label ?? "menunggu bukti";
  const tier = entryTier(word);
  const showReading = sign !== null && !waiting && !disabled && !missingBundleOrModel;
  const age = secondsSince(prediction.ts, now).toFixed(1).replace(".", ",");

  const showRealOverlay = camera.active && isLiveBackend && landmarks && landmarks.length > 0;
  const showMockOverlay = camera.active && !isLiveBackend && !camera.starting;

  const statusNote = disabled
    ? "Kamera belum aktif."
    : !bundleReady
      ? "deploy_bundle tidak ditemukan."
      : modelMissing
        ? "Model belum dimuat. Periksa deploy_bundle."
        : hands === 0
          ? "Tangan belum terdeteksi."
          : buffer < 16
            ? `Buffer ${buffer}/16 frame.`
            : state === "stale"
              ? `Data terakhir ${age} dtk lalu.`
              : null;

  return (
    <section className="fs-stage" aria-label="Mode kamera layar penuh">
      <video
        ref={camera.videoRef}
        className={`fs-stage__video${settings.mirror ? " is-mirrored" : ""}`}
        muted
        playsInline
        autoPlay
        aria-label="Pratinjau kamera layar penuh"
      />

      {showRealOverlay ? (
        <HandOverlay hands={hands} landmarks={landmarks} mirror={settings.mirror} />
      ) : showMockOverlay ? (
        <HandOverlay hands={hands} />
      ) : null}

      <div className="fs-stage__hud">
        {/* Top row: compact controls left & right */}
        <div className="fs-stage__top">
          <div className="fs-cluster fs-cluster--col">
            <div className="fs-cluster">
              <div className="fs-mode-switch" role="group" aria-label="Mode prediksi">
                {MODES.map((m) => (
                  <button
                    key={m.value}
                    type="button"
                    aria-pressed={settings.mode === m.value}
                    onClick={() => onModeChange(m.value)}
                  >
                    {m.label}
                  </button>
                ))}
              </div>

              {settings.mode === "frame" ? (
                <select
                  aria-label="Algoritma frame"
                  className="fs-select"
                  value={settings.frameModel}
                  onChange={(event) => onUpdateSetting("frameModel", event.target.value)}
                >
                  {catalog.frame.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              ) : settings.mode === "keypoint" ? (
                <select
                  aria-label="Algoritma keypoint"
                  className="fs-select"
                  value={settings.keypointModel}
                  onChange={(event) => onUpdateSetting("keypointModel", event.target.value)}
                >
                  {catalog.keypoint.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              ) : null}

              {camera.active ? (
                <button type="button" className="fs-btn" onClick={camera.stop}>
                  Hentikan
                </button>
              ) : (
                <button
                  type="button"
                  className="fs-btn fs-btn--accent"
                  onClick={camera.start}
                  disabled={camera.starting}
                >
                  {camera.starting ? "Menyiapkan…" : "Mulai kamera"}
                </button>
              )}

              <button type="button" className="fs-btn" onClick={onReset} disabled={!camera.active}>
                <ResetIcon />
                Reset
              </button>

              <button
                type="button"
                className="fs-btn"
                onClick={() => setShowGuide((v) => !v)}
                aria-pressed={showGuide}
              >
                {showGuide ? "Tutup Panel" : "Buka Panel"}
              </button>
            </div>

            {showGuide ? (
              <div className="fs-side-panel">
                <span className="fs-side-panel__title">Pembacaan Lain</span>
                {showReading && prediction.alternatives.length > 0 ? (
                  <div className="fs-alts">
                    {prediction.alternatives.slice(0, 3).map((alt, i) => (
                      <div className="fs-alt" key={alt.label}>
                        <span className="num fs-alt__rank">{i + 1}</span>
                        <span className="fs-alt__label">{alt.label}</span>
                        <span className="num fs-alt__val">{pct(alt.p)}</span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <span className="fs-side-panel__empty">Belum ada pembacaan</span>
                )}
              </div>
            ) : null}
          </div>

          <div className="fs-cluster fs-cluster--col fs-cluster--end">
            <div className="fs-cluster">
              {backendDown && isLiveBackend ? (
                <span className="fs-pill fs-pill--warn">
                  <span className="dot dot--live" aria-hidden="true" />
                  Backend mati
                </span>
              ) : null}

              <span className="fs-pill">
                <span
                  className={
                    state === "stale"
                      ? "dot dot--annotate"
                      : camera.active
                        ? "dot dot--live"
                        : "dot dot--muted"
                  }
                />
                {camera.active ? (state === "stale" ? "tertahan" : "live") : "siaga"}
              </span>

              <button type="button" className="fs-btn" onClick={onExitFullscreen}>
                Mode default
              </button>

              <button
                type="button"
                className="fs-icon-btn"
                aria-label="Pengaturan"
                onClick={onOpenSettings}
              >
                <GearIcon />
              </button>
            </div>

            {showGuide ? (
              <div className="fs-side-panel fs-side-panel--right">
                <span className="fs-side-panel__title">Alat Ukur</span>
                <div className="fs-metrics-mini num">
                  <div>
                    <span>Tangan</span>
                    <strong>{hands}</strong>
                  </div>
                  <div>
                    <span>Buffer</span>
                    <strong>{buffer}/16</strong>
                  </div>
                  <div>
                    <span>Total</span>
                    <strong>{milliseconds(prediction.latency.total)}</strong>
                  </div>
                  <div>
                    <span>FPS</span>
                    <strong>{Math.round(prediction.input.fps)}</strong>
                  </div>
                </div>
              </div>
            ) : null}
          </div>
        </div>

        {/* Bottom row: centered prediction + subtle corner info */}
        <div className="fs-stage__bottom">
          <div className="fs-bottom-left">
            <select
              aria-label="Pilih kamera"
              className="fs-select"
              value={camera.deviceId}
              onChange={(event) => camera.selectDevice(event.target.value)}
            >
              <option value="">Kamera default</option>
              {camera.devices.map((device, index) => (
                <option key={device.deviceId || `fs-cam-${index}`} value={device.deviceId}>
                  {device.label || `Kamera ${index + 1}`}
                </option>
              ))}
            </select>
          </div>

          <div className="fs-center-entry" data-state={state}>
            <p
              className={`fs-center-entry__word${waiting || disabled || missingBundleOrModel ? " is-waiting" : ""}${state === "tentative" ? " is-tentative" : ""}${settled ? " is-settled" : ""}${state === "stale" ? " is-stale" : ""}`}
              data-len={tier}
            >
              {word}
            </p>

            {settled || state === "stale" ? (
              <div className="fs-center-entry__mark" aria-hidden="true" />
            ) : null}

            {showReading && sign ? (
              <div className="fs-center-entry__meta">
                <div className="fs-conf">
                  <div className="fs-conf__bar">
                    <span
                      className={ragu ? "is-ragu" : undefined}
                      style={{ width: `${Math.round(sign.confidence * 100)}%` }}
                    />
                  </div>
                  <span className="fs-conf__val num">{pct(sign.confidence)}</span>
                </div>
                <div className="fs-center-entry__sub num">
                  <span>selisih {signed(sign.margin)}</span>
                  {ragu ? <span className="fs-ragu">ragu</span> : null}
                  {statusNote ? <span>· {statusNote}</span> : null}
                </div>
              </div>
            ) : statusNote ? (
              <p className="fs-center-entry__note">{statusNote}</p>
            ) : null}

            <div className="fs-center-entry__buffer">
              <BufferRule buffer={buffer} />
            </div>
          </div>

          <div className="fs-bottom-right num">
            <span>
              {settings.mode === "frame"
                ? settings.frameModel
                : settings.mode === "keypoint"
                  ? settings.keypointModel
                  : `${settings.frameModel} + ${settings.keypointModel}`}
            </span>
            {!isLiveBackend ? <span className="fs-tag">data demo</span> : null}
          </div>
        </div>
      </div>
    </section>
  );
}
