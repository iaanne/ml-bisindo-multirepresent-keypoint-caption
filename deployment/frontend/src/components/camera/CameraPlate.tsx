import type { Mode, Prediction, Settings, SignState } from "../../lib/contract";
import type { Camera } from "../../hooks/useCamera";
import type { ModelCatalog } from "../../hooks/useModelCatalog";
import { HandOverlay } from "./HandOverlay";
import { BufferRule } from "./BufferRule";
import { ResetIcon } from "../Icons";

interface CameraPlateProps {
  camera: Camera;
  settings: Settings;
  catalog: ModelCatalog;
  onModeChange: (mode: Mode) => void;
  onUpdateSetting: <K extends keyof Settings>(key: K, value: Settings[K]) => void;
  state: SignState;
  buffer: number;
  hands: number;
  landmarks?: number[][][];
  inputMeta: Prediction["input"];
  isLiveBackend: boolean;
  backendDown: boolean;
  onReset: () => void;
}

export function CameraPlate({
  camera,
  settings,
  catalog,
  onModeChange,
  onUpdateSetting,
  state,
  buffer,
  hands,
  landmarks,
  inputMeta,
  isLiveBackend,
  backendDown,
  onReset,
}: CameraPlateProps) {
  const frameModels = catalog.frame;
  const keypointModels = catalog.keypoint;
  const fusionFrame = catalog.fusionFrame ?? frameModels[0];
  const fusionKeypoint = catalog.fusionKeypoint ?? keypointModels[0];
  const { mirror, mode, frameModel, keypointModel } = settings;
  const combinedValue =
    mode === "frame"
      ? `frame:${frameModel}`
      : mode === "keypoint"
        ? `keypoint:${keypointModel}`
        : "fusion:best";

  const handleModelChoice = (value: string) => {
    const [nextMode, nextAlg] = value.split(":");
    if (nextMode === "frame" && nextAlg) {
      onUpdateSetting("frameModel", nextAlg);
      onModeChange("frame");
    } else if (nextMode === "keypoint" && nextAlg) {
      onUpdateSetting("keypointModel", nextAlg);
      onModeChange("keypoint");
    } else {
      onModeChange("fusion");
    }
  };
  const plateLabel = !camera.active
    ? "siaga"
    : state === "stale"
      ? "tertahan"
      : !isLiveBackend
        ? "simulasi"
        : "kamera";

  const centered = !camera.active || camera.starting || hands === 0;
  const showRealOverlay = camera.active && isLiveBackend && landmarks && landmarks.length > 0;
  const showMockOverlay = camera.active && !isLiveBackend && !camera.starting;

  const captionLeft = isLiveBackend
    ? backendDown
      ? "backend tidak terhubung"
      : hands > 0
        ? `landmark 21 × ${hands}`
        : "menunggu deteksi tangan"
    : "landmark 21 × 2";

  return (
    <section className="camera" aria-labelledby="camera-plate-title">
      <h2 id="camera-plate-title" className="sr-only">
        Pratinjau kamera
      </h2>

      <div className="plate">
        <video
          ref={camera.videoRef}
          className={`plate__video${mirror ? " is-mirrored" : ""}`}
          muted
          playsInline
          autoPlay
          aria-label="Pratinjau kamera"
        />

        {showRealOverlay ? (
          <HandOverlay hands={hands} landmarks={landmarks} mirror={mirror} />
        ) : showMockOverlay ? (
          <HandOverlay hands={hands} />
        ) : null}

        {camera.active ? (
          <div className="plate__guides" aria-hidden="true">
            <span />
            <span />
            <span />
            <span />
          </div>
        ) : null}

        {centered ? (
          <div className="plate__center">
            {!camera.active ? (
              <>
                <strong>Kamera belum aktif.</strong>
                <span>Tekan Mulai kamera untuk mengirim frame ke model.</span>
              </>
            ) : camera.starting ? (
              <>
                <strong>Menyiapkan kamera…</strong>
                <span>Izinkan akses kamera di browser.</span>
              </>
            ) : camera.error && !camera.hasStream ? (
              <>
                <strong>Kamera tidak tersedia.</strong>
                <span role="status">{camera.error}</span>
              </>
            ) : (
              <>
                <strong>Tangan belum terdeteksi.</strong>
                <span>Pastikan kedua tangan masuk bingkai.</span>
              </>
            )}
          </div>
        ) : null}

        <div className="plate__label">
          <span
            className={
              state === "stale"
                ? "dot dot--annotate"
                : camera.active
                  ? "dot dot--live"
                  : "dot dot--muted"
            }
          />
          {plateLabel}
        </div>

        {camera.active ? (
          <div className="plate__caption" aria-hidden="true">
            <span>{captionLeft}</span>
            <span>{mirror ? "pratinjau mirror" : "pratinjau tegak"} · payload tidak mirror</span>
          </div>
        ) : null}
      </div>

      <BufferRule buffer={buffer} />

      <div className="camera__meta">
        {camera.active ? (
          <>
            <span className="num">{hands} tangan</span>
            <span className="camera__meta-sep" aria-hidden="true">
              ·
            </span>
            <span className="num">{inputMeta.size}</span>
            <span className="camera__meta-sep" aria-hidden="true">
              ·
            </span>
            <span className="num">{Math.round(inputMeta.fps)} fps</span>
            <span className="camera__meta-sep" aria-hidden="true">
              ·
            </span>
            <span>{mirror ? "mirror" : "tegak"}</span>
            {!isLiveBackend ? <span className="camera__tag">data demo</span> : null}
          </>
        ) : (
          <>
            <span>kamera siaga</span>
            {!isLiveBackend ? <span className="camera__tag">data demo</span> : null}
          </>
        )}
      </div>

      <div className="camera__controls">
        {camera.active ? (
          <button type="button" className="btn" onClick={camera.stop}>
            Hentikan kamera
          </button>
        ) : (
          <button
            type="button"
            className="btn btn--solid"
            onClick={camera.start}
            disabled={camera.starting}
          >
            {camera.starting ? "Menyiapkan…" : "Mulai kamera"}
          </button>
        )}

        <button type="button" className="btn" onClick={onReset} disabled={!camera.active}>
          <ResetIcon />
          Reset buffer
        </button>

        <label className="sr-only" htmlFor="cam-mode-algo">
          Mode dan algoritma model
        </label>
        <select
          id="cam-mode-algo"
          className="camera__select camera__select--model"
          value={combinedValue}
          onChange={(event) => handleModelChoice(event.target.value)}
        >
          <optgroup label="Frame">
            {frameModels.map((m) => (
              <option key={`frame:${m}`} value={`frame:${m}`}>
                Frame · {m}
              </option>
            ))}
          </optgroup>
          <optgroup label="Keypoint">
            {keypointModels.map((m) => (
              <option key={`keypoint:${m}`} value={`keypoint:${m}`}>
                Keypoint · {m}
              </option>
            ))}
          </optgroup>
          <optgroup label="Fusion (2 Terbaik)">
            <option value="fusion:best">
              Fusion · {fusionFrame ?? "—"} + {fusionKeypoint ?? "—"}
            </option>
          </optgroup>
        </select>

        <label className="sr-only" htmlFor="camera-device">
          Pilih kamera
        </label>
        <select
          id="camera-device"
          className="camera__select"
          value={camera.deviceId}
          onChange={(event) => camera.selectDevice(event.target.value)}
        >
          <option value="">Kamera default</option>
          {camera.devices.map((device, index) => (
            <option key={device.deviceId || `camera-${index}`} value={device.deviceId}>
              {device.label || `Kamera ${index + 1}`}
            </option>
          ))}
        </select>
      </div>

      {camera.error && !centered ? (
        <p className="camera__error" role="status">
          <span className="dot dot--live" aria-hidden="true" />
          {camera.error}
        </p>
      ) : null}
    </section>
  );
}
