import { useEffect, useRef } from "react";
import type { Camera } from "../../hooks/useCamera";
import type { Mode, Settings } from "../../lib/contract";
import { pct } from "../../lib/format";
import type { ModelCatalog } from "../../hooks/useModelCatalog";
import { CloseIcon } from "../Icons";

interface SettingsPopoverProps {
  open: boolean;
  onClose: () => void;
  settings: Settings;
  onUpdate: <K extends keyof Settings>(key: K, value: Settings[K]) => void;
  onChangeMode: (mode: Mode) => void;
  camera: Camera;
  demoMode: boolean;
  onToggleDemoMode: (value: boolean) => void;
  onStall: () => void;
  onResetDemo: () => void;
  catalog: ModelCatalog;
}

const MODES: Array<{ value: Mode; label: string }> = [
  { value: "frame", label: "Frame" },
  { value: "keypoint", label: "Keypoint" },
  { value: "fusion", label: "Fusion" },
];

export function SettingsPopover({
  open,
  onClose,
  settings,
  onUpdate,
  onChangeMode,
  camera,
  demoMode,
  onToggleDemoMode,
  onStall,
  onResetDemo,
  catalog,
}: SettingsPopoverProps) {
  const panelRef = useRef<HTMLElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const returnFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!open) return;

    const active = document.activeElement;
    returnFocusRef.current =
      active instanceof HTMLElement && active !== document.body ? active : null;

    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    closeRef.current?.focus();

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Tab" || !panelRef.current) return;

      const focusable = Array.from(
        panelRef.current.querySelectorAll<HTMLElement>(
          "button, [href], input, select, textarea, [tabindex]:not([tabindex='-1'])",
        ),
      ).filter((element) => !element.hasAttribute("disabled"));

      if (focusable.length === 0) return;

      const first = focusable[0];
      const last = focusable[focusable.length - 1];

      if (!panelRef.current.contains(document.activeElement)) {
        event.preventDefault();
        first.focus();
        return;
      }

      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };

    document.addEventListener("keydown", onKeyDown);

    return () => {
      document.removeEventListener("keydown", onKeyDown);
      document.body.style.overflow = previousOverflow;

      const target = returnFocusRef.current;
      returnFocusRef.current = null;
      if (target?.isConnected) target.focus();
    };
  }, [open]);

  if (!open) return null;

  return (
    <>
      <button
        type="button"
        className="scrim"
        aria-label="Tutup pengaturan"
        tabIndex={-1}
        onClick={onClose}
      />
      <aside
        ref={panelRef}
        className="popover"
        role="dialog"
        aria-modal="true"
        aria-label="Pengaturan"
      >
        <div className="popover__head">
          <h2>PENGATURAN</h2>
          <button
            ref={closeRef}
            type="button"
            className="icon-btn"
            aria-label="Tutup pengaturan"
            onClick={onClose}
          >
            <CloseIcon />
          </button>
        </div>

        <div className="field">
          <label className="field__label" htmlFor="fold-select">
            Subjek uji (fold)
          </label>
          <select
            id="fold-select"
            value={catalog.fold}
            disabled={catalog.switching || catalog.folds.length === 0}
            onChange={(event) => void catalog.selectFold(Number(event.target.value))}
          >
            {catalog.folds.length === 0 ? (
              <option value={catalog.fold}>{catalog.subject ?? "—"} (fold {catalog.fold})</option>
            ) : (
              catalog.folds.map((item) => (
                <option key={item.fold} value={item.fold} disabled={!item.available}>
                  {item.subject ?? "?"} · fold {item.fold} ·{" "}
                  {item.available ? `${item.model_count} model` : "bobot belum ada"}
                </option>
              ))
            )}
          </select>
          <span className="field__hint">
            Bobot model yang dipakai berasal dari fold itu, yaitu model yang tidak pernah melihat
            peraga tersebut saat latihan. Satu fold hanya tersedia kalau bobotnya ada di bundle.
          </span>
        </div>

        <div className="field">
          <span className="field__label">Mode</span>
          <div className="mode-switch" role="group" aria-label="Mode prediksi">
            {MODES.map((mode) => (
              <button
                key={mode.value}
                type="button"
                aria-pressed={settings.mode === mode.value}
                onClick={() => onChangeMode(mode.value)}
              >
                {mode.label}
              </button>
            ))}
          </div>
        </div>

        {settings.mode === "frame" ? (
          <div className="field">
            <label className="field__label" htmlFor="frame-model">
              Algoritma frame
            </label>
            <select
              id="frame-model"
              value={settings.frameModel}
              onChange={(event) => onUpdate("frameModel", event.target.value)}
            >
              {catalog.frame.map((model) => (
                <option key={model} value={model}>
                  {model}
                </option>
              ))}
            </select>
          </div>
        ) : settings.mode === "keypoint" ? (
          <div className="field">
            <label className="field__label" htmlFor="keypoint-model">
              Algoritma keypoint
            </label>
            <select
              id="keypoint-model"
              value={settings.keypointModel}
              onChange={(event) => onUpdate("keypointModel", event.target.value)}
            >
              {catalog.keypoint.map((model) => (
                <option key={model} value={model}>
                  {model}
                </option>
              ))}
            </select>
          </div>
        ) : (
          <div className="field">
            <span className="field__label">Model Fusion</span>
            <span className="field__hint">
              Gabungan 2 model terbaik di fold ini: {catalog.fusionFrame ?? catalog.frame[0] ?? "—"}{" "}
              (frame) + {catalog.fusionKeypoint ?? catalog.keypoint[0] ?? "—"} (keypoint).
              Pasangannya bisa beda untuk tiap subjek.
            </span>
          </div>
        )}

        <div className="field">
          <div className="field__row">
            <label className="field__label" htmlFor="debounce">
              Debounce
            </label>
            <span className="field__value num">{settings.debounce} pembacaan</span>
          </div>
          <input
            id="debounce"
            type="range"
            min={2}
            max={5}
            step={1}
            value={settings.debounce}
            onChange={(event) => onUpdate("debounce", Number(event.target.value))}
          />
          <span className="field__hint">
            Label sama berturut-turut sebelum stabil. Hitungan direset saat jumlah
            tangan berubah.
          </span>
        </div>

        <div className="field">
          <label className="check" htmlFor="threshold-enabled">
            <input
              id="threshold-enabled"
              type="checkbox"
              checked={settings.thresholdEnabled}
              onChange={(event) => onUpdate("thresholdEnabled", event.target.checked)}
            />
            Aktifkan ambang confidence
          </label>
          <div className="field__row">
            <span className="field__hint">Ambang</span>
            <span className="field__value num">{pct(settings.threshold, 0)}</span>
          </div>
          <input
            type="range"
            min={0.3}
            max={0.9}
            step={0.05}
            value={settings.threshold}
            disabled={!settings.thresholdEnabled}
            aria-label="Ambang confidence"
            onChange={(event) => onUpdate("threshold", Number(event.target.value))}
          />
          <span className="field__hint">
            Di bawah ambang, isyarat tetap sementara walau selisihnya lebar.
          </span>
        </div>

        <div className="field">
          <label className="check" htmlFor="tts-enabled">
            <input
              id="tts-enabled"
              type="checkbox"
              checked={settings.tts}
              onChange={(event) => onUpdate("tts", event.target.checked)}
            />
            Suara saat isyarat stabil
          </label>
          <span className="field__hint">
            Hanya pada transisi stabil, id-ID, rate 0,9. Tidak pernah autoplay.
          </span>
        </div>

        <div className="field">
          <label className="check" htmlFor="mirror-enabled">
            <input
              id="mirror-enabled"
              type="checkbox"
              checked={settings.mirror}
              onChange={(event) => onUpdate("mirror", event.target.checked)}
            />
            Mirror pratinjau
          </label>
          <span className="field__hint">
            Hanya preview. Frame yang dikirim ke model tidak ikut mirror.
          </span>
        </div>

        <div className="field">
          <label className="field__label" htmlFor="settings-camera">
            Kamera
          </label>
          <select
            id="settings-camera"
            value={camera.deviceId}
            onChange={(event) => camera.selectDevice(event.target.value)}
          >
            <option value="">Kamera default</option>
            {camera.devices.map((device, index) => (
              <option key={device.deviceId || `settings-camera-${index}`} value={device.deviceId}>
                {device.label || `Kamera ${index + 1}`}
              </option>
            ))}
          </select>
        </div>

        <div className="field">
          <span className="field__label">Tema</span>
          <div className="theme-switch">
            <button
              type="button"
              aria-pressed={settings.theme === "paper"}
              onClick={() => onUpdate("theme", "paper")}
            >
              Kertas
            </button>
            <button
              type="button"
              aria-pressed={settings.theme === "night"}
              onClick={() => onUpdate("theme", "night")}
            >
              Malam
            </button>
          </div>
        </div>

        <div className="demo-block">
          <span className="field__label">Sumber prediksi</span>
          <label className="check" htmlFor="demo-mode-enabled">
            <input
              id="demo-mode-enabled"
              type="checkbox"
              checked={demoMode}
              onChange={(event) => onToggleDemoMode(event.target.checked)}
            />
            Simulasi demo (tanpa backend)
          </label>
          <div className="demo-block__actions">
            <button type="button" className="btn" onClick={onStall}>
              Tahan stream 3 dtk
            </button>
            <button type="button" className="btn" onClick={onResetDemo}>
              Putar ulang skenario
            </button>
          </div>
          <span className="field__hint">
            Aktifkan simulasi untuk pratinjau skenario tanpa server FastAPI.
          </span>
        </div>
      </aside>
    </>
  );
}
