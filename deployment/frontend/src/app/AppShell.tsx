import type { MouseEvent, ReactNode } from "react";
import type { CameraView, Settings } from "../lib/contract";
import type { ModelCatalog } from "../hooks/useModelCatalog";
import { GearIcon } from "../components/Icons";
import { FoldPicker } from "../components/instrument/FoldPicker";
import { ModelBadge } from "../components/instrument/ModelBadge";
import { StatusDot } from "../components/instrument/StatusDot";
import type { StatusTone } from "../components/instrument/StatusDot";
import type { Route } from "./routes";

interface AppShellProps {
  route: Route;
  cameraView: CameraView;
  onToggleCameraView: () => void;
  settings: Settings;
  statusTone: StatusTone;
  statusLabel: string;
  catalog: ModelCatalog;
  onOpenSettings: (event: MouseEvent<HTMLButtonElement>) => void;
  children: ReactNode;
}

export function AppShell({
  route,
  cameraView,
  onToggleCameraView,
  settings,
  statusTone,
  statusLabel,
  catalog,
  onOpenSettings,
  children,
}: AppShellProps) {
  return (
    <>
      <a
        className="skip"
        href="#main"
        onClick={(event) => {
          event.preventDefault();
          const main = document.getElementById("main");
          main?.focus();
          main?.scrollIntoView({ block: "start" });
        }}
      >
        Lewati ke konten
      </a>

      <header className="masthead">
        <div className="masthead__inner">
          <div className="masthead__brand">
            <a className="wordmark" href="#/" aria-label="BISINDO, ke realtime">
              BISINDO<span>.</span>
            </a>
          </div>

          <nav className="masthead__nav" aria-label="Navigasi utama">
            <a
              href="#/"
              className={`masthead__link${route === "realtime" ? " is-active" : ""}`}
              aria-current={route === "realtime" ? "page" : undefined}
            >
              Realtime
            </a>
            <a
              href="#/isyarat"
              className={`masthead__link${route === "isyarat" ? " is-active" : ""}`}
              aria-current={route === "isyarat" ? "page" : undefined}
            >
              Daftar Isyarat
            </a>
            <a
              href="#/model"
              className={`masthead__link${route === "model" ? " is-active" : ""}`}
              aria-current={route === "model" ? "page" : undefined}
            >
              Evaluasi Model
            </a>
            <a
              href="#/metodologi"
              className={`masthead__link${route === "metodologi" ? " is-active" : ""}`}
              aria-current={route === "metodologi" ? "page" : undefined}
            >
              Metodologi
            </a>
          </nav>

          <div className="masthead__meta">
            <FoldPicker catalog={catalog} />

            {route === "realtime" ? (
              <StatusDot tone={statusTone}>{statusLabel}</StatusDot>
            ) : null}

            <ModelBadge settings={settings} />

            {route === "realtime" ? (
              <button
                type="button"
                className="btn btn--compact"
                onClick={onToggleCameraView}
                aria-pressed={cameraView === "fullscreen"}
              >
                {cameraView === "fullscreen" ? "Mode default" : "Layar penuh"}
              </button>
            ) : null}

            {route === "realtime" ? (
              <button
                type="button"
                className="icon-btn"
                aria-label="Pengaturan"
                onClick={onOpenSettings}
              >
                <GearIcon />
              </button>
            ) : null}
          </div>
        </div>
      </header>

      <main id="main" className="shell" tabIndex={-1}>
        {children}
      </main>
    </>
  );
}
