import { useEffect, useState } from "react";
import { AppShell } from "./app/AppShell";
import { useRoute } from "./app/routes";
import type { CameraView, Mode } from "./lib/contract";
import { useCamera } from "./hooks/useCamera";
import { useSession } from "./hooks/useSession";
import { useSignStream } from "./hooks/useSignStream";
import { useModelCatalog } from "./hooks/useModelCatalog";
import { CameraPlate } from "./components/camera/CameraPlate";
import { FullscreenStage } from "./components/camera/FullscreenStage";
import { CurrentEntry } from "./components/sign/CurrentEntry";
import { SignDirectoryPage } from "./components/sign/SignDirectoryPage";
import { Transcript } from "./components/transcript/Transcript";
import { InstrumentStrip } from "./components/instrument/InstrumentStrip";
import { ModelTable } from "./components/model/ModelTable";
import { MethodologyPage } from "./components/model/MethodologyPage";
import { SettingsPopover } from "./components/settings/SettingsPopover";
import type { StatusTone } from "./components/instrument/StatusDot";

function speak(label: string) {
  if (!("speechSynthesis" in window)) return;
  const utterance = new SpeechSynthesisUtterance(label);
  utterance.lang = "id-ID";
  utterance.rate = 0.9;
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(utterance);
}

export default function App() {
  const route = useRoute();
  const session = useSession();
  const camera = useCamera();
  const catalog = useModelCatalog();
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [demoMode, setDemoMode] = useState(false);
  const [cameraView, setCameraView] = useState<CameraView>("default");

  const stream = useSignStream({
    active: camera.active,
    hasStream: camera.hasStream,
    videoRef: camera.videoRef,
    demoMode,
    settings: session.settings,
    onStable: (event) => {
      session.record(event);
      if (session.settings.tts) speak(event.label);
    },
  });

  const changeMode = (mode: Mode) => {
    if (mode === session.settings.mode) return;
    session.changeMode(mode);
    if (mode === "fusion") {
      // Pasangan fusi mengikuti fold aktif, karena model terbaik bisa beda per subjek.
      const { fusionFrame, fusionKeypoint } = catalog;
      if (fusionFrame) session.update("frameModel", fusionFrame);
      if (fusionKeypoint) session.update("keypointModel", fusionKeypoint);
    }
    stream.reset();
  };

  useEffect(() => {
    document.documentElement.dataset.theme = session.settings.theme;
  }, [session.settings.theme]);

  // Ganti fold berarti ganti bobot model: buffer lama tidak relevan lagi.
  useEffect(() => {
    stream.reset();
  }, [catalog.fold, stream.reset]);

  // Saat fold berganti, fusion ikut pasangan terbaik fold itu.
  useEffect(() => {
    if (!catalog.ready || session.settings.mode !== "fusion") return;
    if (catalog.fusionFrame && catalog.fusionFrame !== session.settings.frameModel) {
      session.update("frameModel", catalog.fusionFrame);
    }
    if (catalog.fusionKeypoint && catalog.fusionKeypoint !== session.settings.keypointModel) {
      session.update("keypointModel", catalog.fusionKeypoint);
    }
  }, [
    catalog.ready,
    catalog.fusionFrame,
    catalog.fusionKeypoint,
    session.settings.mode,
    session.settings.frameModel,
    session.settings.keypointModel,
    session.update,
  ]);

  // Kalau model terpilih tidak ada di bundle, pindah ke model terpasang pertama.
  useEffect(() => {
    if (!catalog.ready) return;
    const { frameModel, keypointModel } = session.settings;
    if (catalog.frame.length && !catalog.frame.includes(frameModel)) {
      session.update("frameModel", catalog.frame[0]);
    }
    if (catalog.keypoint.length && !catalog.keypoint.includes(keypointModel)) {
      session.update("keypointModel", catalog.keypoint[0]);
    }
  }, [catalog.ready, catalog.frame, catalog.keypoint, session.settings, session.update]);

  useEffect(() => {
    setSettingsOpen(false);
    setCameraView("default");
    window.scrollTo(0, 0);
  }, [route]);

  // Jangan biarkan kamera dan stream inferensi hidup di rute perbandingan:
  // transkrip tidak boleh bertambah saat panel kamera tidak terlihat.
  useEffect(() => {
    if (route !== "realtime" && camera.active) camera.stop();
  }, [route, camera.active, camera.stop]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        if (settingsOpen) {
          setSettingsOpen(false);
        } else if (cameraView === "fullscreen") {
          setCameraView("default");
        }
        return;
      }
      if (route !== "realtime" || settingsOpen) return;

      const target = event.target as HTMLElement | null;
      const interactive = target?.closest(
        "button, a, input, select, textarea, [contenteditable='true']",
      );
      if (interactive || target?.isContentEditable) return;

      if (event.code === "Space") {
        event.preventDefault();
        if (camera.active) camera.stop();
        else camera.start();
        return;
      }

      const key = event.key.toLowerCase();
      if (key === "r") stream.reset();
      if (key === "m") session.update("mirror", !session.settings.mirror);
      if (key === "t") session.update("tts", !session.settings.tts);
      if (key === "f") setCameraView((v) => (v === "fullscreen" ? "default" : "fullscreen"));
    };

    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [
    route,
    settingsOpen,
    cameraView,
    camera.active,
    camera.start,
    camera.stop,
    session.settings.mirror,
    session.settings.tts,
    session.update,
    stream.reset,
  ]);

  const statusTone: StatusTone =
    camera.active && stream.state !== "stale"
      ? "live"
      : camera.active
        ? "annotate"
        : "muted";
  const statusLabel = camera.active ? (stream.state === "stale" ? "tertahan" : "live") : "siaga";
  const currentLabel =
    stream.state === "waiting" || stream.state === "disabled"
      ? null
      : stream.prediction.sign?.label ?? null;

  const bannerMessage =
    !demoMode && stream.backendDown
      ? "Backend tidak merespons."
      : !demoMode && !stream.bundleReady
        ? "deploy_bundle tidak ditemukan."
        : !demoMode && stream.modelMissing
          ? "Model belum dimuat. Periksa deploy_bundle."
          : null;

  return (
    <>
      <AppShell
        route={route}
        cameraView={cameraView}
        onToggleCameraView={() =>
          setCameraView((v) => (v === "fullscreen" ? "default" : "fullscreen"))
        }
        settings={session.settings}
        statusTone={statusTone}
        statusLabel={statusLabel}
        catalog={catalog}
        onOpenSettings={() => setSettingsOpen(true)}
      >
        {route === "model" ? (
          <ModelTable fold={catalog.fold} />
        ) : route === "isyarat" ? (
          <SignDirectoryPage currentLabel={currentLabel} />
        ) : route === "metodologi" ? (
          <MethodologyPage />
        ) : cameraView === "fullscreen" ? (
          <FullscreenStage
            camera={camera}
            settings={session.settings}
            catalog={catalog}
            state={stream.state}
            prediction={stream.prediction}
            buffer={stream.buffer}
            hands={stream.hands}
            landmarks={stream.landmarks}
            isLiveBackend={stream.isLiveBackend}
            backendDown={stream.backendDown}
            bundleReady={demoMode || stream.bundleReady}
            modelMissing={demoMode ? null : stream.modelMissing}
            onModeChange={changeMode}
            onUpdateSetting={session.update}
            onReset={stream.reset}
            onExitFullscreen={() => setCameraView("default")}
            onOpenSettings={() => setSettingsOpen(true)}
          />
        ) : (
          <>
            {bannerMessage ? (
              <div className="status-banner" role="status">
                <span className="status-banner__text">
                  <span className="dot dot--live" aria-hidden="true" />
                  {bannerMessage}
                </span>
                {stream.backendDown ? (
                  <button
                    type="button"
                    className="btn-text status-banner__action"
                    onClick={() => setDemoMode(true)}
                  >
                    Pakai simulasi demo
                  </button>
                ) : null}
              </div>
            ) : null}

            <div className="sheet">
              <div className="row row--hero">
                <div className="cell cell--left">
                  <CameraPlate
                    camera={camera}
                    settings={session.settings}
                    catalog={catalog}
                    onModeChange={changeMode}
                    onUpdateSetting={session.update}
                    state={stream.state}
                    buffer={stream.buffer}
                    hands={stream.hands}
                    landmarks={stream.landmarks}
                    inputMeta={stream.prediction.input}
                    isLiveBackend={stream.isLiveBackend}
                    backendDown={stream.backendDown}
                    onReset={stream.reset}
                  />
                </div>
                <div className="vrule" aria-hidden="true" />
                <div className="cell cell--right cell--center">
                  <CurrentEntry
                    state={stream.state}
                    prediction={stream.prediction}
                    hands={stream.hands}
                    buffer={stream.buffer}
                    bundleReady={demoMode || stream.bundleReady}
                    modelMissing={demoMode ? null : stream.modelMissing}
                  />
                </div>
              </div>

              <div className="row">
                <div className="cell cell--left">
                  <Transcript session={session} />
                </div>
                <div className="vrule" aria-hidden="true" />
                <div className="cell cell--right">
                  <InstrumentStrip
                    prediction={stream.prediction}
                    fold={catalog.fold}
                    subject={catalog.subject}
                  />
                </div>
              </div>
            </div>

            <footer className="colophon">
              <span>BISINDO · 46 kelas</span>
              <span>
                {stream.isLiveBackend
                  ? "Terhubung ke backend Python lokal. Inference berjalan di server."
                  : "Mode simulasi aktif. Hubungkan backend FastAPI untuk inferensi nyata."}
              </span>
            </footer>
          </>
        )}
      </AppShell>

      <SettingsPopover
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        settings={session.settings}
        onUpdate={session.update}
        onChangeMode={changeMode}
        camera={camera}
        demoMode={demoMode}
        onToggleDemoMode={setDemoMode}
        onStall={() => stream.stall(3600)}
        onResetDemo={stream.reset}
        catalog={catalog}
      />
    </>
  );
}
