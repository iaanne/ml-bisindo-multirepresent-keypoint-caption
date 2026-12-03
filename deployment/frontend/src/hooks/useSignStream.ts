import { useCallback, useEffect, useRef, useState } from "react";
import type { RefObject } from "react";
import type { Prediction, Settings, SignState, StableEvent } from "../lib/contract";
import { actAt, makePrediction, readingFor } from "../lib/mock";

const TICK_MS = 166; // 6 Hz

interface Options {
  active: boolean;
  hasStream: boolean;
  videoRef: RefObject<HTMLVideoElement>;
  demoMode: boolean;
  settings: Settings;
  onStable: (event: StableEvent) => void;
}

export interface SignStream {
  prediction: Prediction;
  state: SignState;
  buffer: number;
  hands: number;
  landmarks: number[][][] | undefined;
  stale: boolean;
  isLiveBackend: boolean;
  backendDown: boolean;
  bundleReady: boolean;
  modelMissing: string | null;
  stall: (ms?: number) => void;
  reset: () => void;
}

function idlePrediction(settings: Settings, state: SignState): Prediction {
  return makePrediction({
    tick: 0,
    mode: settings.mode,
    frameModel: settings.frameModel,
    keypointModel: settings.keypointModel,
    state,
    act: null,
    buffer: 0,
    hands: 0,
  });
}

function wsUrl(): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/predict`;
}

export function useSignStream({
  active,
  hasStream,
  videoRef,
  demoMode,
  settings,
  onStable,
}: Options): SignStream {
  const settingsRef = useRef(settings);
  settingsRef.current = settings;
  const stableRef = useRef(onStable);
  stableRef.current = onStable;
  const activeRef = useRef(active);
  activeRef.current = active;

  const isLiveBackend = hasStream && !demoMode;

  const tickRef = useRef(0);
  const stallRef = useRef(0);
  const debounceRef = useRef({ label: "", hands: -1, count: 0, signaled: false });
  const recentHandsRef = useRef<number[]>([]);

  const wsRef = useRef<WebSocket | null>(null);
  const inFlightRef = useRef(false);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastLiveStableRef = useRef<string>("");

  const [prediction, setPrediction] = useState<Prediction>(() =>
    idlePrediction(settings, "disabled"),
  );
  const [stallUntil, setStallUntil] = useState(0);
  const [now, setNow] = useState(() => Date.now());
  const [backendDown, setBackendDown] = useState(false);
  const [bundleReady, setBundleReady] = useState(true);
  const [modelMissing, setModelMissing] = useState<string | null>(null);

  // Cek kesehatan backend sekali saat mount & saat mode kamera berubah.
  useEffect(() => {
    let cancelled = false;
    fetch("/api/health")
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error("HTTP " + res.status))))
      .then((data) => {
        if (cancelled) return;
        setBackendDown(false);
        setBundleReady(Boolean(data.bundle_ready));
      })
      .catch(() => {
        if (cancelled) return;
        setBackendDown(true);
      });
    return () => {
      cancelled = true;
    };
  }, [active, isLiveBackend]);

  // Mode simulasi (fallback kamera atau demoMode aktif).
  const emitMock = useCallback((tick: number) => {
    const current = settingsRef.current;
    const act = actAt(tick);
    const buffer = Math.min(16, tick);
    const debounce = debounceRef.current;

    recentHandsRef.current.push(act.hands);
    if (recentHandsRef.current.length > 4) recentHandsRef.current.shift();
    const recentHands = recentHandsRef.current.some((count) => count > 0);

    const reading = readingFor(act, current.mode);
    const thresholdOk =
      !current.thresholdEnabled || !act.label || reading.confidence >= current.threshold;
    const gate = buffer >= 16 && recentHands && act.label !== null;

    if (act.hands !== debounce.hands) {
      debounce.hands = act.hands;
      debounce.count = 0;
      debounce.signaled = false;
    }

    if (!act.label) {
      debounce.label = "";
      debounce.count = 0;
      debounce.signaled = false;
    } else if (act.label === debounce.label) {
      if (gate && thresholdOk) debounce.count += 1;
    } else {
      debounce.label = act.label;
      debounce.count = gate && thresholdOk ? 1 : 0;
      debounce.signaled = false;
    }

    const stableNow = gate && thresholdOk && debounce.count >= current.debounce;
    const state: SignState = !gate ? "waiting" : stableNow ? "stable" : "tentative";

    if (stableNow && !debounce.signaled && act.label) {
      debounce.signaled = true;
      stableRef.current({
        label: act.label,
        confidence: reading.confidence,
        margin: reading.margin,
        mode: current.mode,
        ts: new Date().toISOString(),
        frameModel: current.frameModel,
        keypointModel: current.keypointModel,
      });
    }

    setPrediction(
      makePrediction({
        tick,
        mode: current.mode,
        frameModel: current.frameModel,
        keypointModel: current.keypointModel,
        state,
        act,
        buffer,
        hands: act.hands,
      }),
    );
  }, []);

  const reset = useCallback(() => {
    tickRef.current = 0;
    stallRef.current = 0;
    setStallUntil(0);
    recentHandsRef.current = [];
    debounceRef.current = { label: "", hands: -1, count: 0, signaled: false };
    lastLiveStableRef.current = "";
    inFlightRef.current = false;
    setModelMissing(null);
    setNow(Date.now());
    setPrediction(idlePrediction(settingsRef.current, activeRef.current ? "waiting" : "disabled"));
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: "reset" }));
    }
  }, []);

  useEffect(() => {
    tickRef.current = 0;
    stallRef.current = 0;
    setStallUntil(0);
    recentHandsRef.current = [];
    debounceRef.current = { label: "", hands: -1, count: 0, signaled: false };
    lastLiveStableRef.current = "";
    inFlightRef.current = false;
    setModelMissing(null);
    setPrediction(idlePrediction(settingsRef.current, active ? "waiting" : "disabled"));
  }, [active, isLiveBackend]);

  useEffect(() => {
    tickRef.current = 0;
    stallRef.current = 0;
    setStallUntil(0);
    recentHandsRef.current = [];
    debounceRef.current = { label: "", hands: -1, count: 0, signaled: false };
    lastLiveStableRef.current = "";
    setNow(Date.now());
    setPrediction(idlePrediction(settingsRef.current, activeRef.current ? "waiting" : "disabled"));
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: "reset" }));
    }
  }, [settings.mode]);

  // WebSocket live backend saat kamera asli aktif & tidak dalam demoMode.
  useEffect(() => {
    if (!active || !isLiveBackend) {
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
      return;
    }

    const ws = new WebSocket(wsUrl());
    wsRef.current = ws;
    inFlightRef.current = false;

    ws.onopen = () => {
      setBackendDown(false);
    };

    ws.onmessage = (event) => {
      inFlightRef.current = false;
      try {
        const data = JSON.parse(event.data);
        if (data?.type === "reset_ok") return;
        const pred = data as Prediction;
        setPrediction(pred);
        setBundleReady(pred.system.bundle_ready ?? true);
        setModelMissing(pred.system.model_missing ?? null);
        setBackendDown(pred.system.backend === "down");

        if (pred.state === "stable" && pred.sign) {
          if (lastLiveStableRef.current !== pred.sign.label) {
            lastLiveStableRef.current = pred.sign.label;
            stableRef.current({
              label: pred.sign.label,
              confidence: pred.sign.confidence,
              margin: pred.sign.margin,
              mode: pred.mode,
              ts: pred.ts,
              frameModel: pred.models.frame,
              keypointModel: pred.models.keypoint,
            });
          }
        } else if (pred.state === "waiting") {
          lastLiveStableRef.current = "";
        }
      } catch {
        /* abaikan payload rusak */
      }
    };

    ws.onerror = () => {
      inFlightRef.current = false;
      setBackendDown(true);
    };

    ws.onclose = () => {
      inFlightRef.current = false;
      if (wsRef.current === ws) {
        wsRef.current = null;
      }
    };

    return () => {
      ws.close();
      if (wsRef.current === ws) wsRef.current = null;
    };
  }, [active, isLiveBackend]);

  // Loop 6 Hz: kirim frame non-mirror ke WS (jika live) atau jalankan mock.
  useEffect(() => {
    if (!active) return;
    const timer = window.setInterval(() => {
      if (Date.now() < stallRef.current) return;

      if (isLiveBackend) {
        const ws = wsRef.current;
        const video = videoRef.current;
        if (!ws || ws.readyState !== WebSocket.OPEN) return;
        if (inFlightRef.current) return;
        if (!video || video.readyState < 2 || video.videoWidth === 0) return;

        if (!canvasRef.current) {
          canvasRef.current = document.createElement("canvas");
        }
        const canvas = canvasRef.current;
        const targetW = 480;
        const targetH = Math.round((video.videoHeight / video.videoWidth) * targetW) || 360;
        if (canvas.width !== targetW || canvas.height !== targetH) {
          canvas.width = targetW;
          canvas.height = targetH;
        }
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        // Payload tidak pernah di-mirror (design.md 4.1).
        ctx.drawImage(video, 0, 0, targetW, targetH);
        const frame = canvas.toDataURL("image/jpeg", 0.72);

        const cur = settingsRef.current;
        inFlightRef.current = true;
        ws.send(
          JSON.stringify({
            frame,
            mode: cur.mode,
            frameModel: cur.frameModel,
            keypointModel: cur.keypointModel,
            debounce: cur.debounce,
            thresholdEnabled: cur.thresholdEnabled,
            threshold: cur.threshold,
          }),
        );
      } else {
        tickRef.current += 1;
        emitMock(tickRef.current);
      }
    }, TICK_MS);

    return () => window.clearInterval(timer);
  }, [active, isLiveBackend, videoRef, emitMock]);

  useEffect(() => {
    if (!active) return;
    const timer = window.setInterval(() => setNow(Date.now()), 500);
    return () => window.clearInterval(timer);
  }, [active]);

  useEffect(() => {
    if (!stallUntil) return;
    if (now >= stallUntil) {
      stallRef.current = 0;
      setStallUntil(0);
    }
  }, [now, stallUntil]);

  const stall = useCallback((ms = 3600) => {
    const until = Date.now() + ms;
    stallRef.current = until;
    debounceRef.current.count = 0;
    debounceRef.current.signaled = false;
    setNow(Date.now());
    setStallUntil(until);
  }, []);

  const stale =
    active &&
    (prediction.state === "stable" || prediction.state === "tentative") &&
    prediction.sign !== null &&
    now - new Date(prediction.ts).getTime() > 2000;

  const state: SignState = !active ? "disabled" : stale ? "stale" : prediction.state;

  return {
    prediction,
    state,
    buffer: prediction.input.buffer,
    hands: prediction.input.hands,
    landmarks: prediction.landmarks,
    stale,
    isLiveBackend,
    backendDown,
    bundleReady,
    modelMissing,
    stall,
    reset,
  };
}
