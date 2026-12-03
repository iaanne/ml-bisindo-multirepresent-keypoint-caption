export type Mode = "frame" | "keypoint" | "fusion";

export type SignState = "waiting" | "tentative" | "stable" | "stale" | "disabled";

export type Theme = "paper" | "night";

export type CameraView = "default" | "fullscreen";

export interface Alternative {
  label: string;
  p: number;
}

export interface PartReading {
  label: string;
  p: number;
}

export interface SignReading {
  label: string;
  confidence: number;
  margin: number;
}

export interface Prediction {
  ts: string;
  mode: Mode;
  state: SignState;
  sign: SignReading | null;
  alternatives: Alternative[];
  parts: {
    frame?: PartReading;
    keypoint?: PartReading;
  };
  models: {
    frame: string;
    keypoint: string;
    weights: { frame: number; keypoint: number };
  };
  input: {
    hands: number;
    buffer: number;
    fps: number;
    size: string;
  };
  landmarks?: number[][][];
  latency: {
    preprocess: number | null;
    inference: number | null;
    fusion: number | null;
    total: number | null;
    p50: number | null;
    p95: number | null;
  };
  system: {
    device: string;
    backend: "ok" | "down";
    models_loaded: number;
    bundle_ready?: boolean;
    model_missing?: string | null;
    fold?: number;
    test_subject?: string;
  };
}

export interface ModelEvalRow {
  name: string;
  kind: "frame" | "keypoint";
  arch: string;
  available: boolean;
  params: number | null;
  macro_f1: number | null;
  accuracy: number | null;
  median_latency_ms: number | null;
  fold: number;
  test_subject: string;
}

export interface ModelsResponse {
  bundle_ready: boolean;
  fold: number;
  test_subject: string;
  source: string | null;
  models: ModelEvalRow[];
}

export interface Settings {
  mode: Mode;
  frameModel: string;
  keypointModel: string;
  debounce: number;
  thresholdEnabled: boolean;
  threshold: number;
  tts: boolean;
  mirror: boolean;
  theme: Theme;
}

export interface StableEvent {
  label: string;
  confidence: number;
  margin: number;
  mode: Mode;
  ts: string;
  frameModel: string;
  keypointModel: string;
}

export interface SignRow extends StableEvent {
  kind: "sign";
  id: string;
  count: number;
}

export interface SeparatorRow {
  kind: "sep";
  id: string;
  mode: Mode;
}

export type TranscriptRow = SignRow | SeparatorRow;
