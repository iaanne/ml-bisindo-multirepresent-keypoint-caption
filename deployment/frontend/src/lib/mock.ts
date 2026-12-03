import type { Alternative, Mode, PartReading, Prediction, SignState } from "./contract";

export const FRAME_MODELS = ["3DCNN", "CNN_BiLSTM", "VideoSwin"] as const;
export const KEYPOINT_MODELS = ["BiLSTM_CTC", "STARK", "SLGTformer"] as const;

export type FrameModel = (typeof FRAME_MODELS)[number];
export type KeypointModel = (typeof KEYPOINT_MODELS)[number];

export interface ModelSpec {
  name: string;
  kind: "frame" | "keypoint";
  arch: string;
}

export const MODEL_SPECS: ModelSpec[] = [
  { name: "3DCNN", kind: "frame", arch: "3D convolutional" },
  { name: "CNN_BiLSTM", kind: "frame", arch: "CNN + BiLSTM" },
  { name: "VideoSwin", kind: "frame", arch: "Video Swin Transformer" },
  { name: "BiLSTM_CTC", kind: "keypoint", arch: "BiLSTM + CTC" },
  { name: "STARK", kind: "keypoint", arch: "Spatio-temporal transformer" },
  { name: "SLGTformer", kind: "keypoint", arch: "Sign language graph transformer" },
];

export interface Act {
  label: string | null;
  hands: number;
  confidence: number;
  second: string;
  p2: number;
  third: string;
  p3: number;
  ticks: number;
}

/**
 * Skenario demo. Urutannya sengaja memuat kasus nyata:
 * - `E` dengan satu tangan tidak pernah stabil sebelum tangan kedua masuk.
 * - `B` muncul setelah jumlah tangan berubah, jadi debounce harus reset.
 * - `maaf` punya selisih kecil, jadi ditandai ragu walau tetap stabil.
 */
const SCRIPT: Act[] = [
  { label: null, hands: 0, confidence: 0, second: "", p2: 0, third: "", p3: 0, ticks: 6 },
  {
    label: "terimakasih",
    hands: 2,
    confidence: 0.914,
    second: "maaf",
    p2: 0.041,
    third: "tolong",
    p3: 0.02,
    ticks: 20,
  },
  {
    label: "maaf",
    hands: 2,
    confidence: 0.412,
    second: "makan",
    p2: 0.35,
    third: "minum",
    p3: 0.063,
    ticks: 9,
  },
  {
    label: "halo",
    hands: 2,
    confidence: 0.88,
    second: "ya",
    p2: 0.062,
    third: "teman",
    p3: 0.021,
    ticks: 8,
  },
  {
    label: "E",
    hands: 1,
    confidence: 0.78,
    second: "S",
    p2: 0.09,
    third: "A",
    p3: 0.04,
    ticks: 2,
  },
  {
    label: "B",
    hands: 2,
    confidence: 0.84,
    second: "E",
    p2: 0.07,
    third: "D",
    p3: 0.03,
    ticks: 7,
  },
  {
    label: "terimakasih",
    hands: 2,
    confidence: 0.902,
    second: "maaf",
    p2: 0.045,
    third: "tolong",
    p3: 0.018,
    ticks: 7,
  },
  {
    label: "ya",
    hands: 1,
    confidence: 0.795,
    second: "tidak",
    p2: 0.082,
    third: "halo",
    p3: 0.031,
    ticks: 7,
  },
  { label: null, hands: 0, confidence: 0, second: "", p2: 0, third: "", p3: 0, ticks: 2 },
  {
    label: "selamat pagi",
    hands: 2,
    confidence: 0.868,
    second: "selamat siang",
    p2: 0.067,
    third: "selamat sore",
    p3: 0.024,
    ticks: 9,
  },
];

const TOTAL_TICKS = SCRIPT.reduce((total, act) => total + act.ticks, 0);

export function actAt(tick: number): Act {
  const position = ((Math.max(1, tick) - 1) % TOTAL_TICKS + TOTAL_TICKS) % TOTAL_TICKS;
  let cursor = 0;
  for (const act of SCRIPT) {
    cursor += act.ticks;
    if (position < cursor) return act;
  }
  return SCRIPT[SCRIPT.length - 1];
}

export function totalTicks(): number {
  return TOTAL_TICKS;
}

const clamp = (value: number) => Math.min(0.999, Math.max(0.001, value));

export interface Reading {
  confidence: number;
  margin: number;
}

export function readingFor(act: Act, mode: Mode): Reading {
  if (!act.label) return { confidence: 0, margin: 0 };
  const frame = clamp(act.confidence - 0.034);
  const keypoint = clamp(act.confidence + 0.034);
  const confidence = mode === "frame" ? frame : mode === "keypoint" ? keypoint : act.confidence;
  return { confidence, margin: Math.max(0, confidence - act.p2) };
}

export function latencyFor(tick: number, mode: Mode): Prediction["latency"] {
  if (tick <= 0) {
    return { preprocess: null, inference: null, fusion: null, total: null, p50: null, p95: null };
  }
  const preprocess = 17 + (tick % 3);
  const inference = 41 + (tick % 5);
  // Fusi hanya diukur saat mode fusion. Tahap lain ditulis "—", bukan 0 ms.
  const fusion = mode === "fusion" ? 1 : null;
  return {
    preprocess,
    inference,
    fusion,
    total: preprocess + inference + (fusion ?? 0) + 1,
    p50: 58,
    p95: 84,
  };
}

export function makePrediction(options: {
  tick: number;
  mode: Mode;
  frameModel: string;
  keypointModel: string;
  state: SignState;
  act: Act | null;
  buffer: number;
  hands: number;
}): Prediction {
  const { act, mode } = options;
  const weights =
    mode === "frame"
      ? { frame: 1, keypoint: 0 }
      : mode === "keypoint"
        ? { frame: 0, keypoint: 1 }
        : { frame: 0.5, keypoint: 0.5 };

  const base: Prediction = {
    ts: new Date().toISOString(),
    mode,
    state: options.state,
    sign: null,
    alternatives: [],
    parts: {},
    models: {
      frame: options.frameModel,
      keypoint: options.keypointModel,
      weights,
    },
    input: {
      hands: options.hands,
      buffer: options.buffer,
      fps: 29.4,
      size: "1280×720",
    },
    latency: latencyFor(options.tick, mode),
    system: {
      device: "cpu",
      backend: "ok",
      models_loaded: 6,
    },
  };

  if (!act || !act.label) return base;

  const reading = readingFor(act, mode);
  const frameP = clamp(act.confidence - 0.034);
  const keypointP = clamp(act.confidence + 0.034);

  const parts: Prediction["parts"] = {};
  if (mode !== "keypoint") {
    parts.frame = { label: act.label, p: frameP } satisfies PartReading;
  }
  if (mode !== "frame") {
    parts.keypoint = { label: act.label, p: keypointP } satisfies PartReading;
  }

  const alternatives: Alternative[] = [
    { label: act.label, p: reading.confidence },
    { label: act.second, p: act.p2 },
    { label: act.third, p: act.p3 },
  ];

  return {
    ...base,
    sign: {
      label: act.label,
      confidence: reading.confidence,
      margin: reading.margin,
    },
    alternatives,
    parts,
  };
}
