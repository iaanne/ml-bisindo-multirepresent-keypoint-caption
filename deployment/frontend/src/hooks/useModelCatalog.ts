import { useCallback, useEffect, useState } from "react";

const FALLBACK_FRAME = ["3DCNN", "CNN_BiLSTM", "VideoSwin"];
const FALLBACK_KEYPOINT = ["BiLSTM_CTC", "STARK", "SLGTformer"];

interface ModelRow {
  name: string;
  kind: "frame" | "keypoint";
  available: boolean;
}

export interface FoldInfo {
  fold: number;
  subject: string | null;
  models: string[];
  model_count: number;
  /** false = bobot fold ini belum ada di bundle. */
  available: boolean;
  split_hash?: string | null;
}

export interface ModelCatalog {
  frame: string[];
  keypoint: string[];
  /** true setelah /api/models selesai dibaca (berhasil atau gagal). */
  ready: boolean;
  /** Fold yang tersedia di disk, urut nomor fold. */
  folds: FoldInfo[];
  /** Fold yang sedang dipakai backend. */
  fold: number;
  /** Subjek uji fold aktif (ian, nadhifa, kayla, trisha). */
  subject: string | null;
  /** Pasangan fusi fold aktif, bisa beda tiap subjek. */
  fusionFrame: string | null;
  fusionKeypoint: string | null;
  /** Ganti fold aktif di backend, lalu muat ulang daftar model. */
  selectFold: (fold: number) => Promise<void>;
  switching: boolean;
}

async function readModels(): Promise<Partial<ModelCatalog>> {
  const res = await fetch("/api/models");
  if (!res.ok) throw new Error("HTTP " + res.status);
  const data = await res.json();
  const rows: ModelRow[] = Array.isArray(data?.models) ? data.models : [];
  const frame = rows.filter((m) => m.kind === "frame" && m.available).map((m) => m.name);
  const keypoint = rows.filter((m) => m.kind === "keypoint" && m.available).map((m) => m.name);
  const pair = data?.fusion_pair ?? null;
  return {
    frame: frame.length ? frame : FALLBACK_FRAME,
    keypoint: keypoint.length ? keypoint : FALLBACK_KEYPOINT,
    fold: typeof data?.fold === "number" ? data.fold : 0,
    subject: typeof data?.test_subject === "string" ? data.test_subject : null,
    fusionFrame: typeof pair?.frame === "string" ? pair.frame : null,
    fusionKeypoint: typeof pair?.keypoint === "string" ? pair.keypoint : null,
  };
}

async function readFolds(): Promise<FoldInfo[]> {
  try {
    const res = await fetch("/api/folds");
    if (!res.ok) return [];
    const data = await res.json();
    const folds: FoldInfo[] = Array.isArray(data?.folds) ? data.folds : [];
    return folds;
  } catch {
    return [];
  }
}

/**
 * Ambil daftar model dan fold yang benar-benar ada di bundle dari backend.
 * Kalau backend tak terjangkau, kembalikan daftar statis supaya UI tidak kosong.
 */
export function useModelCatalog(): ModelCatalog {
  const [catalog, setCatalog] = useState<ModelCatalog>({
    frame: FALLBACK_FRAME,
    keypoint: FALLBACK_KEYPOINT,
    ready: false,
    folds: [],
    fold: 0,
    subject: null,
    fusionFrame: null,
    fusionKeypoint: null,
    selectFold: async () => {},
    switching: false,
  });

  useEffect(() => {
    let cancelled = false;
    Promise.all([readModels(), readFolds()])
      .then(([models, folds]) => {
        if (cancelled) return;
        setCatalog((prev) => ({
          ...prev,
          ...models,
          ready: true,
          folds,
        }));
      })
      .catch(() => {
        if (cancelled) return;
        setCatalog((prev) => ({ ...prev, ready: true }));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const selectFold = useCallback(async (fold: number) => {
    setCatalog((prev) => (prev.fold === fold ? prev : { ...prev, switching: true }));
    try {
      const res = await fetch("/api/fold", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fold }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok || data?.ok === false) throw new Error(data?.error || "HTTP " + res.status);
      const models = await readModels();
      setCatalog((prev) => ({ ...prev, ...models, fold, switching: false }));
    } catch {
      const models = await readModels().catch(() => null);
      setCatalog((prev) => ({
        ...prev,
        ...(models ?? {}),
        switching: false,
      }));
    }
  }, []);

  return { ...catalog, selectFold };
}
