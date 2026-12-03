import { useCallback, useMemo, useState } from "react";
import type { Mode, Settings, StableEvent, TranscriptRow } from "../lib/contract";
import { filenameStamp } from "../lib/format";

let rowCounter = 0;
const nextId = () => `row-${++rowCounter}`;

const DEFAULT_SETTINGS: Settings = {
  mode: "fusion",
  frameModel: "CNN_BiLSTM",
  keypointModel: "STARK",
  debounce: 3,
  thresholdEnabled: false,
  threshold: 0.55,
  tts: false,
  mirror: true,
  theme: "paper",
};

export interface SessionStats {
  signs: number;
  ragu: number;
}

function lastRunHasSign(rows: TranscriptRow[]): boolean {
  for (let index = rows.length - 1; index >= 0; index -= 1) {
    const row = rows[index];
    if (row.kind === "sep") return false;
    if (row.kind === "sign") return true;
  }
  return false;
}

export function useSession() {
  const [settings, setSettings] = useState<Settings>(DEFAULT_SETTINGS);
  const [rows, setRows] = useState<TranscriptRow[]>([]);
  const [startedAt, setStartedAt] = useState<number | null>(null);

  const update = useCallback(<K extends keyof Settings>(key: K, value: Settings[K]) => {
    setSettings((current) => {
      const next: Settings = { ...current };
      next[key] = value;
      return next;
    });
  }, []);

  const record = useCallback((event: StableEvent) => {
    const started = Date.now();
    const id = nextId();
    setStartedAt((current) => current ?? started);
    setRows((current) => {
      const last = current[current.length - 1];
      if (last?.kind === "sign" && last.label === event.label && last.mode === event.mode) {
        return [
          ...current.slice(0, -1),
          {
            ...last,
            count: last.count + 1,
            confidence: event.confidence,
            margin: event.margin,
          },
        ];
      }
      return [...current, { kind: "sign", id, count: 1, ...event }];
    });
  }, []);

  const changeMode = useCallback((mode: Mode) => {
    const id = nextId();
    setSettings((current) => (current.mode === mode ? current : { ...current, mode }));
    setRows((current) => {
      if (!lastRunHasSign(current)) return current;
      return [...current, { kind: "sep", id, mode }];
    });
  }, []);

  const clear = useCallback(() => {
    setRows([]);
    setStartedAt(null);
  }, []);

  const exportCsv = useCallback(() => {
    const lines = [
      "waktu,isyarat,jumlah,confidence,mode,model_frame,model_keypoint",
      ...rows.flatMap((row) => {
        if (row.kind !== "sign") return [];
        const time = new Date(row.ts).toISOString();
        return [
          [
            time,
            `"${row.label.replace(/"/g, '""')}"`,
            row.count,
            row.confidence.toFixed(4),
            row.mode,
            row.frameModel,
            row.keypointModel,
          ].join(","),
        ];
      }),
    ];

    const blob = new Blob([`\uFEFF${lines.join("\n")}`], {
      type: "text/csv;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `bisindo-sesi-${filenameStamp()}.csv`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }, [rows]);

  const stats = useMemo<SessionStats>(() => {
    let signs = 0;
    let ragu = 0;
    for (const row of rows) {
      if (row.kind !== "sign") continue;
      signs += row.count;
      if (row.margin < 0.15) ragu += row.count;
    }
    return { signs, ragu };
  }, [rows]);

  return {
    settings,
    update,
    rows,
    stats,
    startedAt,
    record,
    changeMode,
    clear,
    exportCsv,
  };
}

export type Session = ReturnType<typeof useSession>;
