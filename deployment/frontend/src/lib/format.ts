export function pct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(digits).replace(".", ",")}%`;
}

export function signed(value: number): string {
  if (!Number.isFinite(value)) return "—";
  const sign = value >= 0 ? "+" : "−";
  return `${sign}${Math.abs(value).toFixed(2).replace(".", ",")}`;
}

export function clock(ts: string | null | undefined): string {
  if (!ts) return "—";
  const date = new Date(ts);
  if (Number.isNaN(date.getTime())) return "—";
  const hh = String(date.getHours()).padStart(2, "0");
  const mm = String(date.getMinutes()).padStart(2, "0");
  const ss = String(date.getSeconds()).padStart(2, "0");
  return `${hh}:${mm}:${ss}`;
}

export function secondsSince(ts: string | null | undefined, now = Date.now()): number {
  if (!ts) return 0;
  const date = new Date(ts).getTime();
  if (Number.isNaN(date)) return 0;
  return Math.max(0, (now - date) / 1000);
}

export function ago(ts: string | null | undefined, now = Date.now()): string {
  if (!ts) return "—";
  return `${secondsSince(ts, now).toFixed(1).replace(".", ",")} dtk lalu`;
}

export function entryTier(label: string): "short" | "mid" | "long" {
  const length = label.length;
  if (length <= 4) return "short";
  if (length <= 9) return "mid";
  return "long";
}

export function minutesLabel(startedAt: number | null, now = Date.now()): string {
  if (!startedAt) return "0 mnt";
  const minutes = Math.floor((now - startedAt) / 60_000);
  if (minutes < 1) return "<1 mnt";
  return `${minutes} mnt`;
}

export function milliseconds(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${Math.round(value)} ms`;
}

export function filenameStamp(date = new Date()): string {
  const yyyy = date.getFullYear();
  const mm = String(date.getMonth() + 1).padStart(2, "0");
  const dd = String(date.getDate()).padStart(2, "0");
  const hh = String(date.getHours()).padStart(2, "0");
  const mi = String(date.getMinutes()).padStart(2, "0");
  return `${yyyy}${mm}${dd}-${hh}${mi}`;
}
