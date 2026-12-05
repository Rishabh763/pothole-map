import type { PotholeProps, Severity, Stats, Status } from "./types";

export const MUMBAI_CENTER: [number, number] = [19.076, 72.8777];
export const POWAI_CENTER: [number, number] = [19.1250, 72.9100];

export const CLASS_NAMES: Record<string, string> = {
  D40: "Pothole",
  D20: "Alligator cracking",
  D10: "Transverse crack",
  D00: "Longitudinal crack",
};

// Colour-blind-safe-ish ordering: severity is also encoded by marker radius.
const SEVERITY_COLORS: Record<Severity, string> = { high: "#c0392b", medium: "#e67e22", low: "#f1c40f" };

export function severityColor(sev: Severity, status: Status = "open"): string {
  if (status !== "open") return "#7f8c8d";
  return SEVERITY_COLORS[sev] ?? "#7f8c8d";
}

export function severityRadius(sev: Severity): number {
  return sev === "high" ? 9 : sev === "medium" ? 7 : 5;
}

export interface Filters {
  statuses: Status[];
  severities: Severity[];
  ward?: string;
}

export function potholeQuery(f: Filters, bbox?: [number, number, number, number]): string {
  const p = new URLSearchParams();
  f.statuses.forEach((s) => p.append("status", s));
  f.severities.forEach((s) => p.append("severity", s));
  if (f.ward) p.set("ward", f.ward);
  if (bbox) p.set("bbox", bbox.map((v) => v.toFixed(6)).join(","));
  return `/api/potholes?${p.toString()}`;
}

export function mapsUrl(lat: number, lon: number): string {
  return `https://www.google.com/maps?q=${lat.toFixed(6)},${lon.toFixed(6)}`;
}

export function describe(p: PotholeProps): string {
  const size = p.width_m ? `, ~${p.width_m.toFixed(1)} m wide` : "";
  return `${CLASS_NAMES[p.cls] ?? p.cls}${size}`;
}

export function proofLine(s: Stats): string {
  const open = s.by_status["open"] ?? 0;
  return `Mapped ${open} open defect${open === 1 ? "" : "s"} across ${s.km_surveyed.toFixed(1)} km of Mumbai roads`;
}

export function formatDate(iso: string | null): string {
  if (!iso) return "–";
  return new Date(iso).toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric" });
}
