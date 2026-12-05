import type { FeatureCollection, PointFeature, ReportRow, Stats, WardRow } from "./types";

async function getJson<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return (await r.json()) as T;
}

export const api = {
  potholes: (url: string) => getJson<FeatureCollection<PointFeature>>(url),
  coverage: (bbox: string) => getJson<GeoJSON.FeatureCollection>(`/api/coverage?bbox=${bbox}`),
  stats: () => getJson<Stats>("/api/stats"),
  wards: () => getJson<WardRow[]>("/api/wards"),
  reports: () => getJson<ReportRow[]>("/api/reports"),
  async requestReport(ward: string, apiKey: string): Promise<void> {
    const r = await fetch("/api/reports", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-API-Key": apiKey },
      body: JSON.stringify({ ward }),
    });
    if (!r.ok) throw new Error(r.status === 401 ? "Invalid API key" : `Failed: ${r.status}`);
  },
};
