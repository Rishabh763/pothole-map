export type Severity = "low" | "medium" | "high";
export type Status = "open" | "likely_repaired" | "repaired" | "false_positive";

export interface PotholeProps {
  id: number;
  cls: string;
  severity: Severity;
  severity_score: number;
  status: Status;
  max_conf: number;
  width_m: number | null;
  area_m2: number | null;
  n_observations: number;
  n_drives: number;
  road_name: string | null;
  ward: string | null;
  first_seen: string | null;
  last_seen: string | null;
  photo_url: string | null;
  context_url: string | null;
}

export interface PointFeature {
  type: "Feature";
  id: number;
  geometry: { type: "Point"; coordinates: [number, number] };
  properties: PotholeProps;
}

export interface FeatureCollection<F> {
  type: "FeatureCollection";
  features: F[];
}

export interface Stats {
  potholes_total: number;
  by_status: Record<string, number>;
  open_by_severity: Record<string, number>;
  km_surveyed: number;
  drives: number;
}

export interface WardRow {
  ward: string;
  open: number;
  high: number;
  medium: number;
  low: number;
}

export interface ReportRow {
  id: number;
  ward: string;
  status: string;
  n_potholes: number;
  created_at: string;
  pdf_url: string;
  csv_url: string;
}
