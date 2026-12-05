import { useCallback, useEffect, useMemo, useState } from "react";
import { CircleMarker, GeoJSON, LayersControl, MapContainer, Popup, TileLayer, useMapEvents } from "react-leaflet";
import type { LatLngBounds } from "leaflet";
import { api } from "./api";
import {
  CLASS_NAMES, describe, formatDate, mapsUrl, potholeQuery, POWAI_CENTER, proofLine, severityColor, severityRadius,
  type Filters,
} from "./lib";
import type { PointFeature, ReportRow, Severity, Stats, Status, WardRow } from "./types";

type BBox = [number, number, number, number];

function toBBox(b: LatLngBounds): BBox {
  return [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()];
}

function BoundsWatcher({ onChange }: { onChange: (b: BBox) => void }) {
  const map = useMapEvents({ moveend: () => onChange(toBBox(map.getBounds())) });
  useEffect(() => onChange(toBBox(map.getBounds())), [map, onChange]);
  return null;
}

const ALL_SEV: Severity[] = ["high", "medium", "low"];
const STATUS_OPTIONS: Status[] = ["open", "likely_repaired", "repaired"];

export default function App() {
  const [bbox, setBbox] = useState<BBox | null>(null);
  const [filters, setFilters] = useState<Filters>({ statuses: ["open", "likely_repaired"], severities: ALL_SEV });
  const [features, setFeatures] = useState<PointFeature[]>([]);
  const [coverage, setCoverage] = useState<GeoJSON.FeatureCollection | null>(null);
  const [stats, setStats] = useState<Stats | null>(null);
  const [wards, setWards] = useState<WardRow[]>([]);
  const [reports, setReports] = useState<ReportRow[]>([]);
  const [apiKey, setApiKey] = useState(() => sessionStorage.getItem("pothole-api-key") ?? "");
  const [msg, setMsg] = useState<string | null>(null);

  const onBounds = useCallback((b: BBox) => setBbox(b), []);

  useEffect(() => {
    if (!bbox) return;
    const ctl = { cancelled: false };
    api.potholes(potholeQuery(filters, bbox)).then((fc) => !ctl.cancelled && setFeatures(fc.features)).catch(console.error);
    api.coverage(bbox.join(",")).then((c) => !ctl.cancelled && setCoverage(c)).catch(console.error);
    return () => {
      ctl.cancelled = true;
    };
  }, [bbox, filters]);

  const refreshSide = useCallback(() => {
    api.stats().then(setStats).catch(console.error);
    api.wards().then(setWards).catch(console.error);
    api.reports().then(setReports).catch(console.error);
  }, []);
  useEffect(refreshSide, [refreshSide]);

  const toggle = <T,>(list: T[], v: T) => (list.includes(v) ? list.filter((x) => x !== v) : [...list, v]);

  const requestReport = async (ward: string) => {
    sessionStorage.setItem("pothole-api-key", apiKey);
    try {
      await api.requestReport(ward, apiKey);
      setMsg(`Report for ${ward} queued; it appears below in a minute.`);
      setTimeout(refreshSide, 5000);
    } catch (e) {
      setMsg(String(e));
    }
  };

  const coverageKey = useMemo(() => JSON.stringify(coverage?.features.map((f) => f.id) ?? []), [coverage]);

  return (
    <div className="layout">
      <aside className="sidebar">
        <h1>pothole-map</h1>
        <p className="muted">Dashcam-surveyed road damage in Mumbai. Faces and number plates are blurred.</p>
        {stats && (
          <section>
            <p className="proof">{proofLine(stats)}</p>
            <p className="muted">
              {stats.drives} drives · {stats.by_status["likely_repaired"] ?? 0} likely repaired
            </p>
          </section>
        )}
        <section>
          <h2>Filters</h2>
          <div className="chips">
            {ALL_SEV.map((s) => (
              <label key={s} className="chip" style={{ borderColor: severityColor(s) }}>
                <input
                  type="checkbox"
                  checked={filters.severities.includes(s)}
                  onChange={() => setFilters({ ...filters, severities: toggle(filters.severities, s) })}
                />
                {s}
              </label>
            ))}
          </div>
          <div className="chips">
            {STATUS_OPTIONS.map((s) => (
              <label key={s} className="chip">
                <input
                  type="checkbox"
                  checked={filters.statuses.includes(s)}
                  onChange={() => setFilters({ ...filters, statuses: toggle(filters.statuses, s) })}
                />
                {s.replace("_", " ")}
              </label>
            ))}
          </div>
          <p className="muted">{features.length} shown in view</p>
        </section>
        <section>
          <h2>Wards</h2>
          <table>
            <thead>
              <tr><th>Ward</th><th>Open</th><th>High</th><th /></tr>
            </thead>
            <tbody>
              {wards.map((w) => (
                <tr key={w.ward}>
                  <td>{w.ward}</td><td>{w.open}</td><td>{w.high}</td>
                  <td><button onClick={() => requestReport(w.ward)} disabled={!apiKey}>Report</button></td>
                </tr>
              ))}
            </tbody>
          </table>
          <input
            className="key"
            type="password"
            placeholder="API key (to generate reports)"
            value={apiKey}
            onChange={(e) => setApiKey(e.target.value)}
          />
          {msg && <p className="muted">{msg}</p>}
        </section>
        <section>
          <h2>Reports</h2>
          <ul className="reports">
            {reports.slice(0, 10).map((r) => (
              <li key={r.id}>
                {r.ward} · {r.n_potholes} · {formatDate(r.created_at)} · <a href={r.pdf_url}>PDF</a> · <a href={r.csv_url}>CSV</a>
              </li>
            ))}
          </ul>
        </section>
      </aside>
      <MapContainer center={POWAI_CENTER} zoom={15} className="map">
        <BoundsWatcher onChange={onBounds} />
        <LayersControl position="topright">
          <LayersControl.BaseLayer checked name="OpenStreetMap">
            <TileLayer
              attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
              url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
              maxZoom={19}
            />
          </LayersControl.BaseLayer>
          <LayersControl.Overlay checked name="Surveyed roads">
            {coverage ? <GeoJSON key={coverageKey} data={coverage} style={{ color: "#2980b9", weight: 3, opacity: 0.5 }} /> : <></>}
          </LayersControl.Overlay>
        </LayersControl>
        {features.map((f) => {
          const [lon, lat] = f.geometry.coordinates;
          const p = f.properties;
          return (
            <CircleMarker
              key={f.id}
              center={[lat, lon]}
              radius={severityRadius(p.severity)}
              pathOptions={{ color: "#222", weight: 1, fillColor: severityColor(p.severity, p.status), fillOpacity: 0.9 }}
            >
              <Popup maxWidth={320}>
                <div className="popup">
                  {p.photo_url && <img src={p.photo_url} alt={`${CLASS_NAMES[p.cls] ?? p.cls} #${p.id}`} />}
                  <strong>#{p.id} {describe(p)}</strong>
                  <div>Severity: {p.severity} ({p.severity_score.toFixed(2)}) · {p.status.replace("_", " ")}</div>
                  <div>{p.road_name ?? "Unknown road"}{p.ward ? ` · ward ${p.ward}` : ""}</div>
                  <div>Seen on {p.n_drives} drive(s), last {formatDate(p.last_seen)}</div>
                  <a href={mapsUrl(lat, lon)} target="_blank" rel="noreferrer">Open in Google Maps</a>
                  {p.context_url && <> · <a href={p.context_url} target="_blank" rel="noreferrer">context photo</a></>}
                </div>
              </Popup>
            </CircleMarker>
          );
        })}
      </MapContainer>
    </div>
  );
}
