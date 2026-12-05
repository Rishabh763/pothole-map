import { describe as d, expect, it } from "vitest";
import { describe, mapsUrl, potholeQuery, proofLine, severityColor, severityRadius } from "./lib";

d("lib", () => {
  it("colours by severity and greys non-open", () => {
    expect(severityColor("high")).toBe("#c0392b");
    expect(severityColor("high", "likely_repaired")).toBe("#7f8c8d");
    expect(severityRadius("high")).toBeGreaterThan(severityRadius("low"));
  });

  it("builds pothole queries", () => {
    const q = potholeQuery({ statuses: ["open"], severities: ["high", "medium"], ward: "S" }, [72.9, 19.1, 72.95, 19.15]);
    expect(q).toBe("/api/potholes?status=open&severity=high&severity=medium&ward=S&bbox=72.900000%2C19.100000%2C72.950000%2C19.150000");
  });

  it("formats links and text", () => {
    expect(mapsUrl(19.1234567, 72.9)).toBe("https://www.google.com/maps?q=19.123457,72.900000");
    expect(describe({ cls: "D40", width_m: 0.84 } as never)).toBe("Pothole, ~0.8 m wide");
    expect(proofLine({ by_status: { open: 12 }, km_surveyed: 34.56 } as never)).toBe(
      "Mapped 12 open defects across 34.6 km of Mumbai roads",
    );
  });
});
