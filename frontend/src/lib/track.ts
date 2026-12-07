/** Geometry helpers for the track map (pure functions). */

export type CenterPoint = [x: number, y: number, dist: number, refSpeed: number];

export interface ViewBox {
  minX: number;
  minY: number;
  width: number;
  height: number;
}

/** Bounding box of the centre-line with padding. SVG y grows downwards, so we flip y. */
export function viewBoxFor(points: CenterPoint[], padFrac = 0.05): ViewBox {
  if (!points.length) return { minX: 0, minY: 0, width: 1, height: 1 };
  let minX = Infinity,
    maxX = -Infinity,
    minY = Infinity,
    maxY = -Infinity;
  for (const [x, y] of points) {
    minX = Math.min(minX, x);
    maxX = Math.max(maxX, x);
    minY = Math.min(minY, -y);
    maxY = Math.max(maxY, -y);
  }
  const pad = Math.max(maxX - minX, maxY - minY) * padFrac;
  return { minX: minX - pad, minY: minY - pad, width: maxX - minX + 2 * pad, height: maxY - minY + 2 * pad };
}

/** Position at a given lap distance (linear interpolation, wraps around the lap). */
export function pointAt(points: CenterPoint[], dist: number, length: number): [number, number] {
  if (!points.length) return [0, 0];
  const d = ((dist % length) + length) % length;
  // binary search on dist
  let lo = 0,
    hi = points.length - 1;
  if (d >= points[hi][2]) {
    const a = points[hi];
    const b = points[0];
    const f = (d - a[2]) / (length - a[2] || 1);
    return [a[0] + (b[0] - a[0]) * f, -(a[1] + (b[1] - a[1]) * f)];
  }
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (points[mid][2] <= d) lo = mid;
    else hi = mid;
  }
  const a = points[lo];
  const b = points[hi];
  const f = (d - a[2]) / (b[2] - a[2] || 1);
  return [a[0] + (b[0] - a[0]) * f, -(a[1] + (b[1] - a[1]) * f)];
}

/** SVG path for the slice of centre-line between two distances. */
export function pathBetween(points: CenterPoint[], from: number, to: number, length: number): string {
  const pts: [number, number][] = [pointAt(points, from, length)];
  for (const p of points) if (p[2] > from && p[2] < to) pts.push([p[0], -p[1]]);
  pts.push(pointAt(points, to, length));
  return pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("");
}

export const CLASS_COLORS: Record<string, string> = {
  HYPERCAR: "#ef4444",
  LMP2: "#3b82f6",
  LMGT3: "#22c55e",
};

export function classColor(cls: string): string {
  return CLASS_COLORS[cls] ?? "#a1a1aa";
}

/** Major corners worth labelling on a small map (names as they appear in OpenStreetMap). */
export const MAP_LABELS = new Set([
  "Chicane Dunlop",
  "Tertre Rouge",
  "Chicane Daytona",
  "Chicane Michelin",
  "Virage de Mulsanne",
  "Virage d'Indianapolis",
  "Virage d'Arnage",
  "Virage Porsche",
  "Chicane Ford",
]);
