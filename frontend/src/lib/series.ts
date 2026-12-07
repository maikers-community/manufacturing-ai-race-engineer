/**
 * Rolling time-series buffer for live charts.
 *
 * Keeps samples of selected channels within a sliding race-time window, with an optional
 * minimum spacing between samples (so a 10 Hz stream can feed a 45-minute trend chart).
 */
export class SeriesBuffer {
  readonly channels: string[];
  readonly windowS: number;
  readonly minSpacingS: number;
  t: number[] = [];
  cols: (number | null)[][];

  constructor(channels: string[], windowS: number, minSpacingS = 0) {
    this.channels = channels;
    this.windowS = windowS;
    this.minSpacingS = minSpacingS;
    this.cols = channels.map(() => []);
  }

  get length() {
    return this.t.length;
  }

  get lastT(): number | null {
    return this.t.length ? this.t[this.t.length - 1] : null;
  }

  reset() {
    this.t = [];
    this.cols = this.channels.map(() => []);
  }

  /** Append one sample. Returns false if it was skipped (too close to the previous one). */
  push(t: number, values: Record<string, number>): boolean {
    const last = this.lastT;
    if (last != null && t < last) {
      // time went backwards (seek) - caller should backfill; start fresh
      this.reset();
    } else if (last != null && t - last < this.minSpacingS) {
      return false;
    }
    this.t.push(t);
    this.channels.forEach((ch, i) => this.cols[i].push(values[ch] ?? null));
    this.trim(t);
    return true;
  }

  /** Replace contents with historical rows (e.g. from /api/session/telemetry). */
  load(rows: { t: number; values: Record<string, number> }[]) {
    this.reset();
    for (const r of rows) this.push(r.t, r.values);
  }

  private trim(now: number) {
    const cutoff = now - this.windowS;
    let k = 0;
    while (k < this.t.length && this.t[k] < cutoff) k++;
    if (k > 0) {
      this.t.splice(0, k);
      this.cols.forEach((c) => c.splice(0, k));
    }
  }

  /** uPlot "aligned data": [xs, ...ys] (copies). Gaps are null, which uPlot skips. */
  toAligned(channels: string[] = this.channels): (number | null)[][] {
    return [
      this.t.slice(),
      ...channels.map((ch) => {
        const i = this.channels.indexOf(ch);
        return i >= 0 ? this.cols[i].slice() : this.t.map(() => null);
      }),
    ];
  }
}

/** Convert the /api/session/telemetry {columns, rows} payload into buffer rows. */
export function telemetryRows(payload: {
  columns: string[];
  rows: (number | string)[][];
}): { t: number; values: Record<string, number> }[] {
  const ti = payload.columns.indexOf("t");
  return payload.rows.map((r) => {
    const values: Record<string, number> = {};
    payload.columns.forEach((c, i) => {
      if (typeof r[i] === "number") values[c] = r[i] as number;
    });
    return { t: r[ti] as number, values };
  });
}

/**
 * Decide whether the live stream jumped (seek / new session) so history must be refetched.
 * A jump is a step backwards, or a step forward much larger than the replay speed explains.
 */
export function isJump(prevT: number | null, t: number, speed: number, tickS = 0.1): boolean {
  if (prevT == null) return true;
  if (t < prevT - 0.001) return true;
  const expected = speed * tickS;
  return t - prevT > Math.max(120, expected * 20);
}
