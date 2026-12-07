import { describe, expect, it } from "vitest";
import { defaultRivals, lapChartData, neutralisedRanges, recentPace } from "./laps";
import { SeriesBuffer, isJump, telemetryRows } from "./series";
import { type CenterPoint, classColor, pathBetween, pointAt, viewBoxFor } from "./track";
import type { LapTimes, Standing } from "./types";

/* ------------------------------------------------------------------ series */

describe("SeriesBuffer", () => {
  it("keeps a sliding window", () => {
    const b = new SeriesBuffer(["a"], 10);
    for (let t = 0; t <= 20; t++) b.push(t, { a: t * 2 });
    expect(b.t[0]).toBe(10);
    expect(b.lastT).toBe(20);
    expect(b.toAligned()).toEqual([b.t, b.t.map((t) => t * 2)]);
  });

  it("respects minimum spacing", () => {
    const b = new SeriesBuffer(["a"], 100, 5);
    expect(b.push(0, { a: 1 })).toBe(true);
    expect(b.push(3, { a: 1 })).toBe(false);
    expect(b.push(5, { a: 1 })).toBe(true);
    expect(b.length).toBe(2);
  });

  it("resets when time goes backwards", () => {
    const b = new SeriesBuffer(["a"], 100);
    b.push(50, { a: 1 });
    b.push(60, { a: 1 });
    b.push(10, { a: 2 });
    expect(b.t).toEqual([10]);
  });

  it("fills missing channels with NaN and unknown requested channels too", () => {
    const b = new SeriesBuffer(["a", "b"], 100);
    b.push(1, { a: 1 });
    const [, a, bb, c] = b.toAligned(["a", "b", "zzz"]);
    expect(a).toEqual([1]);
    expect(bb).toEqual([null]); // uPlot treats null as a gap (NaN breaks its scales)
    expect(c).toEqual([null]);
  });

  it("returns copies", () => {
    const b = new SeriesBuffer(["a"], 100);
    b.push(1, { a: 1 });
    const d = b.toAligned();
    b.push(2, { a: 2 });
    expect(d[0]).toEqual([1]);
  });

  it("loads telemetry payloads", () => {
    const rows = telemetryRows({
      columns: ["t", "lap", "status", "a"],
      rows: [
        [1, 1, "running", 5],
        [2, 1, "running", 6],
      ],
    });
    expect(rows[1]).toEqual({ t: 2, values: { t: 2, lap: 1, a: 6 } });
    const b = new SeriesBuffer(["a"], 100);
    b.load(rows);
    expect(b.toAligned()).toEqual([[1, 2], [5, 6]]);
  });
});

describe("isJump", () => {
  it("detects first tick, rewinds and big jumps", () => {
    expect(isJump(null, 5, 1)).toBe(true);
    expect(isJump(100, 90, 1)).toBe(true);
    expect(isJump(100, 100.1, 1)).toBe(false);
    expect(isJump(100, 160, 600)).toBe(false); // 600x at 10 Hz = 60 s per tick
    expect(isJump(100, 5000, 60)).toBe(true);
  });
});

/* ------------------------------------------------------------------- track */

// unit square loop, 400 m long, points every 100 m
const square: CenterPoint[] = [
  [0, 0, 0, 100],
  [100, 0, 100, 100],
  [100, 100, 200, 100],
  [0, 100, 300, 100],
];

describe("track helpers", () => {
  it("interpolates positions and wraps around (y flipped for SVG)", () => {
    expect(pointAt(square, 0, 400)).toEqual([0, -0]);
    expect(pointAt(square, 50, 400)).toEqual([50, -0]);
    expect(pointAt(square, 150, 400)).toEqual([100, -50]);
    expect(pointAt(square, 350, 400)).toEqual([0, -50]); // closing segment back to start
    expect(pointAt(square, 450, 400)).toEqual([50, -0]); // wraps
  });

  it("computes a padded viewBox", () => {
    const vb = viewBoxFor(square, 0.1);
    expect(vb.minX).toBeCloseTo(-10);
    expect(vb.width).toBeCloseTo(120);
    expect(vb.minY).toBeCloseTo(-110);
  });

  it("builds path slices", () => {
    const d = pathBetween(square, 50, 250, 400);
    expect(d.startsWith("M50.0,0.0")).toBe(true);
    expect(d).toContain("L100.0,0.0");
    expect(d).toContain("L100.0,-100.0");
    expect(d.endsWith("L50.0,-100.0")).toBe(true);
  });

  it("class colours", () => {
    expect(classColor("HYPERCAR")).toBe("#ef4444");
    expect(classColor("??")).toBe("#a1a1aa");
  });
});

/* -------------------------------------------------------------------- laps */

const lt: LapTimes = {
  t: 1000,
  class: "HYPERCAR",
  cars: {
    "6": {
      team: "P", class: "HYPERCAR", manufacturer: "Porsche",
      laps: [1, 2, 3, 4, 5, 6],
      t_end: [], lap_time_s: [220, 210, 211, 300, 280, 209],
      pit: [false, false, false, true, false, false],
      flag: ["GF", "GF", "GF", "GF", "SF", "GF"],
    },
    "7": {
      team: "T", class: "HYPERCAR", manufacturer: "Toyota",
      laps: [1, 2, 3], t_end: [], lap_time_s: [219, 209, 208],
      pit: [false, false, false], flag: ["GF", "GF", "GF"],
    },
  },
};

describe("lap helpers", () => {
  it("lapChartData blanks pit / neutralised / first laps when cleanOnly", () => {
    const [xs, s6, s7] = lapChartData(lt, ["6", "7"]);
    expect(xs).toEqual([1, 2, 3, 4, 5, 6]);
    expect(s6).toEqual([null, 210, 211, null, null, 209]);
    expect(s7).toEqual([null, 209, 208, null, null, null]);
    const [, raw6] = lapChartData(lt, ["6"], false);
    expect(raw6[3]).toBe(300);
  });

  it("drops green-flag laps slower than 107% of the median", () => {
    const slow: LapTimes = {
      t: 0,
      class: null,
      cars: {
        "6": {
          team: "", class: "", manufacturer: "",
          laps: [1, 2, 3, 4, 5], t_end: [], lap_time_s: [230, 210, 212, 290, 211],
          pit: [false, false, false, false, false], flag: ["GF", "GF", "GF", "GF", "GF"],
        },
      },
    };
    expect(lapChartData(slow, ["6"])[1]).toEqual([null, 210, 212, null, 211]);
    expect(lapChartData(slow, ["6"], false)[1][3]).toBe(290);
  });

  it("recentPace averages clean laps", () => {
    expect(recentPace(lt, "6", 2)).toBeCloseTo((209 + 211) / 2);
    expect(recentPace(lt, "99")).toBeNull();
  });

  it("neutralisedRanges groups SC laps", () => {
    expect(neutralisedRanges(lt, "6")).toEqual([[5, 5]]);
  });

  it("defaultRivals picks focus, leader and neighbours", () => {
    const mk = (car: string, pos: number, cls = "HYPERCAR") =>
      ({ car, class: cls, class_position: pos }) as Standing;
    const st = [mk("50", 1), mk("7", 2), mk("6", 3), mk("8", 4), mk("91", 1, "LMGT3")];
    expect(defaultRivals(st, "6")).toEqual(["6", "50", "7", "8"]);
    expect(defaultRivals(st, "50")).toEqual(["50", "7"]);
    expect(defaultRivals(st, "x")).toEqual(["x"]);
  });
});
