import { describe, expect, it } from "vitest";
import {
  ACTION_STYLE,
  flagKindLabel,
  formatDelta,
  gapText,
  intervalGeometry,
  outlookChartData,
  pct,
  pitWindowText,
  rivalsToShow,
} from "./strategy";
import { baseStrategy } from "./testFixtures";

describe("strategy helpers", () => {
  it("formats deltas and probabilities", () => {
    expect(formatDelta(12.4)).toBe("+12s");
    expect(formatDelta(-5.2)).toBe("−5s");
    expect(formatDelta(0.2)).toBe("±0s");
    expect(formatDelta(null)).toBe("-");
    expect(pct(0.823)).toBe("82%");
    expect(pct(undefined)).toBe("-");
  });

  it("every action has a text label and an icon (never colour alone)", () => {
    for (const s of Object.values(ACTION_STYLE)) {
      expect(s.label.length).toBeGreaterThan(3);
      expect(s.icon.length).toBeGreaterThan(0);
    }
  });

  it("puts all options on one shared axis that includes zero", () => {
    const g = intervalGeometry(baseStrategy().options);
    // plan: -20..+15, box_0: +9..+44 -> axis -20..+44
    expect(g.min).toBe(-20);
    expect(g.max).toBe(44);
    expect(g.zero).toBeCloseTo((20 / 64) * 100);
    const box = g.rows[1];
    expect(box.left).toBeCloseTo((29 / 64) * 100);
    expect(box.left + box.width).toBeCloseTo(100);
    expect(box.mean).toBeGreaterThan(box.left);
  });

  it("builds outlook chart data in percent", () => {
    const d = outlookChartData(baseStrategy());
    expect(d[0]).toEqual([12340, 12940, 13540]);
    expect(d[1]).toEqual([100, 100, 8]);
    expect(d[2]).toEqual([0, 2, 5]);
    expect(outlookChartData(null)).toEqual([[], [], []]);
  });

  it("describes rival pit windows and gaps", () => {
    const [leader] = baseStrategy().rivals;
    expect(pitWindowText(leader)).toBe("lap 56–58 (~03:35:00)");
    expect(pitWindowText({ ...leader, in_pit: true })).toBe("in pit lane");
    expect(pitWindowText({ ...leader, status: "retired" })).toBe("-");
    expect(pitWindowText({ ...leader, next_pit_lap_lo: 57, next_pit_lap_hi: 57, next_pit_t: null })).toBe("lap 57");
    expect(gapText(12.3, false)).toBe("12s ahead");
    expect(gapText(-8, false)).toBe("8s behind");
    expect(gapText(0.2, false)).toBe("level");
    expect(gapText(5, true)).toBe("us");
  });

  it("shows the class top 3 and the cars around us, never retired cars", () => {
    const rows = rivalsToShow(baseStrategy().rivals, "2", 2);
    expect(rows.map((r) => r.car)).toEqual(["50", "51", "5", "2", "7", "12"]);
    expect(flagKindLabel("FCY")).toBe("Full course yellow");
  });
});
