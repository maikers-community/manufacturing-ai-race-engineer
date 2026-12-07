import { formatRaceTime } from "@/lib/format";
import { STATUS_STYLE, statusSegments } from "@/lib/health";
import type { HealthHistoryRow, LapSummary, SessionInfo, WeatherHistory } from "@/lib/types";

/**
 * Whole-race overview bar: flag periods, rain, our pit stops, failure, current time.
 * Clicking seeks the replay.
 */
export function RaceTimeline({
  info,
  t,
  laps,
  weather,
  failureT,
  health,
  onSeek,
}: {
  info: SessionInfo;
  t: number;
  laps: LapSummary[];
  weather: WeatherHistory | null;
  failureT?: number | null;
  health?: HealthHistoryRow[] | null;
  onSeek?: (t: number) => void;
}) {
  const D = info.duration_s;
  const pct = (x: number) => `${Math.max(0, Math.min(100, (x / D) * 100))}%`;
  const hours = Array.from({ length: Math.floor(D / 3600) + 1 }, (_, h) => h);

  // only what has happened so far - the future must stay unknown
  const neutral = info.flag_periods
    .map((p, i) => ({ ...p, end: Math.min(info.flag_periods[i + 1]?.t ?? D, t) }))
    .filter((p) => p.flag !== "GF" && p.flag !== "FF" && p.t <= t);

  const rain: { a: number; b: number; i: number }[] = [];
  if (weather) {
    weather.t.forEach((wt, i) => {
      if (weather.rain_intensity[i] > 0) {
        const b = weather.t[i + 1] ?? wt + 300;
        const last = rain.at(-1);
        if (last && Math.abs(last.b - wt) < 1) last.b = b;
        else rain.push({ a: wt, b, i: weather.rain_intensity[i] });
      }
    });
  }
  const pits = laps.filter((l) => l.pit_time_s > 0);
  const healthSegs = health ? statusSegments(health.filter((r) => r.t <= t)) : [];

  return (
    <div className="select-none" data-testid="race-timeline">
      <div
        className="relative h-7 cursor-pointer rounded bg-zinc-800"
        onClick={(e) => {
          if (!onSeek) return;
          const rect = e.currentTarget.getBoundingClientRect();
          onSeek(Math.round(((e.clientX - rect.left) / rect.width) * D));
        }}
        title="Click to jump to this time"
      >
        {/* green track */}
        <div className="absolute inset-x-0 top-0 h-3 rounded-t bg-green-900" />
        {neutral.map((p, i) => (
          <div
            key={i}
            data-testid="tl-neutral"
            className={`absolute top-0 h-3 ${p.flag === "FCY" ? "bg-yellow-300" : "bg-yellow-500"}`}
            style={{ left: pct(p.t), width: pct(p.end - p.t) }}
            title={`${p.name} ${formatRaceTime(p.t)} - ${formatRaceTime(p.end)}`}
          />
        ))}
        {rain.map((r, i) => (
          <div
            key={`r${i}`}
            data-testid="tl-rain"
            className="absolute top-3 h-2 bg-sky-500/80"
            style={{ left: pct(r.a), width: pct(r.b - r.a) }}
            title={`Rain ${formatRaceTime(r.a)}`}
          />
        ))}
        {pits.map((l) => (
          <div
            key={`p${l.lap}`}
            data-testid="tl-pit"
            className="absolute top-5 h-2 w-0.5 bg-zinc-200"
            style={{ left: pct(l.t_end - l.lap_time_s) }}
            title={`Pit stop (lap ${l.lap}, ${l.pit_time_s.toFixed(0)}s)`}
          />
        ))}
        {failureT != null && failureT <= t && (
          <div className="absolute top-0 h-7 w-1 bg-red-500" style={{ left: pct(failureT) }} title="Failure" />
        )}
        <div
          className="absolute -top-1 h-9 w-0.5 bg-sky-400"
          style={{ left: pct(t) }}
          data-testid="tl-cursor"
        />
      </div>
      {/* predictive-maintenance status per lap (only once an anomaly has been seen) */}
      <div className="relative mt-0.5 h-1.5 rounded bg-zinc-800/60" data-testid="tl-health">
        {healthSegs.map((g, i) => (
          <div
            key={i}
            data-testid="tl-health-seg"
            className={`absolute h-1.5 ${STATUS_STYLE[g.status].bar}`}
            style={{ left: pct(g.a), width: pct(Math.max(g.b - g.a, 60)) }}
            title={`AI health ${STATUS_STYLE[g.status].label} ${formatRaceTime(g.a)} - ${formatRaceTime(g.b)}`}
          />
        ))}
      </div>
      <div className="relative h-4 text-[10px] text-zinc-500">
        {hours
          .filter((h) => h % 2 === 0)
          .map((h) => (
            <span key={h} className="absolute -translate-x-1/2" style={{ left: pct(h * 3600) }}>
              {h}h
            </span>
          ))}
      </div>
      <div className="flex gap-3 text-[10px] text-zinc-500">
        <span><span className="mr-1 inline-block h-2 w-3 bg-yellow-500" />safety car / FCY</span>
        <span><span className="mr-1 inline-block h-2 w-3 bg-sky-500" />rain</span>
        <span><span className="mr-1 inline-block h-2 w-0.5 bg-zinc-200" />our pit stops</span>
        <span>
          AI health: <span className="mx-1 inline-block h-1.5 w-3 bg-yellow-400" />watch
          <span className="mx-1 inline-block h-1.5 w-3 bg-orange-500" />warning
          <span className="mx-1 inline-block h-1.5 w-3 bg-red-600" />critical
        </span>
      </div>
    </div>
  );
}
