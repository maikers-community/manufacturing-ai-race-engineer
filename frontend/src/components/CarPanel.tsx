import { formatGap, formatLapTime, thresholdLevel } from "@/lib/format";
import type { ChannelSpec, Frame, Standing } from "@/lib/types";

const LEVEL_TEXT = { ok: "text-zinc-100", warn: "text-amber-400", alarm: "text-red-400" } as const;

function Bar({ label, value, warnBelow, testId }: { label: string; value: number; warnBelow: number; testId?: string }) {
  const v = Math.max(0, Math.min(100, value));
  return (
    <div data-testid={testId}>
      <div className="flex justify-between text-[11px] text-zinc-400">
        <span>{label}</span>
        <span className="tabular-nums text-zinc-200">{v.toFixed(0)}%</span>
      </div>
      <div className="h-2 rounded bg-zinc-800">
        <div className={`h-2 rounded ${v < warnBelow ? "bg-amber-500" : "bg-sky-500"}`} style={{ width: `${v}%` }} />
      </div>
    </div>
  );
}

function Corner({
  pos,
  frame,
  specs,
}: {
  pos: "fl" | "fr" | "rl" | "rr";
  frame: Frame;
  specs: Record<string, ChannelSpec>;
}) {
  const cell = (ch: string, digits: number, unit: string) => {
    const v = frame.channels[ch];
    const lvl = thresholdLevel(specs[ch], v);
    return (
      <span className={`tabular-nums ${LEVEL_TEXT[lvl]}`} data-level={lvl} data-testid={`corner-${ch}`}>
        {v?.toFixed(digits)}
        <span className="text-[10px] text-zinc-500">{unit}</span>
      </span>
    );
  };
  return (
    <div className="rounded border border-zinc-700 bg-zinc-950 p-1.5 text-xs">
      <div className="text-[10px] font-semibold uppercase text-zinc-500">{pos}</div>
      <div className="flex justify-between">
        <span className="text-zinc-500">tyre</span>
        {cell(`tyre_temp_${pos}_c`, 0, "°C")}
      </div>
      <div className="flex justify-between">
        <span className="text-zinc-500">press</span>
        {cell(`tyre_pressure_${pos}_bar`, 2, "b")}
      </div>
      <div className="flex justify-between">
        <span className="text-zinc-500">brake</span>
        {cell(`brake_temp_${pos}_c`, 0, "°C")}
      </div>
      <div className="flex justify-between">
        <span className="text-zinc-500">pad</span>
        {cell(`brake_pad_${pos}_mm`, 1, "mm")}
      </div>
    </div>
  );
}

export function CarPanel({
  frame,
  focus,
  specs,
}: {
  frame: Frame | null;
  focus: Standing | null;
  specs: ChannelSpec[];
}) {
  if (!frame) return <p className="text-sm text-zinc-500">Waiting for telemetry…</p>;
  const byName = Object.fromEntries(specs.map((s) => [s.name, s]));
  const c = frame.channels;
  const statusClass =
    frame.status === "failed"
      ? "bg-red-700"
      : frame.status === "pit"
        ? "bg-amber-600"
        : frame.status === "running"
          ? "bg-green-700"
          : "bg-zinc-600";
  return (
    <div className="space-y-2" data-testid="car-panel">
      <div className="flex items-center justify-between">
        <div>
          <div className="text-sm font-semibold">{frame.driver}</div>
          <div className="text-[11px] text-zinc-400">
            Lap {frame.lap} · S{frame.sector} · stint {frame.stint} (lap {frame.stint_lap})
          </div>
        </div>
        <span className={`rounded px-2 py-0.5 text-xs font-bold ${statusClass}`} data-testid="car-status">
          {frame.status.toUpperCase()}
          {frame.pit_phase ? ` · ${frame.pit_phase.replace("pit_", "")}` : ""}
        </span>
      </div>

      <div className="grid grid-cols-3 gap-1 text-center text-xs">
        <div className="rounded bg-zinc-950 p-1">
          <div className="text-[10px] text-zinc-500">Class pos</div>
          <div className="text-lg font-bold tabular-nums">P{focus?.class_position ?? "-"}</div>
        </div>
        <div className="rounded bg-zinc-950 p-1">
          <div className="text-[10px] text-zinc-500">Gap ahead</div>
          <div className="font-mono tabular-nums">{formatGap(focus?.interval)}</div>
        </div>
        <div className="rounded bg-zinc-950 p-1">
          <div className="text-[10px] text-zinc-500">Last lap</div>
          <div className="font-mono tabular-nums">{formatLapTime(focus?.last_lap_s)}</div>
        </div>
      </div>

      <div className="grid grid-cols-4 gap-1 text-center text-xs">
        <div className="rounded bg-zinc-950 p-1">
          <div className="text-[10px] text-zinc-500">Speed</div>
          <div className="font-mono text-base tabular-nums">{c.speed_kph.toFixed(0)}</div>
        </div>
        <div className="rounded bg-zinc-950 p-1">
          <div className="text-[10px] text-zinc-500">Gear</div>
          <div className="font-mono text-base">{c.gear || "N"}</div>
        </div>
        <div className="rounded bg-zinc-950 p-1">
          <div className="text-[10px] text-zinc-500">RPM</div>
          <div className="font-mono text-base tabular-nums">{c.rpm.toFixed(0)}</div>
        </div>
        <div className="rounded bg-zinc-950 p-1">
          <div className="text-[10px] text-zinc-500">ERS</div>
          <div className="font-mono text-base tabular-nums">{c.ers_soc_pct.toFixed(0)}%</div>
        </div>
      </div>

      <div className="flex h-1.5 gap-0.5">
        <div className="bg-green-500" style={{ width: `${c.throttle_pct}%` }} title="throttle" />
        <div className="bg-red-500" style={{ width: `${c.brake_pct}%` }} title="brake" />
      </div>

      <Bar label="Virtual energy" value={c.virtual_energy_pct} warnBelow={8} testId="energy-bar" />
      <Bar
        label={`Tyres ${frame.tyre_compound} · ${frame.tyre_age_laps.toFixed(1)} laps`}
        value={c.tyre_wear_pct}
        warnBelow={20}
        testId="tyre-bar"
      />

      <div className="grid grid-cols-2 gap-1">
        <Corner pos="fl" frame={frame} specs={byName} />
        <Corner pos="fr" frame={frame} specs={byName} />
        <Corner pos="rl" frame={frame} specs={byName} />
        <Corner pos="rr" frame={frame} specs={byName} />
      </div>
    </div>
  );
}
