"use client";

import { useCallback, useEffect, useState } from "react";
import { ChannelGrid } from "@/components/ChannelGrid";
import { EventLog } from "@/components/EventLog";
import { StandingsTable } from "@/components/StandingsTable";
import { useRaceStream } from "@/hooks/useRaceStream";
import { api } from "@/lib/api";
import { flagStyle, formatLapTime, formatRaceTime } from "@/lib/format";
import type { ChannelSpec, Scenario } from "@/lib/types";

const SPEEDS = [1, 10, 30, 60, 120, 300, 600];

export function SimConsole() {
  const [showTruth, setShowTruth] = useState(false);
  const stream = useRaceStream({ hz: 10, truth: showTruth });
  const [scenarios, setScenarios] = useState<Scenario[]>([]);
  const [specs, setSpecs] = useState<ChannelSpec[]>([]);
  const [selected, setSelected] = useState("");
  const [speed, setSpeed] = useState(60);
  const [error, setError] = useState<string | null>(null);
  const [classOnly, setClassOnly] = useState(true);

  useEffect(() => {
    Promise.all([api.scenarios(), api.channels()])
      .then(([sc, ch]) => {
        setScenarios(sc);
        setSpecs(ch);
        setSelected((cur) => cur || sc.find((s) => s.id === "lm24-cooling-leak-sc")?.id || sc[0]?.id || "");
      })
      .catch((e: Error) => setError(`Backend not reachable (${e.message}). Is it running on port 8000?`));
  }, []);

  const run = useCallback(async (fn: () => Promise<unknown>) => {
    try {
      setError(null);
      await fn();
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);

  const { status, info, frame, race, events, truth } = stream;
  const focusCar = info?.focus_car.car;
  const flag = flagStyle(race?.flag);
  const duration = status?.duration_s ?? 0;

  return (
    <div className="mx-auto w-full max-w-[1600px] space-y-3 p-4 text-zinc-100">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold tracking-tight">Paddock Pulse</h1>
          <p className="text-xs text-zinc-400">
            Phase 1 - race &amp; telemetry simulator console (real Le Mans timing + synthetic sensors)
          </p>
        </div>
        <span
          data-testid="conn"
          className={`rounded px-2 py-0.5 text-xs ${stream.connected ? "bg-green-800" : "bg-red-800"}`}
        >
          {stream.connected ? "stream connected" : "stream disconnected"}
        </span>
      </header>

      {error && <div className="rounded border border-red-600 bg-red-950 p-2 text-sm">{error}</div>}

      {/* Controls */}
      <section className="flex flex-wrap items-end gap-3 rounded border border-zinc-800 bg-zinc-900 p-3">
        <label className="flex flex-col text-xs text-zinc-400">
          Scenario
          <select
            className="mt-1 rounded bg-zinc-800 px-2 py-1 text-sm text-zinc-100"
            value={selected}
            onChange={(e) => setSelected(e.target.value)}
          >
            {scenarios.map((s) => (
              <option key={s.id} value={s.id}>
                {s.name}
              </option>
            ))}
          </select>
        </label>
        <label className="flex flex-col text-xs text-zinc-400">
          Replay speed
          <select
            className="mt-1 rounded bg-zinc-800 px-2 py-1 text-sm text-zinc-100"
            value={speed}
            onChange={(e) => {
              const v = Number(e.target.value);
              setSpeed(v);
              if (status) run(() => api.control("speed", v));
            }}
          >
            {SPEEDS.map((s) => (
              <option key={s} value={s}>
                {s}x
              </option>
            ))}
          </select>
        </label>
        <button
          className="rounded bg-sky-700 px-3 py-1.5 text-sm hover:bg-sky-600 disabled:opacity-40"
          disabled={!selected}
          onClick={() => run(() => api.startSession({ scenario_id: selected, speed }))}
        >
          Start scenario
        </button>
        <button
          className="rounded bg-zinc-700 px-3 py-1.5 text-sm hover:bg-zinc-600 disabled:opacity-40"
          disabled={!status}
          onClick={() => run(() => api.control(status?.playing ? "pause" : "play"))}
        >
          {status?.playing ? "Pause" : "Play"}
        </button>
        <label className="flex items-center gap-1 text-xs text-zinc-400">
          <input type="checkbox" checked={showTruth} onChange={(e) => setShowTruth(e.target.checked)} />
          show hidden fault truth (debug)
        </label>
        {scenarios.find((s) => s.id === selected) && (
          <p className="w-full text-xs text-zinc-400">
            {scenarios.find((s) => s.id === selected)?.description}
          </p>
        )}
      </section>

      {status && (
        <section className="rounded border border-zinc-800 bg-zinc-900 p-3">
          <div className="flex flex-wrap items-center gap-4 text-sm">
            <span className="font-mono text-2xl tabular-nums" data-testid="race-time">
              {formatRaceTime(status.t)}
            </span>
            <span className={`rounded px-2 py-0.5 text-xs font-bold ${flag.className}`}>
              {flag.label}
            </span>
            {race?.weather && (
              <span className="text-zinc-300">
                Air {race.weather.air_temp_c.toFixed(1)}°C · Track{" "}
                {race.weather.track_temp_c.toFixed(1)}°C ·{" "}
                {race.weather.raining ? `RAIN (${race.weather.rain_intensity})` : "dry"}
              </span>
            )}
            <span className="text-zinc-400">
              {status.speed}x · {status.playing ? "playing" : "paused"}
            </span>
            {info && <span className="text-zinc-400">{info.dataset.name}</span>}
          </div>
          <input
            type="range"
            aria-label="Race time"
            className="mt-2 w-full"
            min={0}
            max={duration}
            step={60}
            value={status.t}
            onChange={(e) => run(() => api.control("seek", Number(e.target.value)))}
          />
          {info && (
            <div className="relative h-2 w-full overflow-hidden rounded bg-green-800">
              {info.flag_periods.map((p, i) => {
                const end = info.flag_periods[i + 1]?.t ?? duration;
                if (p.flag === "GF" || p.flag === "FF") return null;
                return (
                  <div
                    key={i}
                    className="absolute top-0 h-2 bg-yellow-400"
                    title={`${p.name} ${formatRaceTime(p.t)}`}
                    style={{ left: `${(p.t / duration) * 100}%`, width: `${((end - p.t) / duration) * 100}%` }}
                  />
                );
              })}
            </div>
          )}
        </section>
      )}

      {!status && !error && (
        <p className="text-sm text-zinc-400">No session running - pick a scenario and press Start.</p>
      )}

      {status && (
        <div className="grid gap-3 lg:grid-cols-[1.2fr_1fr]">
          <section className="rounded border border-zinc-800 bg-zinc-900 p-3">
            <h2 className="mb-2 text-sm font-semibold">
              #{focusCar} {info?.focus_car.team} - {frame?.driver}
            </h2>
            {frame && (
              <div className="mb-3 grid grid-cols-2 gap-x-4 gap-y-1 text-xs text-zinc-300 sm:grid-cols-4">
                <span>
                  Status: <b data-testid="car-status">{frame.status.toUpperCase()}</b>
                  {frame.pit_phase ? ` (${frame.pit_phase})` : ""}
                </span>
                <span>Lap {frame.lap} · S{frame.sector}</span>
                <span>{(frame.lap_distance_m / 1000).toFixed(2)} km</span>
                <span>
                  P{race?.focus?.class_position ?? "-"} in {info?.focus_car.class}
                </span>
                <span>
                  Stint {frame.stint} · lap {frame.stint_lap}
                </span>
                <span>
                  Tyres {frame.tyre_compound} · {frame.tyre_age_laps.toFixed(1)} laps
                </span>
                <span>Last lap {formatLapTime(race?.focus?.last_lap_s)}</span>
                <span>Pit stops {race?.focus?.pit_stops ?? "-"}</span>
              </div>
            )}
            {frame?.failure && (
              <div className="mb-2 rounded border border-red-600 bg-red-950 p-2 text-sm font-semibold">
                FAILURE at {formatRaceTime(frame.failure.t)} - {frame.failure.mode}
              </div>
            )}
            <ChannelGrid specs={specs} channels={frame?.channels ?? null} />
            {showTruth && truth && truth.length > 0 && (
              <div className="mt-3 rounded border border-fuchsia-700 bg-fuchsia-950/40 p-2 text-xs">
                <div className="mb-1 font-semibold">Hidden ground truth (not visible to the AI)</div>
                {truth.map((f) => (
                  <div key={f.type}>
                    {f.type}: {f.active ? `active, progress ${(f.progress * 100).toFixed(0)}%` : "not started"}
                    {f.time_to_failure_s != null && f.active && !f.failed
                      ? ` · fails in ${formatRaceTime(f.time_to_failure_s)}`
                      : ""}
                    {f.failed ? " · FAILED" : ""}
                  </div>
                ))}
              </div>
            )}
          </section>

          <div className="space-y-3">
            <section className="rounded border border-zinc-800 bg-zinc-900 p-3">
              <div className="mb-2 flex items-center justify-between">
                <h2 className="text-sm font-semibold">Standings</h2>
                <label className="flex items-center gap-1 text-xs text-zinc-400">
                  <input type="checkbox" checked={classOnly} onChange={(e) => setClassOnly(e.target.checked)} />
                  {info?.focus_car.class} only
                </label>
              </div>
              <StandingsTable
                standings={race?.standings ?? []}
                focusCar={focusCar}
                classFilter={classOnly ? info?.focus_car.class : undefined}
              />
            </section>
            <section className="rounded border border-zinc-800 bg-zinc-900 p-3">
              <h2 className="mb-2 text-sm font-semibold">Race events</h2>
              <EventLog events={events} focusCar={focusCar} />
            </section>
          </div>
        </div>
      )}
    </div>
  );
}
