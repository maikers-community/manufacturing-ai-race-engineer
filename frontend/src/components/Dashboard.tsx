"use client";

import Link from "next/link";
import Image from "next/image";
import { useCallback, useEffect, useMemo, useState } from "react";
import { CarPanel } from "@/components/CarPanel";
import { ChannelGrid } from "@/components/ChannelGrid";
import { EventLog } from "@/components/EventLog";
import { HealthPanel } from "@/components/HealthPanel";
import { DecisionPanel } from "@/components/DecisionPanel";
import { DemoGuide } from "@/components/DemoGuide";
import { EngineerPanel } from "@/components/EngineerPanel";
import { RaceOutlook, RivalTable, StrategyPanel } from "@/components/StrategyPanel";
import { RaceTimeline } from "@/components/RaceTimeline";
import { ScenarioSelect } from "@/components/ScenarioSelect";
import { TimingTower } from "@/components/TimingTower";
import { TrackMap } from "@/components/TrackMap";
import {
  LapTimeChart,
  LapTrendChart,
  LiveTraceChart,
  TREND_GROUPS,
  TrendChart,
  WeatherChart,
} from "@/components/charts/DashboardCharts";
import { AnomalyScoreChart, FailureForecastChart } from "@/components/charts/HealthCharts";
import { OutlookChart } from "@/components/charts/StrategyCharts";
import { useDashboardData } from "@/hooks/useDashboardData";
import { useCombinedDecision } from "@/hooks/useCombinedDecision";
import { useRaceStream } from "@/hooks/useRaceStream";
import { useTelemetryHistory } from "@/hooks/useTelemetryHistory";
import { api } from "@/lib/api";
import { flagStyle, formatRaceTime } from "@/lib/format";
import { STATUS_STYLE } from "@/lib/health";
import { ACTION_STYLE } from "@/lib/strategy";
import type { ChannelSpec, Scenario } from "@/lib/types";

const SPEEDS = [1, 10, 30, 60, 120, 300, 600];
const SECTIONS = [
  { id: "overview", label: "Race overview", detail: "Track position and race control" },
  { id: "vehicle", label: "Vehicle health", detail: "Predictive maintenance and sensors" },
  { id: "strategy", label: "Race strategy", detail: "Pit windows and decisions" },
  { id: "telemetry", label: "Telemetry", detail: "Live traces and lap analysis" },
  { id: "engineer", label: "Apex", detail: "Race questions and replay analysis" },
] as const;
type DashboardSection = (typeof SECTIONS)[number]["id"];

function Panel({ title, children, className = "" }: { title?: string; children: React.ReactNode; className?: string }) {
  return (
    <section className={`min-w-0 rounded-xl border border-[#292323] bg-[#101010] p-4 shadow-[0_12px_40px_rgba(0,0,0,0.2)] ${className}`}>
      {title && <h2 className="mb-3 text-[11px] font-semibold uppercase tracking-[0.16em] text-zinc-400">{title}</h2>}
      {children}
    </section>
  );
}

export function Dashboard() {
  const history = useTelemetryHistory();
  const stream = useRaceStream({ hz: 10, onMessage: history.ingest });
  const { status, info, frame, race, events } = stream;
  const { track, laps, lapTimes, weather, health, strategy } = useDashboardData(status, info);
  const combined = useCombinedDecision(status);

  const [scenarios, setScenarios] = useState<Scenario[]>([]);
  const [specs, setSpecs] = useState<ChannelSpec[]>([]);
  const [selected, setSelected] = useState("");
  const [speed, setSpeed] = useState(60);
  const [activeSection, setActiveSection] = useState<DashboardSection>("overview");
  const [error, setError] = useState<string | null>(null);
  // undefined = follow the focus car's class
  const [towerSel, setTowerSel] = useState<string | null | undefined>(undefined);
  const [trendIds, setTrendIds] = useState(["temps", "press", "vib"]);

  useEffect(() => {
    Promise.all([api.scenarios(), api.channels()])
      .then(([sc, ch]) => {
        setScenarios(sc);
        setSpecs(ch);
        setSelected((cur) => cur || sc.find((s) => s.id === "lm24-cooling-leak-sc")?.id || sc[0]?.id || "");
      })
      .catch((e: Error) => setError(`Backend not reachable (${e.message}). Start it on port 8000.`));
  }, []);

  const run = useCallback(async (fn: () => Promise<unknown>) => {
    try {
      setError(null);
      await fn();
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);

  const specByName = useMemo(() => Object.fromEntries(specs.map((s) => [s.name, s])), [specs]);
  const focusCar = info?.focus_car.car;
  const towerClass = towerSel === undefined ? (info?.focus_car.class ?? null) : towerSel;
  const flag = flagStyle(race?.flag);
  const standings = race?.standings ?? [];
  const failureT = frame?.failure?.t ?? null;
  const selectedScenario = scenarios.find((s) => s.id === selected);

  return (
    <div className="relative mx-auto min-h-screen w-full max-w-[1760px] space-y-3 overflow-hidden bg-transparent p-3 text-zinc-100 sm:space-y-4 sm:p-5">
      {/* ---------------------------------------------------------- header */}
      <header className="rounded-xl border border-[#332323] bg-[#0d0b0b]/95 px-3 py-2.5 shadow-[0_14px_48px_rgba(0,0,0,0.3)] sm:px-4">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <div className="flex items-center gap-3">
          <Link
            href="/"
            aria-label="Paddock Pulse home"
            className="relative block h-9 w-36 overflow-hidden sm:w-40"
            onClick={(event) => {
              if (!status) return;
              event.preventDefault();
              void run(async () => {
                await api.stopSession();
                setActiveSection("overview");
              });
            }}
          >
            <Image
              src="/PaddockPulse_logo.jfif"
              alt="Paddock Pulse"
              fill
              sizes="(max-width: 640px) 176px, 192px"
              className="object-cover"
            />
          </Link>
          <p className="hidden text-[10px] text-zinc-500 sm:block">RACE INTELLIGENCE · LIVE</p>
        </div>
        {status && (
          <>
            <span className="font-mono text-2xl font-semibold tabular-nums sm:text-[27px]" data-testid="race-time">
              {formatRaceTime(status.t)}
            </span>
            <span className={`rounded px-2 py-1 text-xs font-bold ${flag.className}`} data-testid="flag">
              {flag.label}
            </span>
            {race?.weather && (
              <span className="hidden text-[11px] text-zinc-300 xl:inline">
                Air {race.weather.air_temp_c.toFixed(1)}°C · Track {race.weather.track_temp_c.toFixed(1)}°C ·{" "}
                {race.weather.raining ? (
                  <b className="text-sky-300">RAIN {race.weather.rain_intensity}</b>
                ) : (
                  "dry"
                )}{" "}
                · {race.weather.humidity_pct.toFixed(0)}% RH
              </span>
            )}
            {health && (
              <span
                className={`rounded px-2 py-1 text-xs font-bold ${STATUS_STYLE[health.status].className}`}
                data-testid="header-health"
                title="Predictive maintenance status of our car"
              >
                {STATUS_STYLE[health.status].icon} HEALTH {STATUS_STYLE[health.status].label}
              </span>
            )}
            {strategy && strategy.recommendation.action !== "NONE" && (
              <span
                className={`rounded px-2 py-1 text-xs font-bold ${ACTION_STYLE[strategy.recommendation.action].className}`}
                data-testid="header-strategy"
                title={strategy.recommendation.headline}
              >
                {ACTION_STYLE[strategy.recommendation.action].icon} STRATEGY{" "}
                {ACTION_STYLE[strategy.recommendation.action].label}
              </span>
            )}
          </>
        )}
        <div className="ml-auto flex w-full flex-wrap items-center gap-2 lg:w-auto">
          <ScenarioSelect scenarios={scenarios} value={selected} onChange={setSelected} />
          <button
            className="rounded-lg bg-red-700 px-4 py-2 text-xs font-bold hover:bg-red-600 disabled:opacity-40"
            disabled={!selected}
            onClick={() => run(() => api.startSession({ scenario_id: selected, speed }))}
          >
            Start replay
          </button>
          <button
            className="rounded-lg border border-[#3b2b2b] bg-[#171313] px-3 py-2 text-xs hover:border-red-800 disabled:opacity-40"
            disabled={!status}
            onClick={() => run(() => api.control(status?.playing ? "pause" : "play"))}
          >
            {status?.playing ? "Pause" : "Play"}
          </button>
          <select
            aria-label="Replay speed"
            className="rounded-lg border border-[#332929] bg-[#171313] px-3 py-2 text-xs"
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
          <span className={`h-2 w-2 rounded-full ${stream.connected ? "bg-green-500" : "bg-red-500"}`} title={stream.connected ? "stream connected" : "stream disconnected"} data-testid="conn" />
          <Link href="/console" className="text-[11px] text-zinc-500 underline">
            debug console
          </Link>
        </div>
      </div>
      </header>

      {status && info && <>
        <nav role="tablist" aria-label="Race dashboard sections" className="flex gap-1 overflow-x-auto rounded-xl border border-[#282020] bg-[#0d0b0b] p-1.5">
          {SECTIONS.map((section, index) => {
            const active = activeSection === section.id;
            return <button key={section.id} type="button" role="tab" aria-controls="dashboard-panel" aria-selected={active} onClick={() => setActiveSection(section.id)} className={`min-w-[142px] flex-1 rounded-lg border px-3 py-2 text-left transition ${active ? "border-red-800/80 bg-red-950/55" : "border-transparent hover:bg-[#181313]"}`}>
              <span className={`mr-2 text-[9px] font-bold tracking-[0.15em] ${active ? "text-red-400" : "text-zinc-600"}`}>0{index + 1}</span>
              <span className={`text-xs font-semibold ${active ? "text-white" : "text-zinc-300"}`}>{section.label}</span>
            </button>;
          })}
        </nav>
        <div className="relative flex min-h-[76px] items-center justify-between overflow-hidden rounded-xl border border-[#382323] bg-[linear-gradient(100deg,rgba(60,12,12,0.55),rgba(17,14,14,0.96)_55%)] px-4 py-3 sm:px-5">
          <span aria-hidden="true" className="pointer-events-none absolute -right-1 -top-8 select-none text-[7rem] font-black italic leading-none tracking-tighter text-red-500/[0.045]">24H</span>
          <div className="relative">
            <p className="text-[9px] font-bold uppercase tracking-[0.2em] text-red-400">{info.focus_car.team} · #{focusCar}</p>
            <h2 className="mt-0.5 text-xl font-semibold tracking-tight sm:text-2xl">{SECTIONS.find((s) => s.id === activeSection)?.label}</h2>
          </div>
          <p className="relative hidden max-w-sm text-right text-xs text-zinc-400 md:block">{SECTIONS.find((s) => s.id === activeSection)?.detail}</p>
        </div>
      </>}

      {error && <div className="rounded border border-red-600 bg-red-950 p-2 text-sm">{error}</div>}
      {combined.error && <div className="rounded border border-amber-700 bg-amber-950 p-2 text-sm" role="alert">{combined.error}</div>}

      {!status && !error && (
        <>
        <section className="relative overflow-hidden rounded-2xl border border-[#382323] bg-[linear-gradient(115deg,rgba(74,14,14,0.68),rgba(17,14,14,0.96)_58%)] px-6 py-9 sm:px-10 sm:py-12">
          <span aria-hidden="true" className="pointer-events-none absolute -right-4 -top-10 select-none text-[10rem] font-black italic leading-none tracking-tighter text-red-500/[0.07] sm:text-[15rem]">24H</span>
          <div className="relative max-w-2xl">
            <p className="text-[10px] font-bold uppercase tracking-[0.3em] text-red-400">Endurance racing · live intelligence</p>
            <h2 className="mt-3 text-3xl font-semibold leading-tight tracking-tight sm:text-5xl">Every lap tells a story.<br /><span className="text-zinc-400">Find the next one.</span></h2>
            <p className="mt-4 max-w-xl text-sm leading-6 text-zinc-400">Explore real Le Mans timing with predictive car health, race strategy, and an Apex engineer grounded in the replay.</p>
            <div className="mt-6 flex flex-wrap gap-2 text-[9px] font-bold uppercase tracking-[0.16em] text-zinc-300"><span className="rounded-full border border-[#613131] bg-black/20 px-3 py-1.5">24 hour replay</span><span className="rounded-full border border-[#613131] bg-black/20 px-3 py-1.5">Live telemetry</span><span className="rounded-full border border-[#613131] bg-black/20 px-3 py-1.5">Strategy room</span></div>
          </div>
        </section>
        </>
      )}

      {!status && !error && (
        <Panel title="Guided demos">
          <p className="mb-3 text-xs text-zinc-400">Choose a short walkthrough to start a replay with a useful speed and suggested checkpoints.</p>
          <DemoGuide onStart={(scenarioId, demoSpeed) => {
            setSelected(scenarioId);
            setSpeed(demoSpeed);
            void run(() => api.startSession({ scenario_id: scenarioId, speed: demoSpeed }));
          }} />
          <p className="mt-3 text-xs text-zinc-500">Or choose a scenario from the header and press <b>Start</b> for manual control.</p>
          {selectedScenario && <p className="mt-1 text-xs text-zinc-500">{selectedScenario.description}</p>}
        </Panel>
      )}

      {status && info && (
        <section id="dashboard-panel" role="tabpanel" className="space-y-4">
          {activeSection === "overview" && <div className="space-y-4"><Panel>
            <RaceTimeline
              info={info}
              t={status.t}
              laps={laps}
              weather={weather}
              failureT={failureT}
              health={health?.history}
              onSeek={(t) => run(() => api.control("seek", t))}
            />
          </Panel>

          {frame?.failure && (
            <div className="rounded border border-red-600 bg-red-950 p-2 text-sm font-semibold">
              #{focusCar} FAILURE at {formatRaceTime(frame.failure.t)} - {frame.failure.mode}
            </div>
          )}
          </div>}

          {/* ---------------------------------------- predictive maintenance */}
          {activeSection === "vehicle" && <div className="space-y-4">
          <div className="grid gap-3 lg:grid-cols-2 2xl:grid-cols-[1.3fr_1fr_1fr]">
            <Panel title={`Predictive maintenance - #${focusCar}`} className="lg:col-span-2 2xl:col-span-1">
              <HealthPanel health={health} />
            </Panel>
            <Panel>
              <AnomalyScoreChart health={health} />
            </Panel>
            <Panel>
              <FailureForecastChart health={health} />
            </Panel>
          </div>
          <Panel title="System health - all sensors (classic thresholds)"><ChannelGrid specs={specs} channels={frame?.channels ?? null} /></Panel>
          </div>}

          {/* ---------------------------------------------------- strategy */}
          {activeSection === "strategy" && <div className="space-y-3">
          <Panel title={`Strategy call · #${focusCar}`} className="border-red-900/50 bg-[linear-gradient(115deg,rgba(45,10,10,0.46),#101010_54%)]">
            <StrategyPanel strategy={strategy} />
          </Panel>
          <Panel title={`Combined technical decision · #${focusCar}`}>
            <DecisionPanel decision={combined.decision} busy={combined.busy} onVerdict={combined.submitVerdict} />
          </Panel>
          </div>}
          {activeSection === "engineer" && <div className="grid gap-3 xl:grid-cols-[1.4fr_0.6fr]">
          <Panel title={`Apex · race engineer #${focusCar}`}>
            <EngineerPanel key={status.session_id} t={status.t} />
          </Panel>
          <aside className="rounded-xl border border-[#382323] bg-[#110d0d] p-5">
            <p className="text-[9px] font-bold uppercase tracking-[0.22em] text-red-400">Race room notes</p>
            <h3 className="mt-2 text-lg font-semibold">Your race engineer, on the pit wall.</h3>
            <p className="mt-2 text-xs leading-5 text-zinc-400">Apex follows the current replay time and uses read-only race data to explain car health, strategy, and historical evidence.</p>
            <p className="mt-5 rounded-lg border border-[#382323] bg-black/30 p-3 text-[10px] leading-4 text-zinc-500">Apex offers analysis and recommendations. It cannot alter the simulation or approve a call.</p>
          </aside>
          </div>}

          {activeSection === "strategy" && <div className="space-y-3">
          <div className="grid gap-3 lg:grid-cols-[1.2fr_0.8fr]">
            <Panel title={`Race outlook · ${info.focus_car.class} class`}>
              <div className="space-y-3">
                <RaceOutlook strategy={strategy} />
                <RivalTable strategy={strategy} />
              </div>
            </Panel>
            <Panel>
              <OutlookChart strategy={strategy} />
            </Panel>
          </div>
          </div>}

          {/* ------------------------------------------- map / car / tower */}
          {activeSection === "overview" && <div className="space-y-4">
          <div className="grid gap-3 xl:grid-cols-[1.25fr_0.8fr_1.1fr]">
            <Panel title={`${info.track.name} - live positions`}>
              <TrackMap track={track} standings={standings} focusCar={focusCar} flag={race?.flag} classFilter={null} />
            </Panel>
            <Panel title={`#${focusCar} ${info.focus_car.team}`}>
              <CarPanel frame={frame} focus={race?.focus ?? null} specs={specs} />
            </Panel>
            <Panel title="Timing">
              <TimingTower standings={standings} focusCar={focusCar} classFilter={towerClass} onClassChange={setTowerSel} />
            </Panel>
          </div>
          <Panel title="Race events"><EventLog events={events} focusCar={focusCar} /></Panel>
          </div>}

          {/* ------------------------------------------------ live charts */}
          {activeSection === "telemetry" && <div className="space-y-4">
          <div className="grid gap-3 lg:grid-cols-2 2xl:grid-cols-4">
            <Panel>
              <LiveTraceChart buffer={history.trace} version={history.version} />
            </Panel>
            {trendIds.map((id, slot) => {
              const group = TREND_GROUPS.find((g) => g.id === id)!;
              return (
                <Panel key={slot}>
                  <select
                    aria-label={`Trend chart ${slot + 1}`}
                    className="mb-1 rounded bg-zinc-800 px-1 py-0.5 text-[11px]"
                    value={id}
                    onChange={(e) => setTrendIds((ids) => ids.map((x, j) => (j === slot ? e.target.value : x)))}
                  >
                    {TREND_GROUPS.map((g) => (
                      <option key={g.id} value={g.id}>
                        {g.title}
                      </option>
                    ))}
                  </select>
                  <TrendChart buffer={history.trend} version={history.version} group={group} specs={specByName} />
                </Panel>
              );
            })}
          </div>

          {/* ---------------------------------------- lap-level analysis */}
          <div className="grid gap-3 lg:grid-cols-3">
            <Panel>
              {focusCar && <LapTimeChart lapTimes={lapTimes} standings={standings} focus={focusCar} />}
            </Panel>
            <Panel>
              <LapTrendChart laps={laps} specs={specByName} />
            </Panel>
            <Panel>
              <WeatherChart weather={weather} />
            </Panel>
          </div>
          </div>}

          {/* -------------------------------------------- health + events */}
        </section>
      )}
    </div>
  );
}
