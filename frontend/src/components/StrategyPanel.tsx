import { formatRaceTime } from "@/lib/format";
import {
  ACTION_STYLE,
  formatDelta,
  gapText,
  intervalGeometry,
  pct,
  pitWindowText,
  rivalsToShow,
} from "@/lib/strategy";
import type { StrategyAssessment } from "@/lib/types";

/** The recommendation, its reasons and the ranked pit options with their outcome ranges. */
export function StrategyPanel({ strategy }: { strategy: StrategyAssessment | null }) {
  if (!strategy) return <p className="text-sm text-zinc-500">Strategy engine loading…</p>;
  const rec = strategy.recommendation;
  const st = ACTION_STYLE[rec.action];
  const geo = intervalGeometry(strategy.options);
  const chosen = rec.option_id;

  return (
    <div className="space-y-3 text-sm" data-testid="strategy-panel">
      <div className="flex items-start gap-3">
        <span
          className={`shrink-0 rounded px-2 py-1 text-sm font-bold ${st.className}`}
          data-testid="strategy-action"
          data-action={rec.action}
        >
          {st.icon} {st.label}
        </span>
        <div>
          <p className="text-zinc-100" data-testid="strategy-headline">
            {rec.headline}
          </p>
          {rec.confidence != null && (
            <p className="text-[11px] text-zinc-400">
              confidence {pct(rec.confidence)} · {strategy.model.samples} simulated futures ·{" "}
              {rec.advisory ?? "Advisory only."}
            </p>
          )}
        </div>
      </div>

      {rec.reasons.length > 0 && (
        <ul className="list-disc space-y-0.5 pl-5 text-xs text-zinc-300" data-testid="strategy-reasons">
          {rec.reasons.map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ul>
      )}

      {strategy.options.length > 0 && (
        <div>
          <div className="mb-1 flex justify-between text-[11px] text-zinc-400">
            <span>Options - time vs the plan at the horizon (bar = 80% of futures, tick = mean)</span>
            <span className="tabular-nums">
              {formatDelta(geo.min)} … {formatDelta(geo.max)}
            </span>
          </div>
          <table className="w-full text-xs" data-testid="strategy-options">
            <thead className="text-zinc-500">
              <tr>
                <th className="text-left font-normal">option</th>
                <th className="w-[38%] font-normal" />
                <th className="text-right font-normal">mean</th>
                <th className="text-right font-normal">better</th>
                <th className="text-right font-normal" title="expected class position at the horizon">
                  pos
                </th>
              </tr>
            </thead>
            <tbody className="tabular-nums">
              {strategy.options.map((o, i) => {
                const g = geo.rows[i];
                const isChosen = o.id === chosen;
                return (
                  <tr key={o.id} className={isChosen ? "bg-zinc-800/70" : ""} data-chosen={isChosen || undefined}>
                    <td className={`py-0.5 pr-2 ${isChosen ? "font-semibold text-white" : "text-zinc-300"}`}>
                      {isChosen && "★ "}
                      {o.label}
                    </td>
                    <td className="py-0.5">
                      <div className="relative h-3 rounded bg-zinc-800">
                        <div className="absolute top-0 h-3 w-px bg-zinc-500" style={{ left: `${geo.zero}%` }} />
                        {o.id !== "plan" && (
                          <>
                            <div
                              className="absolute top-1 h-1 rounded bg-red-500/75"
                              style={{ left: `${g.left}%`, width: `${g.width}%` }}
                            />
                            <div className="absolute top-0 h-3 w-0.5 bg-white" style={{ left: `${g.mean}%` }} />
                          </>
                        )}
                      </div>
                    </td>
                    <td className="py-0.5 text-right">{o.id === "plan" ? "plan" : formatDelta(o.delta_s.mean)}</td>
                    <td className="py-0.5 text-right">{o.id === "plan" ? "-" : pct(o.p_better)}</td>
                    <td className="py-0.5 text-right">P{o.expected_position.toFixed(1)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      <details className="text-[11px] text-zinc-500" data-testid="strategy-assumptions">
        <summary className="cursor-pointer">Assumptions and data sources</summary>
        <ul className="mt-1 list-disc space-y-0.5 pl-5">
          {strategy.assumptions.map((a) => (
            <li key={a}>{a}</li>
          ))}
        </ul>
      </details>
    </div>
  );
}

function Tile({ label, value, sub, testId }: { label: string; value: string; sub?: string; testId?: string }) {
  return (
    <div className="rounded border border-zinc-800 bg-zinc-950/60 p-2" data-testid={testId}>
      <div className="text-[10px] uppercase tracking-wider text-zinc-500">{label}</div>
      <div className="text-base font-semibold tabular-nums text-zinc-100">{value}</div>
      {sub && <div className="text-[11px] text-zinc-400">{sub}</div>}
    </div>
  );
}

/** Race situation: what a stop costs now, chance of SC/FCY and rain, our energy window. */
export function RaceOutlook({ strategy }: { strategy: StrategyAssessment | null }) {
  if (!strategy) return null;
  const s = strategy.situation;
  const n = s.neutralisation;
  const kind = s.flag_kind === "SC" || s.flag_kind === "FCY" ? s.flag_kind : "green";
  const loss = s.pit_loss_s[kind];
  const f = strategy.focus;
  return (
    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4" data-testid="race-outlook">
      <Tile
        testId="outlook-pitloss"
        label={`Pit loss now · ${kind === "green" ? "green" : kind}`}
        value={`${Math.round(loss.median)}s`}
        sub={`green ${Math.round(s.pit_loss_s.green.median)}s · FCY ${Math.round(s.pit_loss_s.FCY.median)}s · SC ${Math.round(
          s.pit_loss_s.SC.median,
        )}s`}
      />
      <Tile
        testId="outlook-neutral"
        label={n.current ? `${n.current} running` : "SC / FCY next 30 min"}
        value={n.current ? `~${Math.round((n.expected_remaining_s ?? 0) / 60)} min left` : pct(n.prob_within["1800"]?.any)}
        sub={`next hour ${pct(n.prob_within["3600"]?.any)} · this race ${n.observed.SC} SC, ${n.observed.FCY} FCY`}
      />
      <Tile
        testId="outlook-rain"
        label={s.rain.raining_now ? "Raining now" : "Rain next hour"}
        value={pct(s.rain.p_rain_within["3600"])}
        sub={`30 min ${pct(s.rain.p_rain_within["1800"])} · 2 h ${pct(s.rain.p_rain_within["7200"])} · forecast ${formatRaceTime(
          s.rain.issued_t,
        )}`}
      />
      <Tile
        testId="outlook-energy"
        label={`#${f.car} energy`}
        value={f.laps_left != null ? `${f.laps_left.toFixed(1)} laps` : "-"}
        sub={
          f.energy_pct != null
            ? `${f.energy_pct.toFixed(0)}% · stint lap ${f.stint_laps} · tyres ${f.tyre_age_laps} laps ${f.compound?.toLowerCase()}`
            : f.status
        }
      />
    </div>
  );
}

/** Rivals: where they are, their pace and when they are predicted to stop. */
export function RivalTable({ strategy }: { strategy: StrategyAssessment | null }) {
  if (!strategy) return null;
  const focus = strategy.focus.car;
  const rows = rivalsToShow(strategy.rivals, focus);
  return (
    <table className="w-full text-xs" data-testid="rival-table">
      <thead className="text-zinc-500">
        <tr>
          <th className="text-left font-normal">P</th>
          <th className="text-left font-normal">car</th>
          <th className="text-right font-normal">gap</th>
          <th className="text-right font-normal">pace</th>
          <th className="text-right font-normal">stint</th>
          <th className="text-right font-normal" title="energy-based prediction, assuming green-flag pace from now">
            predicted stop
          </th>
        </tr>
      </thead>
      <tbody className="tabular-nums">
        {rows.map((r) => {
          const me = r.car === focus;
          return (
            <tr key={r.car} className={me ? "bg-zinc-800/70 font-semibold text-white" : "text-zinc-300"}>
              <td>{r.position}</td>
              <td title={r.team}>
                #{r.car} <span className="text-zinc-500">{r.manufacturer}</span>
              </td>
              <td className="text-right">{gapText(r.gap_s, me)}</td>
              <td className="text-right">{r.pace_s.toFixed(1)}s</td>
              <td className="text-right">{r.stint_laps} laps</td>
              <td className={`text-right ${r.in_pit ? "text-sky-300" : ""}`}>{pitWindowText(r)}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
