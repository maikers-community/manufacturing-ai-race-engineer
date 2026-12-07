import { formatRaceTime } from "@/lib/format";
import { STATUS_STYLE, faultName, formatDuration, headline, leadOverClassic } from "@/lib/health";
import type { HealthAssessment } from "@/lib/types";

function Bar({ value, className }: { value: number; className: string }) {
  return (
    <div className="h-1.5 w-full rounded bg-zinc-800">
      <div className={`h-1.5 rounded ${className}`} style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }} />
    </div>
  );
}

/** Predictive maintenance summary: status, diagnosis, time to failure, explanation. */
export function HealthPanel({ health }: { health: HealthAssessment | null }) {
  if (!health) return <p className="text-sm text-zinc-500">Health model loading…</p>;
  const st = STATUS_STYLE[health.status];
  // once the car has failed there is nothing left to predict
  const p = health.car_failed ? null : health.prognosis;
  const lead = leadOverClassic(health);
  const scoreFrac = Math.log10(Math.max(health.anomaly.score, 1)) / Math.log10(health.anomaly.alert * 3);

  return (
    <div className="space-y-3 text-sm" data-testid="health-panel">
      <div className="flex items-start gap-3">
        <span
          className={`shrink-0 rounded px-2 py-1 text-sm font-bold ${st.className}`}
          data-testid="health-status"
          data-status={health.status}
        >
          {st.icon} {st.label}
        </span>
        <p className="text-zinc-200" data-testid="health-headline">
          {headline(health)}
        </p>
      </div>

      {/* anomaly score */}
      <div>
        <div className="mb-1 flex justify-between text-[11px] text-zinc-400">
          <span>Anomaly score (lap {health.lap ?? "-"})</span>
          <span className="tabular-nums">
            {health.anomaly.score.toFixed(0)} · watch {health.anomaly.watch.toFixed(0)} · alert{" "}
            {health.anomaly.alert.toFixed(0)}
          </span>
        </div>
        <Bar value={scoreFrac} className={st.bar} />
        {health.last_lap_scored === false && health.last_lap_reason && (
          <div className="mt-0.5 text-[10px] text-zinc-500">last lap not scored: {health.last_lap_reason}</div>
        )}
      </div>

      {/* prognosis */}
      {p && (
        <div className="rounded border border-red-800 bg-red-950/50 p-2" data-testid="health-prognosis">
          <div className="text-[11px] uppercase tracking-wider text-red-300">Predicted failure</div>
          <div className="text-xl font-bold tabular-nums">
            in {formatDuration(p.ttf_s)}
            <span className="ml-2 text-xs font-normal text-zinc-300">
              range {formatDuration(p.ttf_low_s)} – {formatDuration(p.ttf_high_s)}
            </span>
          </div>
          <div className="text-xs text-zinc-300">
            {p.failure_mode} · expected at {formatRaceTime(p.predicted_failure_t)} · severity{" "}
            {Math.round(p.severity * 100)}% · estimated onset {formatRaceTime(p.onset_estimate_t)}
          </div>
        </div>
      )}

      {/* diagnosis */}
      {health.diagnosis.length > 0 && (
        <div data-testid="health-diagnosis">
          <div className="mb-1 text-[11px] uppercase tracking-wider text-zinc-400">Most likely cause</div>
          <ul className="space-y-1">
            {health.diagnosis.slice(0, 3).map((d) => (
              <li key={d.fault}>
                <div className="flex justify-between text-xs">
                  <span title={d.description}>
                    {faultName(d.fault)}
                    {!d.causes_failure && <span className="ml-1 text-sky-300">(sensor)</span>}
                  </span>
                  <span className="tabular-nums text-zinc-300">{Math.round(d.probability * 100)}%</span>
                </div>
                <Bar value={d.probability} className="bg-zinc-300" />
              </li>
            ))}
            <li className="flex justify-between text-[11px] text-zinc-500">
              <span>Unknown pattern</span>
              <span className="tabular-nums">{Math.round(health.unknown_probability * 100)}%</span>
            </li>
          </ul>
        </div>
      )}

      {/* why: biggest deviations from the healthy model */}
      {health.status !== "ok" && health.contributors.length > 0 && (
        <div>
          <div className="mb-1 text-[11px] uppercase tracking-wider text-zinc-400">Why - deviation from healthy model</div>
          <table className="w-full text-xs" data-testid="health-contributors">
            <thead className="text-zinc-500">
              <tr>
                <th className="text-left font-normal">sensor (lap avg)</th>
                <th className="text-right font-normal">actual</th>
                <th className="text-right font-normal">expected</th>
                <th className="text-right font-normal">σ</th>
              </tr>
            </thead>
            <tbody className="tabular-nums">
              {health.contributors.slice(0, 5).map((c) => (
                <tr key={c.channel}>
                  <td>{c.label}</td>
                  <td className="text-right">
                    {c.actual.toFixed(2)} {c.unit}
                  </td>
                  <td className="text-right text-zinc-400">{c.expected.toFixed(2)}</td>
                  <td className={`text-right ${Math.abs(c.z) > 10 ? "font-bold text-orange-300" : ""}`}>
                    {c.z > 0 ? "+" : ""}
                    {c.z.toFixed(1)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* comparison with classic thresholds */}
      <div className="border-t border-zinc-800 pt-2 text-[11px] text-zinc-400" data-testid="health-classic">
        <div>
          Classic thresholds: <b className="text-zinc-200">{health.classic.level.toUpperCase()}</b>
          {health.classic.first_alarm_t != null && <> · first alarm {formatRaceTime(health.classic.first_alarm_t)}</>}
        </div>
        {health.episode?.first_warning_t != null && <div>{lead.text}</div>}
        <div className="text-zinc-600">
          Model trained on {health.model.trained_on ?? "?"} · uses telemetry + timing only, never the hidden fault truth
        </div>
      </div>
    </div>
  );
}
