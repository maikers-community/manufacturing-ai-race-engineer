import { formatRaceTime } from "@/lib/format";
import { ACTION_STYLE, formatDelta, pct } from "@/lib/strategy";
import type { CombinedDecision } from "@/lib/types";

/** Combined technical and race strategy proposal, with an explicit human verdict. */
export function DecisionPanel({
  decision,
  busy = false,
  onVerdict,
}: {
  decision: CombinedDecision | null;
  busy?: boolean;
  onVerdict: (verdict: "approved" | "rejected") => void;
}) {
  if (!decision) return <p className="text-sm text-zinc-500">Combined decision loading…</p>;
  const action = ACTION_STYLE[decision.action];
  return (
    <div className="space-y-3 text-sm" data-testid="decision-panel">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <span className={`rounded px-2 py-1 text-xs font-bold ${action.className}`} data-testid="decision-action">
            {action.label}
          </span>
          <p className="mt-2 text-zinc-100" data-testid="decision-headline">{decision.headline}</p>
          <p className="text-[11px] text-zinc-400">
            {decision.driver === "technical" ? "Technical risk drives this call" : "Strategy drives this call"}
            {decision.agrees_with_strategy ? " · agrees with strategy" : " · overrides strategy"}
            {decision.confidence != null ? ` · ${pct(decision.confidence)} confidence` : ""}
          </p>
        </div>
        {decision.requires_approval ? (
          <div className="flex gap-2" aria-label="Decision approval">
            <button disabled={busy} onClick={() => onVerdict("approved")} className="rounded bg-green-800 px-3 py-1 text-xs font-semibold disabled:opacity-50">Approve</button>
            <button disabled={busy} onClick={() => onVerdict("rejected")} className="rounded bg-red-900 px-3 py-1 text-xs font-semibold disabled:opacity-50">Reject</button>
          </div>
        ) : <span className="text-xs text-zinc-500">No approval needed</span>}
      </div>
      {decision.approval && (
        <p className="text-xs text-zinc-300" data-testid="decision-verdict">
          Latest verdict: <b>{decision.approval.verdict}</b>{decision.approval.note ? ` — ${decision.approval.note}` : ""}
        </p>
      )}
      {decision.repair && (
        <p className="rounded bg-zinc-950/70 p-2 text-xs text-amber-200" data-testid="decision-repair">
          {decision.repair.label} {decision.repair.at}{decision.repair.extra_s > 0 ? ` (+${Math.round(decision.repair.extra_s)}s)` : ""}
        </p>
      )}
      {decision.reasons.length > 0 && (
        <ul className="list-disc space-y-0.5 pl-5 text-xs text-zinc-300" data-testid="decision-reasons">
          {decision.reasons.map((reason, i) => <li key={`${i}-${reason}`}>{reason}</li>)}
        </ul>
      )}
      {decision.options.length > 0 && (
        <div className="overflow-x-auto">
          <table className="w-full text-xs" data-testid="decision-options">
            <thead className="text-zinc-500"><tr><th className="text-left font-normal">Option</th><th className="text-right font-normal">Stop</th><th className="text-right font-normal">Strategy</th><th className="text-right font-normal">Failure risk</th><th className="text-right font-normal">Expected</th></tr></thead>
            <tbody className="tabular-nums">
              {decision.options.map((o) => <tr key={o.id} data-chosen={decision.chosen_option === o.id || undefined} className={decision.chosen_option === o.id ? "bg-zinc-800/70 text-white" : "text-zinc-300"}>
                <td className="py-1 pr-2">{o.label}</td>
                <td className="text-right">{o.stop_t == null ? "—" : `${formatRaceTime(o.stop_t)} · lap ${o.box_lap}`}</td>
                <td className="text-right">{formatDelta(o.strategy_delta_s)}</td>
                <td className="text-right">{pct(o.p_fail_before_stop)} · {Math.round(o.risk_s)}s</td>
                <td className="text-right">{formatDelta(o.expected_s)}</td>
              </tr>)}
            </tbody>
          </table>
        </div>
      )}
      <details className="text-[11px] text-zinc-500" data-testid="decision-assumptions">
        <summary className="cursor-pointer">Cost model assumptions</summary>
        <ul className="mt-1 list-disc space-y-0.5 pl-5">{decision.assumptions.map((a) => <li key={a}>{a}</li>)}</ul>
      </details>
      <p className="text-[10px] text-zinc-500">{decision.advisory}</p>
    </div>
  );
}
