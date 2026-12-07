import { formatGap, formatLapTime } from "@/lib/format";
import type { Standing } from "@/lib/types";

export function StandingsTable({
  standings,
  focusCar,
  classFilter,
}: {
  standings: Standing[];
  focusCar?: string;
  classFilter?: string;
}) {
  const rows = classFilter ? standings.filter((s) => s.class === classFilter) : standings;
  return (
    <div className="max-h-[520px] overflow-auto">
      <table className="w-full text-left text-xs">
        <thead className="sticky top-0 bg-zinc-950 text-zinc-400">
          <tr>
            <th className="px-1 py-1">Pos</th>
            <th className="px-1">Car</th>
            <th className="px-1">Team</th>
            <th className="px-1 text-right">Laps</th>
            <th className="px-1 text-right">Gap</th>
            <th className="px-1 text-right">Int</th>
            <th className="px-1 text-right">Last lap</th>
            <th className="px-1 text-right">Pits</th>
            <th className="px-1">State</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((s) => (
            <tr
              key={s.car}
              data-testid={`row-${s.car}`}
              className={`border-t border-zinc-800 ${
                s.car === focusCar ? "bg-red-950/60 font-semibold" : ""
              } ${s.status === "retired" ? "text-zinc-500" : ""}`}
            >
              <td className="px-1 py-0.5 tabular-nums">
                {classFilter ? s.class_position : s.position}
              </td>
              <td className="px-1">
                #{s.car} <span className="text-[10px] text-zinc-500">{s.class}</span>
              </td>
              <td className="max-w-[160px] truncate px-1" title={`${s.team} - ${s.driver}`}>
                {s.team}
              </td>
              <td className="px-1 text-right tabular-nums">{s.laps}</td>
              <td className="px-1 text-right tabular-nums">
                {formatGap(classFilter ? s.gap_to_class_leader : s.gap_to_leader)}
              </td>
              <td className="px-1 text-right tabular-nums">{formatGap(s.interval)}</td>
              <td className="px-1 text-right tabular-nums">{formatLapTime(s.last_lap_s)}</td>
              <td className="px-1 text-right tabular-nums">{s.pit_stops}</td>
              <td className="px-1">
                {s.status === "running" ? (s.in_pit ? "PIT" : "") : s.status.toUpperCase()}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
