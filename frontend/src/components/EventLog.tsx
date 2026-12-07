import { formatRaceTime } from "@/lib/format";
import type { RaceEvent } from "@/lib/types";

const TYPE_CLASS: Record<string, string> = {
  failure: "text-red-400 font-semibold",
  flag: "text-yellow-300",
  weather: "text-sky-300",
  retired: "text-orange-300",
  pit_in: "text-zinc-300",
  pit_out: "text-zinc-300",
  driver_change: "text-violet-300",
  lap: "text-zinc-500",
};

export function EventLog({ events, focusCar }: { events: RaceEvent[]; focusCar?: string }) {
  if (!events.length) return <p className="text-sm text-zinc-500">No events yet.</p>;
  return (
    <ul className="max-h-[320px] space-y-0.5 overflow-auto font-mono text-xs">
      {events.map((e, i) => (
        <li
          key={`${e.t}-${e.type}-${e.car}-${i}`}
          className={`${TYPE_CLASS[e.type] ?? ""} ${e.car === focusCar ? "font-semibold" : ""}`}
        >
          <span className="text-zinc-500">{formatRaceTime(e.t)}</span> {e.message}
        </li>
      ))}
    </ul>
  );
}
