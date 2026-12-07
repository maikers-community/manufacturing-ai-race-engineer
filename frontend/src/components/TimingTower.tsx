import { StandingsTable } from "@/components/StandingsTable";
import { classColor } from "@/lib/track";
import type { Standing } from "@/lib/types";

const CLASSES = ["HYPERCAR", "LMP2", "LMGT3"];

export function TimingTower({
  standings,
  focusCar,
  classFilter,
  onClassChange,
}: {
  standings: Standing[];
  focusCar?: string;
  classFilter: string | null;
  onClassChange: (cls: string | null) => void;
}) {
  const present = CLASSES.filter((c) => standings.some((s) => s.class === c));
  return (
    <div data-testid="timing-tower">
      <div className="mb-2 flex flex-wrap gap-1">
        {[null, ...present].map((c) => (
          <button
            key={c ?? "all"}
            onClick={() => onClassChange(c)}
            className={`rounded px-2 py-0.5 text-[11px] font-semibold ${
              classFilter === c ? "bg-zinc-200 text-black" : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
            }`}
            style={c ? { borderLeft: `3px solid ${classColor(c)}` } : undefined}
          >
            {c ?? "ALL"} {c ? `(${standings.filter((s) => s.class === c).length})` : ""}
          </button>
        ))}
      </div>
      <StandingsTable standings={standings} focusCar={focusCar} classFilter={classFilter ?? undefined} />
    </div>
  );
}
