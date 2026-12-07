import { formatValue, thresholdLevel } from "@/lib/format";
import type { ChannelSpec } from "@/lib/types";

const GROUP_ORDER = [
  "driving",
  "engine",
  "gearbox",
  "chassis",
  "hybrid",
  "brakes",
  "tyres",
  "energy",
  "environment",
];

const LEVEL_CLASS = {
  ok: "border-zinc-700 bg-zinc-900",
  warn: "border-amber-500 bg-amber-950/60",
  alarm: "border-red-500 bg-red-950/70",
} as const;

export function ChannelGrid({
  specs,
  channels,
}: {
  specs: ChannelSpec[];
  channels: Record<string, number> | null;
}) {
  if (!channels) return <p className="text-sm text-zinc-400">Waiting for telemetry…</p>;
  const groups = GROUP_ORDER.map((g) => ({
    group: g,
    items: specs.filter((s) => s.group === g && s.name in channels),
  })).filter((g) => g.items.length);

  return (
    <div className="space-y-3">
      {groups.map(({ group, items }) => (
        <section key={group}>
          <h3 className="mb-1 text-xs font-semibold uppercase tracking-wider text-zinc-400">
            {group}
          </h3>
          <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3 lg:grid-cols-4">
            {items.map((spec) => {
              const v = channels[spec.name];
              const level = thresholdLevel(spec, v);
              return (
                <div
                  key={spec.name}
                  data-testid={`ch-${spec.name}`}
                  data-level={level}
                  className={`rounded border px-2 py-1 ${LEVEL_CLASS[level]}`}
                >
                  <div className="truncate text-[11px] text-zinc-400" title={spec.label}>
                    {spec.label}
                  </div>
                  <div className="font-mono text-sm tabular-nums">
                    {formatValue(v, spec.unit)}{" "}
                    <span className="text-[11px] text-zinc-500">{spec.unit}</span>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      ))}
    </div>
  );
}
