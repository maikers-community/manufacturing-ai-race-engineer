import { useMemo } from "react";
import { MAP_LABELS, classColor, pathBetween, pointAt, viewBoxFor } from "@/lib/track";
import type { Standing, TrackInfo } from "@/lib/types";

const SECTOR_COLORS = ["#52525b", "#71717a", "#52525b"];

export function TrackMap({
  track,
  standings,
  focusCar,
  flag,
  classFilter,
}: {
  track: TrackInfo | null;
  standings: Standing[];
  focusCar?: string;
  flag?: string;
  classFilter?: string | null;
}) {
  const geom = useMemo(() => {
    if (!track || !track.centerline.length) return null;
    const pts = track.centerline;
    const L = track.length_m;
    const [b1, b2] = track.sector_bounds_m;
    const vb = viewBoxFor(pts);
    return {
      vb,
      L,
      sectors: [
        pathBetween(pts, 0, b1, L),
        pathBetween(pts, b1, b2, L),
        pathBetween(pts, b2, L, L),
      ],
      sectorStarts: [0, b1, b2].map((d) => pointAt(pts, d, L)),
      labels: track.labels
        .filter((l) => MAP_LABELS.has(l.name))
        .map((l) => ({ ...l, p: pointAt(pts, l.dist_m, L) })),
      pit: track.pit_lane.map((w) =>
        w.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${(-y).toFixed(1)}`).join(""),
      ),
      stroke: vb.width / 110,
    };
  }, [track]);

  if (!track) return <p className="text-sm text-zinc-500">Loading track…</p>;
  if (!geom) return <p className="text-sm text-zinc-500">No geometry available for this track.</p>;

  const neutral = flag === "SF" || flag === "SC" || flag === "FCY";
  const onTrack = standings.filter(
    (s) => s.track_distance_m != null && !s.in_pit && s.status === "running",
  );
  const inPit = standings.filter((s) => s.in_pit && s.status === "running");
  const visible = classFilter ? onTrack.filter((s) => s.class === classFilter || s.car === focusCar) : onTrack;
  const focus = onTrack.find((s) => s.car === focusCar);
  const { vb, stroke } = geom;
  const r = vb.width / 85;

  return (
    <div className="relative" data-testid="track-map">
      <svg
        viewBox={`${vb.minX} ${vb.minY} ${vb.width} ${vb.height}`}
        className={`w-full rounded ${neutral ? "ring-2 ring-yellow-400" : ""}`}
        style={{ maxHeight: 520 }}
        role="img"
        aria-label={`${track.name} map`}
      >
        {geom.pit.map((d, i) => (
          <path key={`pit${i}`} d={d} fill="none" stroke="#3f3f46" strokeWidth={stroke * 0.6} strokeDasharray={`${stroke * 2} ${stroke}`} />
        ))}
        {geom.sectors.map((d, i) => (
          <path key={i} d={d} fill="none" stroke={SECTOR_COLORS[i]} strokeWidth={stroke * 1.8} strokeLinejoin="round" strokeLinecap="round" />
        ))}
        {geom.sectorStarts.map(([x, y], i) => (
          <g key={`s${i}`}>
            <circle cx={x} cy={y} r={r * 0.55} fill={i === 0 ? "#f4f4f5" : "#a1a1aa"} />
            <text x={x + r} y={y - r} fontSize={r * 2} fill="#d4d4d8">
              {i === 0 ? "S/F" : `S${i + 1}`}
            </text>
          </g>
        ))}
        {geom.labels.map((l) => (
          <text key={l.name} x={l.p[0] + r * 1.4} y={l.p[1] + r * 0.6} fontSize={r * 2.1} fill="#a1a1aa">
            {l.name.replace(/^(Virage|Chicane) (de |d')?/, "")}
          </text>
        ))}
        {visible
          .filter((s) => s.car !== focusCar)
          .map((s) => {
            const [x, y] = pointAt(track.centerline, s.track_distance_m!, geom.L);
            return (
              <circle key={s.car} data-testid={`car-${s.car}`} cx={x} cy={y} r={r * 0.8} fill={classColor(s.class)} stroke="#09090b" strokeWidth={stroke * 0.3}>
                <title>{`#${s.car} ${s.team} (P${s.class_position} ${s.class})`}</title>
              </circle>
            );
          })}
        {focus && (() => {
          const [x, y] = pointAt(track.centerline, focus.track_distance_m!, geom.L);
          return (
            <g data-testid={`car-${focus.car}`}>
              <circle cx={x} cy={y} r={r * 1.5} fill="#38bdf8" stroke="#f4f4f5" strokeWidth={stroke * 0.5} />
              <text x={x + r * 1.8} y={y + r * 0.6} fontSize={r * 2} fontWeight="bold" fill="#f4f4f5">
                #{focus.car}
              </text>
            </g>
          );
        })()}
      </svg>
      {neutral && (
        <div className="absolute left-2 top-2 rounded bg-yellow-400 px-2 py-0.5 text-xs font-bold text-black">
          {flag === "FCY" ? "FULL COURSE YELLOW" : "SAFETY CAR"}
        </div>
      )}
      <div className="mt-1 flex flex-wrap items-center gap-3 text-[11px] text-zinc-400">
        {["HYPERCAR", "LMP2", "LMGT3"].map((c) => (
          <span key={c} className="flex items-center gap-1">
            <span className="inline-block h-2 w-2 rounded-full" style={{ background: classColor(c) }} />
            {c}
          </span>
        ))}
        <span data-testid="in-pit">
          In pit: {inPit.length ? inPit.map((s) => `#${s.car}`).join(" ") : "-"}
        </span>
      </div>
      {track.attribution && <div className="text-[10px] text-zinc-600">{track.attribution}</div>}
    </div>
  );
}
