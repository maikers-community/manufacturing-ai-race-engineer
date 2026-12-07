"use client";

const DEMOS = [
  {
    id: "lm24-cooling-leak-sc",
    title: "Protect the cooling system",
    speed: 60,
    summary: "Follow an early leak warning into a real safety car and compare the repair call.",
    steps: "Watch Predictive maintenance, then review Combined decision and the engineer’s risk explanation.",
  },
  {
    id: "lm24-strategy-fcy",
    title: "Use the FCY pit window",
    speed: 30,
    summary: "See how a full-course yellow changes the pit recommendation for the #2 Cadillac.",
    steps: "Check the Strategy recommendation and compare pit-loss options as the FCY arrives.",
  },
  {
    id: "lm24-baseline",
    title: "Explore a clean race",
    speed: 120,
    summary: "Compare normal telemetry, timing, weather, and race strategy with no injected fault.",
    steps: "Use the charts, track map, and Apex engineer to explore what healthy operation looks like.",
  },
];

export function DemoGuide({ onStart }: { onStart: (scenarioId: string, speed: number) => void }) {
  return (
    <div className="grid gap-2 md:grid-cols-3" data-testid="demo-guide">
      {DEMOS.map((demo) => (
        <article key={demo.id} className="rounded border border-zinc-800 bg-zinc-950/60 p-3">
          <h3 className="text-sm font-semibold text-zinc-100">{demo.title}</h3>
          <p className="mt-1 text-xs text-zinc-400">{demo.summary}</p>
          <p className="mt-2 text-[11px] text-zinc-500">{demo.steps}</p>
          <button
            type="button"
            className="mt-3 rounded-lg bg-red-800 px-3 py-1.5 text-xs font-semibold transition hover:bg-red-700"
            onClick={() => onStart(demo.id, demo.speed)}
          >
            Start demo at {demo.speed}×
          </button>
        </article>
      ))}
    </div>
  );
}
