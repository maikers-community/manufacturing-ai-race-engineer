"use client";

import { useEffect, useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import type { Scenario } from "@/lib/types";

export function ScenarioSelect({
  scenarios,
  value,
  onChange,
}: {
  scenarios: Scenario[];
  value: string;
  onChange: (scenarioId: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [activeIndex, setActiveIndex] = useState(0);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const optionRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const selectedIndex = Math.max(0, scenarios.findIndex((scenario) => scenario.id === value));
  const selected = scenarios[selectedIndex];

  useEffect(() => {
    if (!open) return;
    optionRefs.current[activeIndex]?.focus();
  }, [open, activeIndex]);

  useEffect(() => {
    if (!open) return;
    const closeOutside = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", closeOutside);
    return () => document.removeEventListener("pointerdown", closeOutside);
  }, [open]);

  function show(index = selectedIndex) {
    setActiveIndex(index);
    setOpen(true);
  }

  function handleOptionKeyDown(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      setActiveIndex((index + (event.key === "ArrowDown" ? 1 : scenarios.length - 1)) % scenarios.length);
    } else if (event.key === "Home" || event.key === "End") {
      event.preventDefault();
      setActiveIndex(event.key === "Home" ? 0 : scenarios.length - 1);
    } else if (event.key === "Escape") {
      event.preventDefault();
      setOpen(false);
      triggerRef.current?.focus();
    } else if (event.key === "Tab") {
      setOpen(false);
    } else if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      onChange(scenarios[index].id);
      setOpen(false);
      triggerRef.current?.focus();
    }
  }

  return (
    <div className="relative min-w-0 flex-1 sm:w-[260px] sm:flex-none" ref={rootRef}>
      <button
        ref={triggerRef}
        type="button"
        aria-label="Scenario"
        aria-haspopup="listbox"
        aria-expanded={open}
        disabled={scenarios.length === 0}
        onClick={() => (open ? setOpen(false) : show())}
        onKeyDown={(event) => {
          if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            event.preventDefault();
            show(selectedIndex);
          }
        }}
        className="group flex w-full items-center justify-between gap-3 rounded-lg border border-[#3b2b2b] bg-[#171313] px-3.5 py-2.5 text-left text-xs text-zinc-100 shadow-inner shadow-black/20 transition hover:border-red-900/80 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-red-700 disabled:opacity-50"
      >
        <span className="min-w-0 truncate">{selected?.name ?? "Loading scenarios…"}</span>
        <svg aria-hidden="true" viewBox="0 0 16 16" className={`h-3.5 w-3.5 shrink-0 text-zinc-500 transition group-hover:text-red-300 ${open ? "rotate-180" : ""}`} fill="none">
          <path d="m3.5 6 4.5 4 4.5-4" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </button>

      {open && scenarios.length > 0 && (
        <div className="absolute left-0 top-[calc(100%+8px)] z-50 w-[min(380px,calc(100vw-32px))] overflow-hidden rounded-xl border border-[#493030] bg-[#100d0d] shadow-[0_20px_60px_rgba(0,0,0,0.75)] ring-1 ring-white/[0.03]">
          <div className="flex items-center justify-between border-b border-[#302121] px-3.5 py-2.5">
            <span className="text-[9px] font-bold uppercase tracking-[0.18em] text-red-400">Select race scenario</span>
            <span className="font-mono text-[10px] text-zinc-600">{String(scenarios.length).padStart(2, "0")}</span>
          </div>
          <div role="listbox" aria-label="Race scenarios" className="max-h-[min(60vh,420px)] overflow-y-auto p-1.5">
            {scenarios.map((scenario, index) => {
              const isSelected = scenario.id === value;
              return (
                <button
                  key={scenario.id}
                  ref={(element) => { optionRefs.current[index] = element; }}
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  onFocus={() => setActiveIndex(index)}
                  onKeyDown={(event) => handleOptionKeyDown(event, index)}
                  onClick={() => {
                    onChange(scenario.id);
                    setOpen(false);
                    triggerRef.current?.focus();
                  }}
                  className={`flex w-full items-start gap-3 rounded-lg border px-3 py-2.5 text-left transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-red-700 ${isSelected ? "border-red-900/70 bg-[linear-gradient(100deg,rgba(75,13,13,0.65),rgba(35,15,15,0.65))]" : "border-transparent hover:border-[#392727] hover:bg-[#1b1414]"}`}
                >
                  <span className={`mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full ${isSelected ? "bg-red-400 shadow-[0_0_8px_rgba(248,113,113,0.7)]" : "bg-zinc-700"}`} />
                  <span className="min-w-0 flex-1">
                    <span className={`block text-xs font-medium leading-4 ${isSelected ? "text-white" : "text-zinc-200"}`}>{scenario.name}</span>
                    <span className="mt-1 block text-[10px] leading-4 text-zinc-500">{scenario.description}</span>
                  </span>
                  {isSelected && <span className="mt-0.5 text-[9px] font-bold uppercase tracking-wider text-red-300">Selected</span>}
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
