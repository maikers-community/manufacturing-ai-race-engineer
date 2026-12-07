"use client";

import { type FormEvent, useEffect, useState } from "react";
import { api } from "@/lib/api";
import { formatRaceTime } from "@/lib/format";
import type { AgentReadiness, EngineerSource } from "@/lib/types";

type Message = {
  role: "user" | "model";
  content: string;
  t: number;
  feedbackId?: string;
  feedback?: "helpful" | "unhelpful";
  sources?: EngineerSource[];
  error?: boolean;
};

const EXAMPLES = [
  "What is happening with our car right now?",
  "Should we pit now? Explain the risks.",
  "How have safety-car pit stops compared historically?",
];

const ENGINEER_NAME = "Apex";

export function EngineerPanel({ t }: { t: number }) {
  const [readiness, setReadiness] = useState<AgentReadiness | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const refresh = () => api.agentStatus().then((value) => active && setReadiness(value)).catch(() => {
      if (active) setError("Could not check OpenAI configuration. Is the backend running?");
    });
    void refresh();
    const id = setInterval(refresh, 15000);
    return () => { active = false; clearInterval(id); };
  }, []);

  async function ask(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const message = input.trim();
    if (!message || busy || !readiness?.enabled) return;
    const prior = messages.filter((m) => !m.error).slice(-10);
    setInput("");
    setError(null);
    setBusy(true);
    setMessages((items) => [...items, { role: "user", content: message, t }]);
    try {
      const result = await api.askEngineer({
        message,
        t,
        history: prior.map(({ role, content }) => ({ role, content })),
      });
      setMessages((items) => [...items, {
        role: "model", content: result.answer, t: result.as_of_seconds,
        sources: result.sources, feedbackId: result.feedback_id,
      }]);
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function rateAnswer(item: Message, rating: "helpful" | "unhelpful") {
    if (!item.feedbackId || item.feedback) return;
    try {
      await api.rateEngineerAnswer({ feedback_id: item.feedbackId, rating });
      setMessages((items) => items.map((message) => message.feedbackId === item.feedbackId
        ? { ...message, feedback: rating } : message));
    } catch (reason) {
      setError((reason as Error).message);
    }
  }

  return (
    <div className="space-y-3" data-testid="engineer-panel">
      <div className="flex items-center justify-between text-[11px] text-zinc-400">
        <span>Race context: {formatRaceTime(t)} · read-only analysis</span>
        {readiness && <span data-testid="engineer-model">{readiness.enabled ? readiness.model : "OpenAI not configured"}</span>}
      </div>
      {!readiness?.enabled && (
        <p className="rounded border border-amber-800 bg-amber-950/50 p-2 text-xs text-amber-200" data-testid="engineer-unavailable">
          Add <code>OPENAI_API_KEY</code> to <code>backend/.env</code> and restart the backend to chat with {ENGINEER_NAME}.
        </p>
      )}
      <article className="rounded-lg border border-red-950/80 bg-[linear-gradient(110deg,rgba(52,12,12,0.42),rgba(12,10,10,0.9))] p-3" data-testid="engineer-welcome">
        <header className="mb-1 flex items-center justify-between text-[10px] uppercase tracking-wide text-red-300">
          <span>{ENGINEER_NAME} · Race engineer</span>
          <time>{formatRaceTime(t)}</time>
        </header>
        <p className="text-sm leading-5 text-zinc-200">I’m {ENGINEER_NAME}, your race engineer. I’m following this replay live. Ask me about the car, pit timing, rivals, or race history.</p>
      </article>
      {messages.length > 0 && (
        <div className="max-h-96 space-y-3 overflow-y-auto" aria-live="polite" data-testid="engineer-messages">
          {messages.map((item, index) => (
            <article key={`${index}-${item.t}`} className={`rounded p-2 ${item.role === "user" ? "ml-8 bg-zinc-800" : "mr-4 bg-zinc-950/70"}`}>
              <header className="mb-1 flex justify-between text-[10px] uppercase tracking-wide text-zinc-500">
                <span>{item.role === "user" ? "You" : ENGINEER_NAME}</span>
                <time>{formatRaceTime(item.t)}</time>
              </header>
              <p className="whitespace-pre-wrap text-sm text-zinc-200">{item.content}</p>
              {item.sources && item.sources.length > 0 && (
                <details className="mt-2 text-[10px] text-zinc-500">
                  <summary className="cursor-pointer">Sources ({item.sources.length})</summary>
                  <ul className="mt-1 list-disc pl-4">{item.sources.map((source) => <li key={source.id}>{source.label} <span className="font-mono">[{source.id}]</span></li>)}</ul>
                </details>
              )}
              {item.role === "model" && item.feedbackId && (
                <div className="mt-2 flex items-center gap-2 text-[10px] text-zinc-500" aria-label="Rate this answer">
                  {item.feedback ? (
                    <span role="status">Thanks for the feedback.</span>
                  ) : (
                    <>
                      <span>Was this useful?</span>
                      <button type="button" className="rounded border border-zinc-700 px-2 py-1 hover:bg-zinc-800" aria-label="Mark answer helpful" onClick={() => void rateAnswer(item, "helpful")}>Helpful</button>
                      <button type="button" className="rounded border border-zinc-700 px-2 py-1 hover:bg-zinc-800" aria-label="Mark answer unhelpful" onClick={() => void rateAnswer(item, "unhelpful")}>Not useful</button>
                    </>
                  )}
                </div>
              )}
            </article>
          ))}
          {busy && <p className="text-xs text-zinc-500" role="status">Checking live telemetry and race history…</p>}
        </div>
      )}
      {error && <p className="text-xs text-red-300" role="alert">{error}</p>}
      <div className="rounded-lg border border-[#302020] bg-[#0d0b0b] p-2.5" aria-label="Suggested questions">
        <p className="mb-2 text-[9px] font-semibold uppercase tracking-[0.17em] text-zinc-500">Try asking</p>
        <div className="flex flex-wrap gap-2">
          {EXAMPLES.map((example) => <button key={example} type="button" className="rounded-full border border-[#493030] bg-[#171111] px-3 py-1.5 text-left text-[11px] text-zinc-300 transition hover:border-red-800 hover:bg-red-950/50 hover:text-white" onClick={() => setInput(example)}>{example}</button>)}
        </div>
      </div>
      <form className="flex gap-2" onSubmit={ask}>
        <input
          aria-label={`Ask ${ENGINEER_NAME}`}
          className="min-w-0 flex-1 rounded border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm placeholder:text-zinc-600 disabled:opacity-50"
          placeholder={`Ask ${ENGINEER_NAME} about car health, strategy, or race history…`}
          value={input}
          maxLength={2000}
          onChange={(event) => setInput(event.target.value)}
          disabled={!readiness?.enabled || busy}
        />
        <button type="submit" disabled={!readiness?.enabled || busy || !input.trim()} className="rounded-lg bg-red-700 px-4 py-2 text-sm font-semibold transition hover:bg-red-600 disabled:opacity-40">
          {busy ? "Asking…" : "Ask"}
        </button>
      </form>
    </div>
  );
}
