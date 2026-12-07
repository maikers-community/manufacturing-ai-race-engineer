"""Local retrieval corpus built from past official timing and learned race priors."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from app.data.catalog import DATASETS
from app.sim.engine import load_race_files
from app.sim.timeline import RaceTimeline
from app.strategy.priors import get_priors

WORD = re.compile(r"[a-z0-9]+")


@lru_cache(maxsize=4)
def _past_race_docs(dataset_id: str, raw_dir: str) -> tuple[dict, ...]:
    dataset = DATASETS[dataset_id]
    try:
        race = load_race_files(dataset, Path(raw_dir))
    except FileNotFoundError:
        return ()
    timeline = RaceTimeline(race.laps, race.results)
    docs: list[dict] = []
    for event in timeline.events:
        if event.type in {"pit_in", "pit_out", "flag", "retired", "finish", "weather"}:
            docs.append(
                {
                    "id": f"{dataset.year}-{event.type}-{int(event.t)}-{event.car or 'race'}",
                    "source": f"{dataset.year} Le Mans official timing",
                    "time_s": round(float(event.t), 1),
                    "text": event.message,
                }
            )

    results = race.results.set_index("car", drop=False)
    for car, laps in race.laps.groupby("car"):
        result = results.loc[car] if car in results.index else None
        clean = laps[(laps["flag"] == "GF") & (laps["pit_time_s"] == 0) & (~laps["in_pit_at_line"])]
        pit_rows = laps[laps["pit_time_s"] > 0]
        pace = float(clean["lap_time_s"].median()) if not clean.empty else None
        docs.append(
            {
                "id": f"{dataset.year}-car-{car}",
                "source": f"{dataset.year} Le Mans official timing and classification",
                "text": (
                    f"{dataset.year} Le Mans car #{car}, {laps['class'].iloc[0]}, "
                    f"team {laps['team'].iloc[0]}; "
                    f"{int(laps['lap'].max())} completed laps, {len(pit_rows)} recorded pit stops, "
                    f"median green lap {pace:.1f}s. Classification: "
                    f"{result['position'] if result is not None else 'unknown'} position, "
                    f"{result['status'] if result is not None else 'unknown status'}."
                ),
            }
        )
    wet = race.weather[race.weather["rain_intensity"] > 0]
    docs.append(
        {
            "id": f"{dataset.year}-weather-rain",
            "source": f"{dataset.year} Le Mans trackside weather timing",
            "text": (
                f"Rain was reported in {len(wet)} weather samples during the "
                f"{dataset.year} Le Mans race; peak rain intensity was "
                f"{float(wet['rain_intensity'].max()) if not wet.empty else 0:.1f}."
            ),
        }
    )
    return tuple(docs)


def _prior_docs() -> list[dict]:
    priors = get_priors()
    gl = float(priors["green_lap_s"])
    docs = []
    for flag, losses in priors["pit"]["loss_laps"].items():
        values = pd.Series(losses, dtype=float) * gl
        label = {"SC": "Safety Car", "FCY": "Full Course Yellow"}.get(flag, flag)
        docs.append(
            {
                "id": f"2023-pit-prior-{flag}",
                "source": "2023 Le Mans Hypercar strategy priors, measured from official timing",
                "text": (
                    f"Historical {label} ({flag}) pit stop loss: median {values.median():.0f}s, "
                    f"mean {values.mean():.0f}s, measured from {len(values)} Hypercar stops."
                ),
            }
        )
    docs.append(
        {
            "id": "2023-stint-prior",
            "source": "2023 Le Mans Hypercar strategy priors, measured from official timing",
            "text": (
                "Historical Hypercar stint length median: "
                f"{pd.Series(priors['stint_laps']).median():.1f} laps."
            ),
        }
    )
    return docs


def retrieve_history(query: str, raw_dir: Path, limit: int = 6) -> dict:
    """Return keyword-ranked records from past official timing and learned priors."""
    docs = _prior_docs()
    raw_timing_available = False
    for dataset_id, dataset in DATASETS.items():
        if dataset.year < 2024:
            past_docs = _past_race_docs(dataset_id, str(raw_dir))
            raw_timing_available = raw_timing_available or bool(past_docs)
            docs.extend(past_docs)
    terms = set(WORD.findall(query.casefold()))
    ranked = []
    for doc in docs:
        tokens = WORD.findall(f"{doc['source']} {doc['text']}".casefold())
        score = sum(tokens.count(term) for term in terms)
        if score:
            ranked.append((score, doc))
    ranked.sort(key=lambda item: (-item[0], item[1]["id"]))
    return {
        "query": query,
        "results": [doc for _, doc in ranked[:limit]],
        "searched_documents": len(docs),
        "notice": None
        if raw_timing_available
        else (
            "Historical raw timing is not downloaded; results use learned "
            "2023 strategy priors only. "
            "Run app.data.fetch for event-level history."
        ),
    }
