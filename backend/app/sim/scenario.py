"""Scenario definitions: which real race to replay, which car is "ours", which faults to inject."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from app.sim.faults import FAULT_TYPES, FaultInstance


class FaultConfig(BaseModel):
    type: str
    onset_s: float = Field(ge=0)
    time_to_failure_s: float = Field(gt=0)
    label: str = ""

    @field_validator("type")
    @classmethod
    def known_type(cls, v: str) -> str:
        if v not in FAULT_TYPES:
            raise ValueError(f"unknown fault type '{v}', known: {sorted(FAULT_TYPES)}")
        return v

    def to_instance(self) -> FaultInstance:
        return FaultInstance(self.type, self.onset_s, self.time_to_failure_s, self.label)


class Scenario(BaseModel):
    id: str
    name: str
    description: str = ""
    dataset_id: str
    focus_car: str
    seed: int = 7
    start_at_s: float = Field(default=0.0, ge=0)
    faults: list[FaultConfig] = []

    def fault_instances(self) -> list[FaultInstance]:
        return [f.to_instance() for f in self.faults]


def load_scenarios(directory: Path) -> dict[str, Scenario]:
    out: dict[str, Scenario] = {}
    for path in sorted(directory.glob("*.json")):
        sc = Scenario.model_validate(json.loads(path.read_text(encoding="utf-8")))
        if sc.id in out:
            raise ValueError(f"Duplicate scenario id '{sc.id}' in {path}")
        out[sc.id] = sc
    return out
