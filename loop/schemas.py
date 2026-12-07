"""Structured outputs exchanged between the orchestrator and the role agents."""

from __future__ import annotations

from typing import Literal

import pydantic


class ExperimentSpec(pydantic.BaseModel):
    id: str = pydantic.Field(pattern=r"^[a-z0-9][a-z0-9-]{2,40}$", description="short slug")
    hypothesis: str = pydantic.Field(description="one sentence")
    prediction: str = pydantic.Field(description="numeric prediction on dev-search, e.g. '+3 pts acc'")
    kind: Literal["strategy", "training"]
    strategy_spec: str = pydantic.Field(
        default="strategies.baseline:BaselineStrategy",
        description="Python import path 'module:ClassName' for evaluation",
    )
    model_id: str = pydantic.Field(
        default="Hcompany/Holo-3.1-0.8B",
        description="Hugging Face model id or local checkpoint path",
    )
    files: list[str] = pydantic.Field(description="repo-relative files the implementer will change")
    rung: int = pydantic.Field(ge=1, le=5, description="fidelity rung from program.md")
    rationale: str


class Verdict(pydantic.BaseModel):
    decision: Literal["APPROVE", "BLOCK"]
    reasons: list[str]
