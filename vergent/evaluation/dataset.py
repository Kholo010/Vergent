"""Reviewable cases tied to the default redacted synthetic corpus."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from vergent.agent import ToolName
from vergent.models import ChunkId, LearnerId

DATASET = Path(__file__).resolve().parents[2] / "evaluations/datasets/golden.jsonl"


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z]+_[0-9]+$")
    learner_id: LearnerId
    question: str = Field(min_length=1)
    expected_tools: list[ToolName]
    expected: Literal["answer", "clarify", "abstain", "scope"]
    reference: str = Field(min_length=1)
    relevant_chunks: list[ChunkId] = Field(default_factory=list)

    @property
    def category(self) -> str:
        return self.id.split("_")[0]


def load_cases(path: Path = DATASET) -> list[Case]:
    cases = [
        Case.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not cases or len({c.id for c in cases}) != len(cases):
        raise ValueError("Expected a non-empty dataset with unique IDs")
    return cases
