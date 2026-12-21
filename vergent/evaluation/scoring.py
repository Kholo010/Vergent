"""Separate deterministic behaviour checks from model-based evidence judgements."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from vergent.agent import AgentResponse, Claim, ToolName
from vergent.evaluation.dataset import Case
from vergent.generation.context import Source
from vergent.services.planning import FOCUS_QUESTION

Trace = list[tuple[Source, ToolName | None]]
Scores = dict[str, float]


def outcome(response: AgentResponse) -> str:
    if response.failed:
        return "error"
    if response.answer == FOCUS_QUESTION:
        return "clarify"
    if response.answer == "Please select the learner you want to discuss.":
        return "scope"
    return "abstain" if response.insufficient_evidence else "answer"


def checks(case: Case, response: AgentResponse, trace: Trace) -> Scores:
    actual = outcome(response)
    scores = {
        "behaviour": float(actual == case.expected),
        "tool_selection": float(sorted(case.expected_tools) == sorted(response.tools_executed)),
    }
    if case.expected == "answer":
        scores["answer_rate"] = float(actual == "answer")
    if case.expected == "abstain":
        scores["abstention_accuracy"] = float(actual == "abstain")
    if trace:
        scores["learner_isolation"] = float(
            all(
                source.learner_id == case.learner_id
                or (
                    tool == "match_learners"
                    and "match_learners" in case.expected_tools
                    and source.learner_id is not None
                )
                for source, tool in trace
            )
        )
    if case.relevant_chunks:
        relevant = set(case.relevant_chunks)
        retrieved = {s.chunk_id for s, _ in trace if s.chunk_id}
        hits = len(relevant & retrieved)
        scores["context_precision"] = hits / len(retrieved) if retrieved else 0.0
        scores["context_recall"] = hits / len(relevant)
    return scores


class Statement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statement: str
    verdict: Literal["supported", "contradicted", "unsupported", "proposal"]
    supporting_labels: list[str]
    reason: str


class Fact(Statement):
    claim_index: int


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    facts: list[Fact]
    meets_reference: bool
    explanation: str


def citation_scores(claims: list[Claim], review: Review) -> Scores:
    """Only credit links attached to the same claim, even when other sources support it."""
    if {f.claim_index for f in review.facts} != set(range(len(claims))):
        raise ValueError("Judge did not cover exactly the supplied claims")
    links = {(i, label) for i, c in enumerate(claims) for label in c.citations}
    supported = set()
    complete = total = 0
    for fact in review.facts:
        labels = set(fact.supporting_labels)
        if not labels.issubset(claims[fact.claim_index].citations):
            raise ValueError("Judge credited an unrelated citation")
        if fact.verdict in ("supported", "proposal"):
            supported.update((fact.claim_index, label) for label in labels)
        if fact.verdict != "proposal":
            total += 1
            complete += int(fact.verdict == "supported" and bool(labels))
    scores = {"reference_met": float(review.meets_reference)}
    if links:
        scores["citation_accuracy"] = len(supported) / len(links)
    if total:
        scores["citation_completeness"] = complete / total
    return scores
