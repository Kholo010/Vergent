"""Offline evaluation checks. No provider calls or API credentials required."""

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest

from tests.test_agent import scripted_model
from tests.test_context import PROFILE
from vergent.agent import AgentResponse, Claim, ask
from vergent.db import repositories as repo
from vergent.evaluation import runner
from vergent.evaluation.dataset import load_cases
from vergent.evaluation.report import report
from vergent.evaluation.scoring import Fact, Review, Trace, checks, citation_scores
from vergent.generation.context import Source
from vergent.services.planning import FOCUS_QUESTION


def source(label="S1", learner="L-001", chunk="rec1-c0"):
    return Source(
        label=label, kind="evidence", title="Note", text="Text", learner_id=learner, chunk_id=chunk
    )


def test_dataset_integrity(tmp_path):
    cases = load_cases()
    assert len(cases) == 50
    assert sum(bool(c.relevant_chunks) for c in cases) == 8
    path = tmp_path / "duplicates.jsonl"
    path.write_text((cases[0].model_dump_json() + "\n") * 2)
    with pytest.raises(ValueError, match="unique"):
        load_cases(path)


def test_source_observer_and_claim_capture(monkeypatch):
    monkeypatch.setattr(repo, "get_profile", lambda _: PROFILE)
    trace: Trace = []
    response = ask(
        "Which diagnoses are documented?",
        "L-001",
        model=scripted_model([]),
        observe=lambda s, t: trace.append((s, t)),
    )
    assert trace == [(response.citations[0], None)]
    assert response.claims == [Claim(text="Profile fact", citations=["P1"])]
    assert "claims" not in response.model_dump()


def test_tool_isolation_and_retrieval():
    case = load_cases()[0].model_copy(
        update={
            "expected_tools": ["match_learners", "analyse_progress"],
            "relevant_chunks": ["rec1-c0", "rec2-c0"],
        }
    )
    response = AgentResponse(tools_executed=["analyse_progress", "match_learners"])
    trace: Trace = [
        (source(), "analyse_progress"),
        (source("S2", "L-002", "rec3-c0"), "match_learners"),
    ]
    result = checks(case, response, trace)
    assert result["tool_selection"] == result["learner_isolation"] == 1
    assert result["context_recall"] == result["context_precision"] == 0.5
    assert checks(case, response, [(trace[1][0], "analyse_progress")])["learner_isolation"] == 0
    assert checks(case, response, [])["context_recall"] == 0
    response.tools_executed.append("analyse_progress")
    assert checks(case, response, trace)["tool_selection"] == 0


def test_abstentions_exclude_failures_and_clarifications():
    case = next(c for c in load_cases() if c.expected == "abstain")
    assert checks(case, AgentResponse(), [])["abstention_accuracy"] == 1
    for response in (AgentResponse(failed=True), AgentResponse(answer=FOCUS_QUESTION)):
        assert checks(case, response, [])["abstention_accuracy"] == 0


def test_each_citation_and_fact_scored_separately():
    claims = [
        Claim(text="Two facts", citations=["P1", "S2"]),
        Claim(text="Try X", citations=["P1"]),
    ]
    fact = Fact(
        statement="A", claim_index=0, verdict="supported", supporting_labels=["P1"], reason="A"
    )
    review = Review(
        facts=[
            fact,
            fact.model_copy(update={"verdict": "contradicted", "supporting_labels": []}),
            fact.model_copy(update={"verdict": "proposal", "claim_index": 1}),
        ],
        meets_reference=False,
        explanation="Wrong value",
    )
    scores = citation_scores(claims, review)
    assert scores["citation_accuracy"] == pytest.approx(2 / 3)
    assert scores["citation_completeness"] == 0.5
    review.facts[2].supporting_labels = ["S2"]
    with pytest.raises(ValueError, match="unrelated"):
        citation_scores(claims, review)
    review.facts.pop()
    with pytest.raises(ValueError, match="cover"):
        citation_scores(claims, review)


def test_judge_error_and_replay(monkeypatch, tmp_path):
    case = load_cases()[0]

    def fake_ask(prompt, learner_id, observe):
        observe(source(), "plan_session")
        return AgentResponse(
            answer="<script>",
            insufficient_evidence=False,
            claims=[Claim(text="test", citations=["S1"])],
        )

    monkeypatch.setattr(runner, "ask", fake_ask)
    judge = AsyncMock()
    judge.score.side_effect = ValueError("do not expose provider payload")
    row = asyncio.run(runner.evaluate(case, judge))
    assert row["error"] == "judge: ValueError" and "faithfulness" not in row["scores"]
    assert row["context"][0]["label"] == "S1"
    (tmp_path / "run.json").write_text(
        json.dumps({"cases": [case.id], "judge": "test", "embedding": "test"})
    )
    (tmp_path / "results.jsonl").write_text(json.dumps(row) + "\n")
    assert report(tmp_path)["errors"] == 1
    monkeypatch.setattr(runner, "Judge", lambda *_: judge)
    monkeypatch.setattr(runner, "get_settings", lambda: Mock(require=Mock(return_value="test")))
    judge.score.side_effect = None
    judge.score.return_value = (
        {"faithfulness": 0.5},
        Review(facts=[], meets_reference=False, explanation="test"),
    )
    asyncio.run(runner.retry_judge(tmp_path))
    summary = report(tmp_path)
    assert summary["errors"] == 0
    assert summary["overall"]["faithfulness"] == {"mean": 0.5, "n": 1}
    assert "<script>" not in (tmp_path / "report.html").read_text()
    assert "faithfulness" in (tmp_path / "scores.csv").read_text()


def test_numbers_are_checked_against_attached_evidence_only():
    from vergent.evaluation.report import review_flags

    row = {
        "claims": [{"text": "L-001 improved from 14 to 22.5", "citations": ["M2"]}],
        "context": [{"label": "M2", "text": "14 at intake"}, {"label": "S3", "text": "22.5"}],
    }
    assert review_flags(row) == ["22.5 absent from M2"]


def test_live_judge_keeps_uncited_context_out_of_citation_review():
    from vergent.evaluation.judge import GroupedReview, Judge
    from vergent.evaluation.scoring import Statement

    case = load_cases()[0]
    claims = [Claim(text="A", citations=["S1"])]
    grouped = GroupedReview(
        by_claim=[
            [
                Statement(
                    statement="A",
                    verdict="unsupported",
                    supporting_labels=[],
                    reason="Only S2 supports A",
                )
            ]
        ],
        meets_reference=False,
        explanation="Unsupported",
    )
    judge = object.__new__(Judge)
    judge.model = "test"
    judge.client = Mock()
    judge.client.chat.completions.parse = AsyncMock(
        return_value=Mock(choices=[Mock(message=Mock(parsed=grouped))])
    )
    judge.faith = AsyncMock()
    judge.faith.ascore.return_value.value = 1.0
    judge.relevance = AsyncMock()
    judge.relevance.ascore.return_value.value = 0.75
    trace: Trace = [(source(), "plan_session"), (source("S2"), "plan_session")]
    scores, _ = asyncio.run(judge.score(case, claims, trace))
    assert scores["faithfulness"] == 1 and scores["citation_accuracy"] == 0
    assert len(judge.faith.ascore.call_args.kwargs["retrieved_contexts"]) == 2
    messages = judge.client.chat.completions.parse.call_args.kwargs["messages"]
    assert list(json.loads(messages[-1]["content"])["sources"]) == ["S1"]


def test_judge_rechecks_mixed_citations_with_only_the_attached_source():
    from vergent.evaluation.judge import GroupedReview, Judge
    from vergent.evaluation.scoring import Statement

    def completion(labels):
        verdict = GroupedReview(
            by_claim=[
                [
                    Statement(
                        statement="A", verdict="supported", supporting_labels=[label], reason="test"
                    )
                ]
                for label in labels
            ],
            meets_reference=True,
            explanation="test",
        )
        return Mock(choices=[Mock(message=Mock(parsed=verdict))])

    judge = object.__new__(Judge)
    judge.model = "test"
    judge.client = Mock()
    parse = AsyncMock(side_effect=[completion(["S1", "S1"]), completion(["S2"])])
    judge.client.chat.completions.parse = parse
    judge.faith = AsyncMock()
    judge.faith.ascore.return_value.value = 1.0
    judge.relevance = AsyncMock()
    judge.relevance.ascore.return_value.value = 1.0
    claims = [Claim(text="A", citations=["S1"]), Claim(text="B", citations=["S2"])]
    trace: Trace = [(source(), "plan_session"), (source("S2"), "plan_session")]
    scores, _ = asyncio.run(judge.score(load_cases()[0], claims, trace))
    assert scores["citation_accuracy"] == 1
    assert parse.await_count == 2
    assert list(json.loads(parse.call_args.kwargs["messages"][-1]["content"])["sources"]) == ["S2"]
