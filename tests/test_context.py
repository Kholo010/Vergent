from datetime import date

from vergent.generation.context import ContextBuilder, count_tokens, profile_text
from vergent.models import (
    ChunkRow,
    HomeEnvironment,
    Intervention,
    Learner,
    LearnerProfile,
    Medication,
    RetrievedChunk,
)

PROFILE = LearnerProfile(
    learner=Learner(
        learner_id="L-001",
        birth_year=2016,
        diagnoses=["ADHD"],
        support_level="moderate",
        communication_profile="short phrases",
    ),
    home=HomeEnvironment(
        learner_id="L-001",
        household_type="single_parent",
        home_languages=["English"],
        siblings=1,
        routine_stability="low",
        notes="[GUARDIAN] reports evenings are hard.",
    ),
    medications=[
        Medication(
            learner_id="L-001",
            medication_name="methylphenidate",
            dosage="10 mg",
            start_date=date(2026, 2, 1),
        ),
        Medication(
            learner_id="L-001",
            medication_name="melatonin",
            dosage="3 mg",
            start_date=date(2025, 6, 1),
            end_date=date(2026, 1, 15),
        ),
    ],
    interventions=[
        Intervention(
            intervention_id=1,
            learner_id="L-001",
            name="visual schedules",
            domain="regulation",
            start_date=date(2026, 3, 1),
        ),
        Intervention(
            intervention_id=2,
            learner_id="L-001",
            name="social stories",
            domain="social",
            start_date=date(2026, 2, 1),
            end_date=date(2026, 4, 1),
        ),
    ],
)


def rc(i: int, words: int = 20, score: float = 0.03) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=ChunkRow(
            chunk_id=f"rec{i}-c0",
            record_id=i,
            learner_id="L-001",
            chunk_index=0,
            text=" ".join(f"word{i}" for _ in range(words)),
            record_type="session_note",
            record_date=date(2026, 3, i),
            diagnoses=["ADHD"],
            medications=[],
            household_type="single_parent",
        ),
        score=score,
        semantic_rank=i,
        keyword_rank=None,
    )


def test_profile_text_uses_as_of_date() -> None:
    text = profile_text(PROFILE, date(2026, 5, 1))
    assert "methylphenidate 10 mg" in text and "melatonin" not in text
    assert "social stories (social, started 2026-02-01, ended 2026-04-01)" in text
    assert "visual schedules (regulation, started 2026-03-01, ongoing)" in text
    assert "single parent household" in text and "routine stability low" in text
    assert "melatonin" in profile_text(PROFILE, date(2026, 1, 1))


def test_labels_sections_and_source_map() -> None:
    builder = ContextBuilder(budget_tokens=5000)
    assert builder.add_profile(PROFILE, date(2026, 5, 1)) == "P1"
    assert builder.add_statistic("Trend", "up 10 points", "L-001") == "M1"
    builder.add_evidence([rc(1), rc(2)])
    ctx = builder.build()
    assert list(ctx.sources) == ["P1", "M1", "S1", "S2"]
    assert ctx.text.index("## Learner profiles") < ctx.text.index("## Computed statistics")
    assert ctx.text.index("## Computed statistics") < ctx.text.index("## Evidence from records")
    assert "[S2] session_note · 2026-03-02 · L-001" in ctx.text
    s1 = ctx.sources["S1"]
    assert (s1.chunk_id, s1.kind, s1.semantic_rank, s1.keyword_rank) == (
        "rec1-c0",
        "evidence",
        1,
        None,
    )
    assert ctx.tokens == count_tokens(ctx.text)
    assert ctx.dropped_chunks == 0


def test_budget_drops_lowest_ranked_chunks_first() -> None:
    builder = ContextBuilder(budget_tokens=0)
    builder.add_statistic("Fixed", "always included")
    builder.add_evidence([rc(1)])
    ctx = builder.build()
    assert list(ctx.sources) == ["M1"]  # fixed blocks are kept even over budget
    assert ctx.dropped_chunks == 1

    fixed_only = ContextBuilder(10_000)
    fixed_only.add_statistic("Fixed", "always included")
    base = fixed_only.build().tokens
    builder = ContextBuilder(budget_tokens=base + 60)
    builder.add_statistic("Fixed", "always included")
    builder.add_evidence([rc(1, words=10), rc(2, words=10), rc(3, words=10)])
    ctx = builder.build()
    assert [s.chunk_id for s in ctx.sources.values() if s.kind == "evidence"] == ["rec1-c0"]
    assert ctx.dropped_chunks == 2
    assert ctx.tokens <= base + 60
