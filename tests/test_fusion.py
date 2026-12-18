import pytest

from vergent.models import FusedHit
from vergent.retrieval.fusion import aggregate_by_learner, reciprocal_rank_fusion


def test_rrf_scores_and_order() -> None:
    fused = reciprocal_rank_fusion(
        {"semantic": ["rec1-c0", "rec2-c0", "rec3-c0"], "keyword": ["rec3-c0", "rec4-c0"]}, k=60
    )
    by_id = {h.chunk_id: h for h in fused}
    assert by_id["rec3-c0"].score == pytest.approx(1 / 63 + 1 / 61)
    assert by_id["rec1-c0"].score == pytest.approx(1 / 61)
    assert by_id["rec3-c0"].ranks == {"semantic": 3, "keyword": 1}
    # found by both sources beats rank 1 in a single source; rec2/rec4 tie on score and best
    # rank (2), so the id breaks the tie
    assert [h.chunk_id for h in fused] == ["rec3-c0", "rec1-c0", "rec2-c0", "rec4-c0"]


def test_rrf_ties_break_on_best_rank_then_id() -> None:
    fused = reciprocal_rank_fusion({"a": ["rec2-c0", "rec1-c0"], "b": ["rec1-c0", "rec2-c0"]})
    assert fused[0].score == fused[1].score
    assert [h.chunk_id for h in fused] == ["rec1-c0", "rec2-c0"]


def test_rrf_duplicates_keep_best_rank() -> None:
    fused = reciprocal_rank_fusion({"a": ["rec1-c0", "rec1-c0"]}, k=0)
    assert fused[0].score == pytest.approx(1.0)
    assert fused[0].ranks == {"a": 1}


def test_rrf_edge_cases() -> None:
    assert reciprocal_rank_fusion({}) == []
    assert reciprocal_rank_fusion({"a": [], "b": []}) == []
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"a": ["rec1-c0"]}, k=-1)


def _hit(i: int, score: float) -> FusedHit:
    return FusedHit(chunk_id=f"rec{i}-c0", score=score, ranks={"a": i})


def test_aggregate_top_n_sum_resists_volume() -> None:
    # L-001: one excellent chunk; L-002: many mediocre chunks.
    hits = [_hit(1, 0.9), *[_hit(i, 0.2) for i in range(2, 12)]]
    learner_of = {"rec1-c0": "L-001", **{f"rec{i}-c0": "L-002" for i in range(2, 12)}}
    matches = aggregate_by_learner(hits, learner_of, top_chunks=3)
    assert [m.learner_id for m in matches] == ["L-001", "L-002"]
    assert matches[1].score == pytest.approx(0.6)  # only the top 3 count, not all 10
    assert matches[1].hits == 10
    assert matches[1].chunk_ids == ["rec2-c0", "rec3-c0", "rec4-c0"]


def test_aggregate_skips_unknown_and_validates() -> None:
    assert aggregate_by_learner([_hit(1, 0.5)], {}) == []
    with pytest.raises(ValueError):
        aggregate_by_learner([], {}, top_chunks=0)
