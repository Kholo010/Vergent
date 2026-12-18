"""Pure ranking math: Reciprocal Rank Fusion and learner-level aggregation."""

from collections import defaultdict
from collections.abc import Mapping, Sequence

from vergent.models import FusedHit, LearnerMatch


def reciprocal_rank_fusion(rankings: Mapping[str, Sequence[str]], k: int = 60) -> list[FusedHit]:
    """Fuse ranked id lists: ``score(id) = sum over sources of 1 / (k + rank)``, rank 1-based.

    Only ranks are used, so scores from different sources never need calibrating. Ties are
    broken by the best single-source rank, then by id, so the order is deterministic.
    Duplicate ids within one source keep their first (best) rank.
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    scores: dict[str, float] = defaultdict(float)
    ranks: dict[str, dict[str, int]] = defaultdict(dict)
    for source, ids in rankings.items():
        for rank, chunk_id in enumerate(ids, start=1):
            if source in ranks[chunk_id]:
                continue
            ranks[chunk_id][source] = rank
            scores[chunk_id] += 1.0 / (k + rank)
    ordered = sorted(scores, key=lambda i: (-scores[i], min(ranks[i].values()), i))
    return [FusedHit(chunk_id=i, score=scores[i], ranks=ranks[i]) for i in ordered]


def aggregate_by_learner(
    hits: Sequence[FusedHit], learner_of: Mapping[str, str], top_chunks: int = 3
) -> list[LearnerMatch]:
    """Group fused chunks by learner: ``learner_score = sum of their top-N chunk scores``.

    Capping at N stops learners with many notes from winning on volume alone. ``hits`` must
    be sorted best first (as returned by :func:`reciprocal_rank_fusion`). Chunks whose learner
    is unknown are skipped.
    """
    if top_chunks < 1:
        raise ValueError("top_chunks must be at least 1")
    grouped: dict[str, list[FusedHit]] = defaultdict(list)
    for hit in hits:
        if (learner_id := learner_of.get(hit.chunk_id)) is not None:
            grouped[learner_id].append(hit)
    matches = [
        LearnerMatch(
            learner_id=learner_id,
            score=sum(h.score for h in group[:top_chunks]),
            chunk_ids=[h.chunk_id for h in group[:top_chunks]],
            hits=len(group),
        )
        for learner_id, group in grouped.items()
    ]
    return sorted(matches, key=lambda m: (-m.score, m.learner_id))
