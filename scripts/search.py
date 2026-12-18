"""Run a hybrid search from the command line and show fused chunks and learner groups."""

import argparse
from datetime import date

from vergent.retrieval.filters import SearchFilters
from vergent.retrieval.hybrid import hybrid_search


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--learner", action="append", default=[], help="repeatable, e.g. L-007")
    parser.add_argument("--exclude-learner", action="append", default=[])
    parser.add_argument(
        "--type",
        action="append",
        default=[],
        dest="record_types",
        choices=["session_note", "assessment", "report"],
    )
    parser.add_argument("--from", dest="date_from", type=date.fromisoformat)
    parser.add_argument("--to", dest="date_to", type=date.fromisoformat)
    parser.add_argument("--diagnosis", action="append", default=[])
    parser.add_argument("--medication", action="append", default=[])
    parser.add_argument("--household")
    parser.add_argument("--top-n", type=int, default=None)
    args = parser.parse_args()

    filters = SearchFilters(
        learner_ids=args.learner,
        exclude_learner_ids=args.exclude_learner,
        record_types=args.record_types,
        date_from=args.date_from,
        date_to=args.date_to,
        diagnoses=args.diagnosis,
        medications=args.medication,
        household_type=args.household,
    )
    result = hybrid_search(args.query, filters, top_n=args.top_n)

    print(f"Sources: {result.sources}")
    for warning in result.warnings:
        print(f"WARNING: {warning}")
    print("\nTop chunks (RRF score | semantic rank | keyword rank):")
    for c in result.chunks:
        ranks = f"{c.semantic_rank or '-':>3} {c.keyword_rank or '-':>3}"
        text = c.chunk.text.replace("\n", " | ")
        print(
            f"  {c.score:.4f} {ranks}  {c.chunk.chunk_id:<10} {c.chunk.learner_id} "
            f"{c.chunk.record_date}  {text[:80]}"
        )
    print("\nLearners (sum of top chunk scores | chunks found):")
    for m in result.learners[:10]:
        print(f"  {m.learner_id}  {m.score:.4f}  {m.hits:>3}")


if __name__ == "__main__":
    main()
