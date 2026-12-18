"""Generate synthetic learners, redact PII, load them into PostgreSQL and verify no PII leaked."""

import argparse
import sys

from vergent.data.generator import generate
from vergent.db import repositories as repo
from vergent.ingestion.redact import Redactor, redact_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learners", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw = generate(n_learners=args.learners, seed=args.seed)
    data, totals = redact_seed(raw)
    checker = Redactor(raw.identity_map, raw.guardian_names)  # identities stay in memory only

    pre = [
        leak
        for text in [*(r.body for r in data.records), *(h.notes for h in data.home_environments)]
        for leak in checker.find_leaks(text)
    ]
    if pre:
        sys.exit(f"Aborting: redaction missed {len(pre)} PII values, e.g. {pre[:3]}")

    repo.insert_seed(data)

    print("Rows loaded:")
    for table, n in repo.table_counts().items():
        print(f"  {table:<20} {n:>6}")
    print("Redactions applied:")
    for kind, n in sorted(totals.items()):
        print(f"  {kind:<20} {n:>6}")

    leaks = [
        (loc, leak) for loc, text in repo.iter_stored_text() for leak in checker.find_leaks(text)
    ]
    print(f"PII leak check: {len(leaks)} hits")
    if leaks:
        for loc, leak in leaks[:10]:
            print(f"  {loc}: {leak!r}")
        sys.exit(1)


if __name__ == "__main__":
    main()
