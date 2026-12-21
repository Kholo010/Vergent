"""Validate the synthetic benchmark, run paid evaluations, or rebuild saved reports."""

import argparse
import asyncio
from datetime import UTC, datetime
from pathlib import Path

from vergent.evaluation.dataset import DATASET, load_cases
from vergent.evaluation.report import display, report
from vergent.evaluation.runner import retry_judge, run, verify_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Run agent and judge (paid APIs)")
    mode.add_argument(
        "--verify-db", action="store_true", help="Check learner and chunk IDs locally"
    )
    mode.add_argument("--report", type=Path, help="Rebuild reports from a saved run")
    mode.add_argument("--retry-judge", type=Path, help="Retry failed judgements only (paid API)")
    parser.add_argument("--judge", default="gpt-4.1-mini")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--case", action="append", help="Limit to these IDs (repeatable)")
    parser.add_argument("--output", type=Path, help="New directory for a live run")
    args = parser.parse_args()
    folder = args.report or args.retry_judge
    if args.retry_judge:
        asyncio.run(retry_judge(folder))
    if folder is None:
        cases = load_cases(args.dataset)
        if args.case:
            cases = [c for c in cases if c.id in args.case]
            if len(cases) != len(set(args.case)):
                parser.error("Unknown case ID")
        if args.verify_db:
            verify_corpus(cases)
        print(f"Validated {len(cases)} cases.")
        if not args.live:
            return
        folder = args.output or Path("evaluations/reports") / datetime.now(UTC).strftime(
            "%Y%m%dT%H%M%SZ"
        )
        asyncio.run(run(cases, args.judge, folder))
    summary = report(folder)
    for name, stats in summary["overall"].items():
        print(f"{name:24} {display(stats['mean']):>8}  n={stats['n']}")
    print(folder / "report.html")
    if summary["errors"] or summary["missing"]:
        raise SystemExit("Incomplete results. Inspect the report for errors or missing cases.")


if __name__ == "__main__":
    main()
