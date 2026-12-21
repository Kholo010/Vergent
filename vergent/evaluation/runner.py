"""Run independent agent turns and preserve evidence for later human review."""

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from openai import AsyncOpenAI

from vergent.agent import Claim, ask
from vergent.config import get_settings
from vergent.db import repositories as repo
from vergent.evaluation.dataset import Case
from vergent.evaluation.judge import Judge
from vergent.evaluation.scoring import Trace, checks, outcome
from vergent.generation.context import Source


def verify_corpus(cases: list[Case]) -> None:
    profiles = repo.get_profiles(sorted({c.learner_id for c in cases}))
    chunks = repo.fetch_chunks_by_ids([cid for c in cases for cid in c.relevant_chunks])
    for c in cases:
        if c.learner_id not in profiles or any(
            cid not in chunks or chunks[cid].learner_id != c.learner_id for cid in c.relevant_chunks
        ):
            raise ValueError(f"{c.id}: missing or mismatched learner or reference chunk")


async def evaluate(case: Case, judge: Judge) -> dict:
    trace: Trace = []
    start = perf_counter()
    row = {"case": case.model_dump(), "scores": {}, "actual": "error"}
    try:
        response = await asyncio.to_thread(
            ask,
            case.question,
            case.learner_id,
            observe=lambda source, tool: trace.append((source, tool)),
        )
        row.update(
            latency_s=round(perf_counter() - start, 3),
            actual=outcome(response),
            answer=response.answer,
            claims=[c.model_dump() for c in response.claims],
            tools=response.tools_executed,
            limitations=response.limitations,
            scores=checks(case, response, trace),
        )
        if response.failed:
            row["error"] = "agent failed"
        elif row["actual"] == "answer":
            scores, review = await judge.score(case, response.claims, trace)
            row["scores"].update(scores)
            row["review"] = review.model_dump()
    except Exception as exc:
        # Do not log provider payloads, credentials or request headers.
        stage = "judge" if row["actual"] == "answer" else "agent"
        row["error"] = f"{stage}: {type(exc).__name__}"
    row["context"] = [{"tool": tool, **source.model_dump(mode="json")} for source, tool in trace]
    return row


async def run(cases: list[Case], model: str, directory: Path) -> None:
    settings = get_settings()
    if model == settings.llm_model:
        raise ValueError("Select a judge model distinct from the agent")
    verify_corpus(cases)
    settings.require("pinecone_api_key")
    async with AsyncOpenAI(api_key=settings.require("openai_api_key"), timeout=90) as client:
        judge = Judge(client, model, settings.embed_model)
        directory.mkdir(parents=True, exist_ok=False)
        metadata = {
            "started": datetime.now(UTC).isoformat(),
            "agent": settings.llm_model,
            "judge": model,
            "embedding": settings.embed_model,
            "cases": [case.id for case in cases],
            "top_n": settings.retrieval_top_n,
        }
        (directory / "run.json").write_text(json.dumps(metadata, indent=2))
        limit = asyncio.Semaphore(4)

        async def bounded(case: Case) -> dict:
            async with limit:
                return await evaluate(case, judge)

        with (directory / "results.jsonl").open("x", encoding="utf-8") as stream:
            for task in asyncio.as_completed([bounded(c) for c in cases]):
                row = await task
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                print(row["case"]["id"], row.get("error", row["actual"]), flush=True)


async def retry_judge(directory: Path) -> None:
    """Rescore failed judgements only, retaining the original results for audit."""
    metadata = json.loads((directory / "run.json").read_text())
    rows = [json.loads(line) for line in (directory / "results.jsonl").read_text().splitlines()]
    if len(rows) != len(metadata["cases"]):
        raise ValueError("Finish the original run before retrying judgements")
    pending = [r for r in rows if r.get("error", "").startswith("judge:")]
    if not pending:
        return
    key = get_settings().require("openai_api_key")
    async with AsyncOpenAI(api_key=key, timeout=90) as client:
        judge = Judge(client, metadata["judge"], metadata["embedding"])
        limit = asyncio.Semaphore(4)

        async def retry(row: dict) -> None:
            trace = [(Source.model_validate(s, extra="ignore"), s["tool"]) for s in row["context"]]
            claims = [Claim.model_validate(c) for c in row["claims"]]
            case = Case.model_validate(row["case"])
            try:
                async with limit:
                    scores, review = await judge.score(case, claims, trace)
            except Exception as exc:
                print(case.id, type(exc).__name__, "judge validation failed")
                return
            row["scores"].update(scores)
            row["review"] = review.model_dump()
            row["previous_error"] = row.pop("error")
            print(case.id, "rescored")
            temp = directory / "rescored.tmp"
            temp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
            temp.replace(directory / "results.jsonl")

        await asyncio.gather(*(retry(row) for row in pending))
