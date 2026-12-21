"""Render saved results without repeating any API requests."""

import csv
import json
import re
from html import escape
from pathlib import Path
from statistics import fmean

TARGETS = {
    "faithfulness": 0.95,
    "citation_accuracy": 0.95,
    "citation_completeness": 1.0,
    "answer_relevance": 0.90,
    "context_precision": 0.85,
    "tool_selection": 0.95,
    "abstention_accuracy": 0.95,
    "learner_isolation": 1.0,
}


def summarize(rows: list[dict]) -> dict:
    metrics = {}
    for key in sorted({k for row in rows for k in row["scores"]}):
        values = [r["scores"][key] for r in rows if key in r["scores"]]
        metrics[key] = {"mean": fmean(values), "n": len(values)}
    return metrics


def display(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def review_flags(row: dict) -> list[str]:
    """Surface missing numeric literals for review, allowing for rounding and user constraints."""
    notes = []
    sources = {s["label"]: s for s in row["context"]}
    for claim in row.get("claims", []):
        evidence = " ".join(sources[label]["text"] for label in claim["citations"])

        # Dates, computed changes and requested durations may be legitimate differences.
        def numbers(text: str) -> set[str]:
            return set(re.findall(r"(?<![\w-])\d+(?:\.\d+)?(?![\w-])", text))

        missing = numbers(claim["text"]) - numbers(evidence)
        if missing:
            notes.append(
                f"{', '.join(sorted(missing))} absent from {', '.join(claim['citations'])}"
            )
    return notes


def case_html(row: dict) -> str:
    case = row["case"]
    title = f"{case['id']} · {row.get('error', row['actual'])} · {case['question']}"
    flags = review_flags(row)
    parts = [
        f"<details><summary>{escape(title)}</summary>",
        f"<p><strong>Reference</strong> · {escape(case['reference'])}</p>",
        f"<pre>{escape(row.get('answer', ''))}</pre>",
    ]
    if flags:
        parts.append(
            "<p><strong>Check numeric evidence</strong> · " + escape(" / ".join(flags)) + "</p>"
        )
    for fact in row.get("review", {}).get("facts", []):
        parts.append(
            f"<p><strong>{escape(fact['verdict'])}</strong> · "
            f"{escape(fact['statement'])}<br>{escape(fact['reason'])}</p>"
        )
    parts.append(
        "<details><summary>Full evidence and scores</summary><pre>"
        + escape(json.dumps(row, indent=2, ensure_ascii=False))
        + "</pre></details></details>"
    )
    return "".join(parts)


def render(summary: dict, rows: list[dict]) -> str:
    sections = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
    <title>Vergent evaluation</title><style>
    body{max-width:980px;margin:3rem auto;padding:0 1rem;background:#e7f4f5;
    font:16px/1.55 system-ui;color:#263449}table,details{width:100%;background:white;
    border-radius:12px;margin:1rem 0}td,th,summary,p{padding:.5rem 1rem;text-align:left}
    h1,h2{color:#185e62}summary{cursor:pointer}pre{white-space:pre-wrap;padding:1rem}
    </style><h1>Vergent · Agent evaluation</h1>"""
    ]
    sections.append(
        f"{len(rows)} cases · {summary['errors']} errors · "
        f"{summary['missing']} unfinished · {summary['answers']} answers"
    )
    sections.append(
        "<p>Means use only scored cases. Targets are provisional. "
        "Context metrics cover labelled session notes in progress cases only.</p>"
    )
    sections.append(
        f"<p>{summary['numeric_flags']} answers contain numbers missing from "
        "their cited text. Check rounding, dates and user requests before "
        "treating these as errors. Judge scores require human review.</p>"
    )
    for group, metrics in {"Overall": summary["overall"], **summary["categories"]}.items():
        sections.append(
            f"<h2>{escape(group.title())}</h2><table><tr><th>Metric</th>"
            "<th>Mean</th><th>Cases</th><th>Target</th></tr>"
        )
        for name, stat in metrics.items():
            sections.append(
                f"<tr><td>{escape(name.replace('_', ' '))}</td>"
                f"<td>{display(stat['mean'])}</td><td>{stat['n']}</td>"
                f"<td>{display(TARGETS.get(name))}</td></tr>"
            )
        sections.append("</table>")
    sections.append("<h2>Case review</h2>")
    sections.extend(case_html(row) for row in rows)
    return "".join(sections) + "</html>"


def report(directory: Path) -> dict:
    metadata = json.loads((directory / "run.json").read_text())
    rows = [json.loads(line) for line in (directory / "results.jsonl").read_text().splitlines()]
    rows.sort(key=lambda r: r["case"]["id"])
    ids = {r["case"]["id"] for r in rows}
    if len(ids) != len(rows) or not ids.issubset(metadata["cases"]):
        raise ValueError("Unexpected or duplicate results")
    groups = sorted({i.split("_")[0] for i in ids})
    summary = {
        "run": metadata,
        "errors": sum("error" in r for r in rows),
        "missing": len(metadata["cases"]) - len(rows),
        "answers": sum(r["actual"] == "answer" for r in rows),
        "overall": summarize(rows),
        "numeric_flags": sum(bool(review_flags(r)) for r in rows),
        "categories": {
            g: summarize([r for r in rows if r["case"]["id"].startswith(g + "_")]) for g in groups
        },
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (directory / "report.html").write_text(render(summary, rows), encoding="utf-8")
    with (directory / "scores.csv").open("w", newline="") as out:
        writer = csv.DictWriter(
            out,
            fieldnames=[
                "id",
                "expected",
                "actual",
                "error",
                "latency_s",
                "check_numbers",
                *summary["overall"],
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                dict(
                    id=row["case"]["id"],
                    expected=row["case"]["expected"],
                    actual=row["actual"],
                    error=row.get("error"),
                    latency_s=row.get("latency_s"),
                    check_numbers=bool(review_flags(row)),
                    **row["scores"],
                )
            )
    return summary
