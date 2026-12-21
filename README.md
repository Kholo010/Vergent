# Vergent

**AI-powered therapeutic intelligence for therapists working with neurodivergent learners.**

> **Status:** MVP complete. Features are marked **✅ Implemented**, **🟡 Partial** or **🗺️ Planned** (roadmap).

## Problem Statement
Therapists who support neurodivergent learners hold large amounts of clinical, behavioural and developmental information. It is spread across session notes, assessments, medication records and reports on the home environment. Because it is so fragmented, it is slow and hard to spot meaningful patterns, find learners with similar profiles, or design personalised interventions.

## Proposed Solution
A secure AI-powered decision-support platform that uses **Advanced Hybrid Retrieval-Augmented Generation** to retrieve, correlate and synthesise learner information, supporting personalised therapy planning and longitudinal developmental analysis.

## Features

| Use case | Description | Status |
|---|---|---|
| **Ask Vergent** | One conversational agent selects and combines learner matching, progress analysis and planning tools | ✅ Implemented |
| **Intelligent learner matching** | Find learners with similar developmental characteristics, medications and home environments, and see which interventions worked for them | ✅ Implemented |
| **Personalised session planning** | Generate session plans (goals, activities, accommodations) grounded in the learner's history, with citations | ✅ Implemented |
| **Progress & intervention effectiveness analysis** | Track development over time and compare scores before and during each intervention (descriptive) | ✅ Implemented |
| Source citations for every response | Every AI claim cites the profile, statistic or record it is based on; claims without a valid citation are flagged | ✅ Implemented |
| Knowledge graph build & relationship-based retrieval | Build a graph of learners, diagnoses, interventions and goals, and traverse it during retrieval | 🗺️ Planned |
| RAG evaluation | [50-case agent benchmark](#agent-evaluation) with RAGAS and citation review | ✅ Implemented |
| Cross-encoder reranking | Re-score fused results for higher precision | 🗺️ Planned |
| Role-based access & audit logging | Limit each therapist to their own caseload and log every query | 🗺️ Planned |
| Explainability panel | Every answer lists its context sources with semantic and keyword ranks; a fuller view of scores and the retrieval path is planned | 🟡 Partial |

## Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| UI | Streamlit |
| Conversational agent | LangChain `create_agent` with three tools |
| Structured data, metadata & keyword search | PostgreSQL |
| Vector store (semantic search) | Pinecone |
| Embeddings & generation | OpenAI |

## Architecture Overview

```
                ┌───────────────────────────┐
 Learner data ─►│ Ingestion (LangChain)     │  redact PII → chunk → attach metadata → embed
                └─────┬───────────────┬─────┘
                      ▼               ▼
              ┌──────────────┐  ┌──────────────┐
              │  PostgreSQL  │  │   Pinecone   │
              │ records,     │  │ dense vectors│
              │ metadata,    │  │ + metadata   │
              │ full-text    │  │              │
              └──────┬───────┘  └──────┬───────┘
  Tools ──► metadata filters ──► BM25 search    │ semantic search
                      └──────► RRF fusion ◄─────┘
                                  ▼
                       LangChain agent or standalone form
                                  ▼
                   Streamlit: answer + cited sources
```

**Hybrid retrieval (MVP)**
1. **Structured metadata filtering**: narrow the search by learner, record type, date range, diagnosis, medication or home-environment attributes.
2. **Semantic search**: OpenAI embeddings queried in Pinecone.
3. **Keyword search**: BM25 using PostgreSQL English full-text lexemes for exact clinical terms, medication names and assessment codes.
4. **Reciprocal Rank Fusion (RRF)**: merge the two ranked lists into a single result set.
5. **Grounded generation**: the OpenAI model answers only from the retrieved context and cites its sources.

See [docs/architecture.md](docs/architecture.md) for the full design, including the architectural decisions and known limitations.

## Screenshots

All data shown is synthetic.

**Progress analysis:** scores over time per domain, with intervention start dates.

![Progress chart for a synthetic learner](docs/images/progress-chart.png)

**Learner matching:** computed overlap, measured intervention results, and an AI explanation that cites its sources.

![Learner matching result](docs/images/learner-matching.png)

## Installation

**Prerequisites:** [uv](https://docs.astral.sh/uv/), Docker, and (for semantic indexing) an OpenAI API key and a Pinecone account.

```bash
git clone <repo-url> && cd vergent
uv sync                          # installs Python 3.12 + dependencies into .venv
cp .env.example .env             # add OPENAI_API_KEY and PINECONE_API_KEY when available

docker compose up -d --wait      # PostgreSQL 16
uv run python scripts/init_db.py --reset         # create schema
uv run python scripts/seed.py                    # generate, redact and load synthetic learners
uv run python scripts/build_index.py             # chunk into Postgres, embed + upsert to Pinecone
# no API keys yet? build Postgres chunks only:
uv run python scripts/build_index.py --skip-pinecone

uv run streamlit run app/Home.py                 # open http://localhost:8501
```

Without API keys the app still runs: search falls back to keyword-only, and pages show their computed results (rankings, overlap, statistics) with a warning in place of the AI text.

### Ask Vergent

Open **Ask Vergent** from Home or the sidebar, select one synthetic learner and enter a question. Try these prompts in sequence.

- “What languages does this learner speak at home, and how do they communicate?”
- “Which two learners have similar support needs?”
- “How did regulation change from March through August 2026?”
- “Review that progress and plan a session for calmer transitions.”

The [LangChain agent](https://docs.langchain.com/oss/python/langchain/agents) chooses from `match_learners`, `analyse_progress` and `plan_session`. It can combine all three in a turn. For a session plan, give a goal or therapy type. If you leave both out, the assistant asks a follow-up question. You can reply with just “speech therapy” or “practise turn-taking”. The answer shows the tools that ran, limitations and expandable sources. Claims with unknown or missing citations are withheld. Inspect the linked evidence before acting.

Chat requires `OPENAI_API_KEY` and a model supporting tool calls and native structured output. Pinecone is optional for BM25-only retrieval. Chat sends your question, recent conversation, the selected learner’s redacted profile and any retrieved evidence to OpenAI. Select `P1` beneath an answer to inspect the profile used for that turn. Use synthetic data only. Switch learners or choose **Clear chat** to reset the conversation. The original three forms remain available.

### Updating an existing installation

Run `uv sync --locked`. The token-aware splitter can change chunk boundaries. Keep the existing database and seed data. To refresh a dedicated Vergent vector index, run `uv run python scripts/build_index.py --rebuild` after checking `PINECONE_INDEX`. **This deletes all vectors in the target index before re-embedding and incurs embedding costs.** For local keyword-only use, run `uv run python scripts/build_index.py --skip-pinecone` and leave the Pinecone key unset.

**Try a search from the command line:**

```bash
uv run python scripts/search.py "frustration during transitions" --medication methylphenidate --type session_note
```

## Testing

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run ty check
```

- **Unit tests** cover models, redaction, filters, RRF, aggregation, context building, citation validation and statistics, with OpenAI and Pinecone mocked.
- **Integration tests** run when PostgreSQL is up, against a separate `vergent_test` database. They cover keyword search, a check that the Pinecone and SQL filters select identical chunks, and the services end to end.
- **Agent tests** exercise the LangChain loop with scripted OpenAI HTTP responses, including compound requests, call limits and citation rejection. They check dispatch and evidence handling. Live model routing quality needs separate evaluation.
- **UI smoke tests** run every Streamlit page headless with Streamlit's `AppTest`, using a fake LLM, including the no-OpenAI degraded path.

## Agent evaluation

The [benchmark](evaluations/datasets/golden.jsonl) contains 50 independent questions for the default synthetic corpus (30 learners, seed 42). Run these commands from the repository root.

```bash
# Local validation, then an optional check against the seeded, indexed PostgreSQL database
uv run python scripts/evaluate.py
uv run python scripts/evaluate.py --verify-db

# Paid runs use the configured OpenAI and Pinecone accounts
uv run --group eval python scripts/evaluate.py --live --case profile_01
uv run --group eval python scripts/evaluate.py --live --output evaluations/reports/baseline

# Rebuild local reports without API calls
uv run python scripts/evaluate.py --report evaluations/reports/baseline

# Optional paid retry for failed judgements using the original answers and evidence
uv run --group eval python scripts/evaluate.py --retry-judge evaluations/reports/baseline
```

Use a fresh output directory for each run. The live command evaluates chat with the current agent model and a separate judge (default `gpt-4.1-mini`, configurable with `--judge`). It sends synthetic evidence to external services and can make several API calls per case. Use only synthetic data. The interactive app does no evaluation work.

Open `report.html` for case review, `scores.csv` for individual metrics or `summary.json` for averages and sample sizes. The git-ignored run directory also includes `run.json` and `results.jsonl` with the original evidence, claims, actions, timings and verdicts. Reports flag incomplete runs and potential numeric mismatches. Check these against the records and the question before interpreting scores.

See [evaluation methodology](docs/architecture.md#agent-evaluation) for metric definitions and limitations. Review the generated references and calibrate judge decisions with a therapist before relying on scores.

## Privacy & Responsible AI
- **Synthetic data only.** The repository contains no real learner data.
- **PII redaction before storage.** Names, phone numbers, emails, ID numbers and addresses are replaced with pseudonymous IDs or placeholders before anything is stored, embedded or sent to OpenAI. The seed script re-scans all stored text and fails if any PII leaked.
- **Data minimisation.** Pinecone stores only vectors and non-identifying metadata. Source records stay in PostgreSQL.
- **Human in the loop.** Outputs are decision support, not diagnoses or medical advice. Medication information is used only for retrieval and matching, never to make recommendations.
- **Transparency.** Every AI claim cites its sources, and claims without a valid citation are flagged. Numbers come from code, not the model.
- **Known limits.** Citations prove a source exists, not that the claim is right; before/during comparisons are descriptive, not causal; and redaction is rule-based. See the [limitations](docs/architecture.md#11-mvp-limitations).
- **Planned:** role-based access control, audit logging, encryption at rest, and alignment with POPIA/GDPR.

## Roadmap
- [ ] Knowledge graph build and relationship-based retrieval
- [x] RAG evaluation harness (retrieval + generation metrics)
- [ ] Cross-encoder reranking
- [ ] Full explainability panel (scores and retrieval path)
- [ ] Dark mode (chart colours are validated for the light theme only)
- [ ] Role-based access and audit logging

## Disclaimer
Vergent is a portfolio project and decision-support prototype. It is not a medical device and does not replace professional clinical judgement.
