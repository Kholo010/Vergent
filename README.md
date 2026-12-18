# Vergent

**AI-powered therapeutic intelligence for therapists working with neurodivergent learners.**

> 🚧 **Status:** MVP in active development. Features are marked **✅ MVP** (current build scope) or **🗺️ Planned** (roadmap).

## Problem Statement
Therapists who support neurodivergent learners hold large amounts of clinical, behavioural and developmental information. It is spread across session notes, assessments, medication records and reports on the home environment. Because it is so fragmented, it is slow and hard to spot meaningful patterns, find learners with similar profiles, or design personalised interventions.

## Proposed Solution
A secure AI-powered decision-support platform that uses **Advanced Hybrid Retrieval-Augmented Generation** to retrieve, correlate and synthesise learner information, supporting personalised therapy planning and longitudinal developmental analysis.

## Features

| Use case | Description | Status |
|---|---|---|
| **Intelligent learner matching** | Find learners with similar developmental characteristics, medications and home environments, and see which interventions worked for them | ✅ MVP |
| **Personalised session planning** | Generate session plans (goals, activities, accommodations) grounded in the learner's history, with citations | ✅ MVP |
| **Progress & intervention effectiveness analysis** | Track development over time and assess how effective each intervention has been | ✅ MVP |
| Source citations for every response | Each answer links back to the records it drew on | ✅ MVP |
| Knowledge graph build & relationship-based retrieval | Build a graph of learners, diagnoses, interventions and goals, and traverse it during retrieval | 🗺️ Planned |
| RAG evaluation | Retrieval and generation quality metrics (see Evaluation Strategy) | 🗺️ Planned |
| Cross-encoder reranking | Re-score fused results for higher precision | 🗺️ Planned |
| Role-based access & audit logging | Limit each therapist to their own caseload and log every query | 🗺️ Planned |
| Explainability panel | Show the retrieved chunks, scores and retrieval path behind each answer | 🗺️ Planned |

## Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| UI | Streamlit |
| RAG orchestration | LlamaIndex |
| Structured data, metadata & keyword search | PostgreSQL |
| Vector store (semantic search) | Pinecone |
| Embeddings & generation | OpenAI |

## Architecture Overview

```
                ┌───────────────────────────┐
 Learner data ─►│ Ingestion (LlamaIndex)    │  redact PII → chunk → attach metadata → embed
                └─────┬───────────────┬─────┘
                      ▼               ▼
              ┌──────────────┐  ┌──────────────┐
              │  PostgreSQL  │  │   Pinecone   │
              │ records,     │  │ dense vectors│
              │ metadata,    │  │ + metadata   │
              │ full-text    │  │              │
              └──────┬───────┘  └──────┬───────┘
  Query ──► metadata filters ──► keyword search │ semantic search
                      └──────► RRF fusion ◄─────┘
                                  ▼
                       OpenAI LLM (grounded prompt)
                                  ▼
                   Streamlit: answer + cited sources
```

**Hybrid retrieval (MVP)**
1. **Structured metadata filtering**: narrow the search by learner, record type, date range, diagnosis, medication or home-environment attributes.
2. **Semantic search**: OpenAI embeddings queried in Pinecone.
3. **Keyword search**: PostgreSQL full-text search, for exact clinical terms, medication names and assessment codes.
4. **Reciprocal Rank Fusion (RRF)**: merge the two ranked lists into a single result set.
5. **Grounded generation**: the OpenAI model answers only from the retrieved context and cites its sources.

See [docs/architecture.md](docs/architecture.md) for the full design.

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

uv run streamlit run app/Home.py                 # UI (Day 4)
```

**Development:** `uv run pytest` (DB tests run automatically when PostgreSQL is up, using a separate `vergent_test` database), `uv run ruff check .`, `uv run ruff format .`, `uv run ty check`.

## Evaluation Strategy 🗺️ Planned
Evaluation is not part of the MVP. The planned approach scores retrieval and generation against a hand-labelled question set built on the synthetic data:

- **Retrieval:** Recall@k, MRR and nDCG, comparing semantic-only, keyword-only and hybrid + RRF retrieval.
- **Generation:** faithfulness (claims supported by context), answer relevance and citation accuracy, scored by an LLM judge and spot-checked by hand.
- **Safety:** checks that the system declines to diagnose or prescribe, and that it says when the evidence is insufficient.

## Privacy & Responsible AI
- **Synthetic data only.** The repository contains no real learner data.
- **PII redaction before external calls.** Names and identifiers are replaced with pseudonymous IDs before any text reaches OpenAI or Pinecone.
- **Data minimisation.** Pinecone stores only vectors and non-identifying metadata. Source records stay in PostgreSQL.
- **Human in the loop.** Outputs are decision support, not diagnoses or medical advice. Medication information is used only for retrieval and matching, never to make recommendations.
- **Transparency.** Every response cites the records it is based on.
- **Planned:** role-based access control, audit logging, encryption at rest, and alignment with POPIA/GDPR.

## Roadmap
- [ ] Knowledge graph build and relationship-based retrieval
- [ ] RAG evaluation harness (retrieval + generation metrics)
- [ ] Cross-encoder reranking
- [ ] Explainability panel
- [ ] Role-based access and audit logging

## Disclaimer
Vergent is a portfolio project and decision-support prototype. It is not a medical device and does not replace professional clinical judgement.
