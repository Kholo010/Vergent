# Vergent: Architecture

> Scope: **Day 5**. Items marked 🗺️ are planned and not part of this design's implementation. Spec: [README.md](../README.md).

## 1. Design Principles
- **Modular monolith.** One Python app with one Streamlit process. Modules are split by concern, and there are no network hops between them.
- **PostgreSQL is the source of truth.** Pinecone is a derived index and can always be rebuilt from Postgres.
- **Deterministic where possible.** Matching scores, filters and progress statistics are computed in code. The model chooses tools and writes grounded narrative.
- **LangChain.** One conversational agent uses the three existing services. LangChain also provides text splitting, embedding and chat clients. Retrieval logic stays in plain, testable functions.
- **Privacy by default.** Stored evidence is redacted before indexing. Free-form chat prompts are sent to OpenAI as entered, so use synthetic data only.

## 2. High-Level System Architecture

```mermaid
flowchart LR
    subgraph UI["Streamlit UI (app/)"]
        Chat[Ask Vergent]
        P1[Learner Matching]
        P2[Session Planner]
        P3[Progress Analysis]
    end

    subgraph Core["vergent/ (Python package)"]
        A[LangChain create_agent]
        S[services<br/>matching · planning · progress]
        R[retrieval<br/>filters · semantic · keyword · RRF · aggregation]
        G[generation<br/>context builder · prompts · citations]
        I[ingestion<br/>redact · chunk · embed · upsert]
        D[db<br/>repositories · SQL]
    end

    PG[(PostgreSQL<br/>records · metadata · full-text)]
    PC[(Pinecone<br/>chunk vectors + metadata)]
    OA[[OpenAI API<br/>embeddings · chat]]

    Chat --> A -->|three tools| S
    A --> OA
    P1 & P2 & P3 --> S
    S --> H[Shared Hybrid RAG] --> R --> D --> PG
    R --> PC
    R -->|query embedding| OA
    S --> G -->|chat completion| OA
    S --> D
    I --> D
    I --> PC
    I -->|embeddings| OA
```

**Request flow:** UI page → service (use case) → retrieval (filters + 2 searches + RRF) → aggregation/context → LLM → validated, cited answer → UI.

### 2.1 Conversational requests

`app/pages/4_Chat.py` binds a conversation to a learner selected in the UI. Changing the learner clears the conversation. The agent receives up to four recent successful exchanges to interpret follow-ups. It receives no previous tool messages or source registry. The selected ID is validated in Python and captured in the tools. The model cannot supply a replacement learner ID or raw filters.

`vergent/agent.py` uses a single [LangChain create_agent](https://docs.langchain.com/oss/python/langchain/agents) loop with three registered tools. Before each model request cycle, the agent loads the selected learner's redacted PostgreSQL profile and registers it as `P1`. A separate learner context message supplies the profile as evidence. Direct profile questions can be answered with a clickable `P1` citation. Explicit workflow terms such as “progress”, “similar learners” and “plan” require a tool call. For other wording the model chooses whether to call a tool. A profile alone cannot support a workflow that returned no evidence. The model chooses the tool and can request further tools sequentially. Overall progress uses a single call with a null domain to cover all domains. Each tool calls a deterministic service with standalone narrative generation disabled. Only the agent synthesises the final chat answer.

| Tool | Scope and evidence |
|---|---|
| `match_learners` | Exclude the target from candidates. Return up to five ranked peers, computed overlap, effects and evidence. |
| `analyse_progress` | Restrict records and measures to the selected learner and inclusive period. When both dates are omitted, use the past six calendar months through today and show the actual dates in the answer. An optional domain narrows measures and interventions. An empty measurement set cannot support a trend. |
| `plan_session` | Search the selected learner's history through today for a user-supplied goal or therapy type of up to 500 characters. Ask for clarification before planning if neither is supplied. Require retrieved record evidence before drafting. |

`services/rag.py` constructs the mandatory learner and date filters for all three services. Matching alone can request peers. Once RRF produces candidate IDs, the retrieval service checks the authoritative PostgreSQL rows against the filters again before learner aggregation. This prevents stale vector metadata from introducing an excluded record.

LangChain middleware limits a turn to three tool calls and four model calls. Tool execution is serial within a turn, while each retrieval runs semantic and keyword search concurrently. The [provider structured response](https://docs.langchain.com/oss/python/langchain/structured-output) contains claims, citation labels and an insufficient-evidence flag. Each turn assigns fresh labels to the returned profiles, computed statistics and records. A claim must have text and all its labels must resolve. Unknown labels, inline markers or missing citations cause the entire claim to be withheld. Only validated text reaches chat. The application builds `AgentResponse` with `answer`, `citations`, `tools_executed`, `limitations` and `insufficient_evidence`. Tool names and source contents come directly from execution. With no supported claims, the UI reports insufficient evidence. API errors and execution limits appear as request failures with diagnostic details.

## 3. Data Ingestion & Embedding Pipeline

```mermaid
flowchart LR
    A[Synthetic seed data<br/>JSON/CSV] --> B[Load into Postgres<br/>learners · meds · home · records · measures]
    B --> C[Redact PII<br/>names/contacts → pseudonyms]
    C --> D[Chunk<br/>LangChain recursive text splitter]
    D --> E[Attach metadata<br/>learner_id · record_type · date · diagnoses · meds · household]
    E --> F[Write chunks to Postgres<br/>tsvector generated column]
    E --> G[Embed<br/>OpenAI text-embedding-3-small]
    G --> H[Upsert to Pinecone<br/>id = chunk_id]
```

| Step | Detail |
|---|---|
| Load | `scripts/seed.py` calls `vergent/data/generator.py`, which deterministically generates 30 fictional learners (Faker + templates, fixed seed) with 12 months of session notes, assessments and progress measures, about 1.2k records. Every object is a Pydantic model, and the whole seed is checked for referential integrity. |
| Redact | `ingestion/redact.py` uses a regex + known-names dictionary to replace learner names with `L-0xx`, guardian names with `[GUARDIAN]`, and emails, phone numbers, SA ID numbers and addresses with `[EMAIL]`, `[PHONE]`, `[ID_NUMBER]`, `[ADDRESS]`. It runs **before** anything is stored, so no raw PII reaches Postgres, OpenAI or Pinecone. The seed script then re-scans all stored text and fails on any leak. |
| Chunk | `RecursiveCharacterTextSplitter.from_tiktoken_encoder` with 512 tokens, 64 tokens of overlap and `o200k_base`. Most session notes fit in one chunk. |
| Metadata | Denormalised filter fields are copied onto every chunk, so both stores can filter without joins. Dates are stored as integer `YYYYMMDD` for Pinecone range filters. |
| Persist | Chunks are written to Postgres first, then upserted to Pinecone with the **same `chunk_id`**. Re-running is idempotent (upsert by id). |
| Rebuild | `scripts/build_index.py --rebuild` re-embeds from Postgres, which is how drift between the two stores is fixed. |

## 4. Hybrid RAG Retrieval Pipeline

```mermaid
sequenceDiagram
    participant Svc as Service
    participant F as Filters
    participant PC as Pinecone (semantic)
    participant PG as Postgres FTS (keyword)
    participant RRF as RRF Fusion
    participant Agg as Aggregator

    Svc->>F: SearchFilters(learner_ids, record_types, date range, diagnoses, meds, household)
    par Semantic
        F->>PC: query(embedding, top_k=20, filter=to_pinecone())
        PC-->>RRF: ranked chunk_ids
    and Keyword
        F->>PG: BM25 over English lexemes, WHERE to_sql(), LIMIT 20
        PG-->>RRF: ranked chunk_ids
    end
    RRF->>Agg: fused chunk list (score, ranks from each source)
    Agg-->>Svc: chunks + learner-level groups
```

### 4.1 Structured Filtering
A single `SearchFilters` Pydantic model (`retrieval/filters.py`) is translated twice: `to_pinecone()` produces a metadata filter dict (`$in`, `$gte`, `$lte`), and `to_sql()` produces a parameterised `WHERE` clause. Both searches therefore see exactly the same candidate set. Filters are applied **before** ranking, not after, so `top_k` is never wasted on excluded records. List filters match if *any* value matches (array overlap for `diagnoses`/`medications`), and different filters are ANDed. A test checks that both translations select identical chunk sets, and against the live index no Pinecone result has violated the SQL filter.

| Filter | Pinecone | Postgres |
|---|---|---|
| Learner(s) / exclude learner | `learner_id $in / $nin` | `learner_id = ANY(%s)` |
| Record type | `record_type $in` | `record_type = ANY(%s)` |
| Date range | `record_date $gte/$lte` (int) | `record_date BETWEEN` |
| Diagnoses / medications | `diagnoses $in`, `medications $in` (list fields) | `diagnoses && %s` (array overlap) |
| Household type | `household_type $eq` | `household_type = %s` |

### 4.2 Semantic Search
The query is embedded with the same OpenAI model used at ingestion, then `index.query(vector, top_k=20, filter, include_metadata=False)` runs through the Pinecone client directly. It returns `(chunk_id, rank)`. The native Pinecone client keeps vector metadata restricted to the whitelist (§10).

### 4.3 Keyword Search
PostgreSQL stores English stems and positions in `chunks.tsv`. The repository calculates BM25 over the filtered corpus. Each distinct query stem contributes once, using its term frequency, document frequency, document length and average length. The score sums `ln(1 + (N - df + 0.5)/(df + 0.5)) * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * dl/avgdl))`. Matching any stem is sufficient. Ties break by chunk ID. Computing corpus statistics at query time is practical for the synthetic dataset and would need optimisation at scale.

### 4.4 Reciprocal Rank Fusion
```
score(chunk) = Σ_source 1 / (k + rank_source(chunk))     k = 60
```
- Only ranks are used, so cosine and BM25 scores never need calibrating against each other.
- A chunk found by both sources is naturally boosted.
- The fused list is cut to `top_n = 12`, and each chunk keeps its `semantic_rank` / `keyword_rank` for transparency in the UI.
- Ties are broken by the best single-source rank, then by chunk id, so results are deterministic.
- **Graceful degradation:** both sources run in parallel. If one fails with an external-API error (missing key, no OpenAI credits, Pinecone unavailable), the search continues with the other and returns a warning. Other exceptions propagate.
- Chunk ids returned by Pinecone but missing from Postgres (a stale index) are dropped with a warning to run `build_index.py --rebuild`.

## 5. Learner-Level Aggregation & Context Construction

### 5.1 Aggregation
Each chunk carries a `learner_id`, so fused chunks are grouped by learner:
```
learner_score = sum of that learner's top-3 chunk RRF scores
```
Taking only the top 3 stops learners with many notes from winning on volume alone. Learners are aggregated over **all** fused candidates, not just the `top_n` chunks returned for context. This drives **learner matching**: the query is built from the target learner's profile (diagnoses, medications, home environment, current goals), the target learner is excluded with `$nin`, and the results are ranked by `learner_score`. Each match also gets a **structured overlap** computed in code from the two profiles (shared diagnoses, shared current medications, same household type and routine stability, shared intervention domains), so it has an explainable reason as well as a similarity score. "What worked" comes from that learner's measured intervention effectiveness (§6).

### 5.2 Context Construction
`generation/context.py` assembles a token-budgeted prompt context (about 6k tokens):
1. **Structured profile block** from Postgres: diagnoses, current medications, home environment summary, active interventions. Facts come from the database, not retrieval.
2. **Computed statistics** (progress use case): per-domain score trends and before/during-intervention deltas, computed in pandas.
3. **Evidence block**: fused chunks ordered by score, each labelled `[S1]…[Sn]`, with record type and date. When over budget, the lowest-scoring chunks are dropped first.

Profiles and statistics are citable too, labelled `[P1]…` and `[M1]…`, so a claim drawn from the database or from pandas can be grounded just like one drawn from a note. Profile and statistic blocks are always included; only evidence is trimmed to the budget, which is counted with `tiktoken`.

A `source_map {P1|M1|S1: Source, …}` is returned alongside the context for citation resolution. Each `Source` keeps its kind, title, text and (for evidence) chunk id, date and retrieval ranks.

## 6. LLM Generation with Source Citations
- **Model:** OpenAI chat model (default `gpt-4o-mini`, configurable), called through LangChain `ChatOpenAI` with `temperature=0.2`.
- **Prompt rules:** answer only from the supplied context; cite every claim with `[Sx]`; reply "insufficient evidence" when the context does not support an answer; never diagnose, prescribe or change medication.
- **Standalone form output:** the response must match a Pydantic schema per use case, for example:
  ```python
  class SessionPlan(BaseModel):
      goals: list[CitedItem]
      activities: list[CitedItem]
      accommodations: list[CitedItem]
      rationale: CitedItem


  class CitedItem(BaseModel):
      text: str
      citations: list[str]  # ["S1", "S4"]
  ```
- **Citation validation** (`generation/citations.py`): every citation is checked against `source_map`. Citation markers the model puts in the text are moved to `citations`, unknown IDs are removed, and any item left with no valid citation is flagged "unsupported" in the UI. The `supported` and `dropped_citations` fields are hidden from the schema sent to the model. Selecting a citation opens its source in a popover. Record citations also show the record type, date, learner, retrieval ranks and chunk ID. Each chat turn resolves labels against its own sources.
- **Validation checks existence, not truth.** A claim can cite real blocks and still misread them. In testing, matching once called two learners "both two-parent, high routine stability" when the target was single-parent, medium. The fix was to stop asking the model to compare profiles: matching now gets a computed **Overlap** block that states similarities *and* differences, and the prompt confines "why similar" to it.
- **One call per match.** Asked for a list of explanations, gpt-4o-mini often returned a single entry. Matching therefore makes one `MatchExplanation` call per matched learner, in parallel, which guarantees coverage.
- **Degradation:** if the LLM call fails with an external-API error, services still return their deterministic results (rankings, overlap, statistics) with `narrative=None` and a warning.

| Use case | Retrieval query | Deterministic part | LLM part |
|---|---|---|---|
| Learner matching | Target learner profile text, excluding the target | Ranking, structured overlap, matches' intervention effectiveness | Short "why similar / what worked" summary, one call per match |
| Session planning | Planner's goal + learner filter | Profile and active interventions | Cited session plan |
| Progress & effectiveness | Domain/intervention terms + learner + date filter | Trends, before/during deltas (pandas) | Cited narrative interpretation |

## 7. Database Entity Relationship Diagram

```mermaid
erDiagram
    LEARNERS ||--o{ LEARNER_MEDICATIONS : takes
    LEARNERS ||--|| HOME_ENVIRONMENTS : lives_in
    LEARNERS ||--o{ RECORDS : has
    LEARNERS ||--o{ INTERVENTIONS : receives
    LEARNERS ||--o{ PROGRESS_MEASURES : measured_by
    INTERVENTIONS |o--o{ PROGRESS_MEASURES : evaluated_by
    RECORDS ||--o{ CHUNKS : split_into

    LEARNERS {
        text learner_id PK "pseudonym L-0xx"
        int birth_year
        text[] diagnoses
        text support_level
        text communication_profile
    }
    LEARNER_MEDICATIONS {
        serial id PK
        text learner_id FK
        text medication_name
        text dosage
        date start_date
        date end_date
    }
    HOME_ENVIRONMENTS {
        text learner_id PK, FK
        text household_type
        text[] home_languages
        int siblings
        text routine_stability
        text notes_redacted
    }
    RECORDS {
        serial id PK
        text learner_id FK
        text record_type "session_note | assessment | report"
        date record_date
        text title
        text body_redacted
    }
    CHUNKS {
        text chunk_id PK "= Pinecone vector id"
        int record_id FK
        text learner_id FK
        int chunk_index
        text text
        tsvector tsv "generated, GIN index"
        text record_type "denormalised"
        date record_date "denormalised"
        text[] diagnoses "denormalised"
        text[] medications "denormalised"
        text household_type "denormalised"
    }
    INTERVENTIONS {
        serial id PK
        text learner_id FK
        text name
        text domain "communication | social | motor | regulation | academic"
        date start_date
        date end_date
    }
    PROGRESS_MEASURES {
        serial id PK
        text learner_id FK
        int intervention_id FK "nullable"
        text domain
        text measure
        numeric score
        date measured_at
    }
```

Raw (unredacted) text is never stored in the MVP. Seed data is redacted on load, so `*_redacted` columns are the only text columns. The filter fields are denormalised onto `CHUNKS` on purpose, so keyword search needs no joins and its filters mirror Pinecone's metadata exactly.

## 8. Component Responsibilities

```
app/                         Streamlit pages: input widgets, rendering, no business logic
  Home.py                    landing page, page links, system status (DB counts, key status)
  pages/1_Learner_Matching.py · 2_Session_Planner.py · 3_Progress_Analysis.py · 4_Chat.py
  components.py              shared UI: learner picker, error handling, cited items + source
                             badges, effects table, Altair progress chart, disclaimer footer
.streamlit/config.toml       light theme, headless server, no usage stats
vergent/
  config.py                  pydantic-settings: API keys, model names, top_k, RRF k, token budget
  models.py                  Pydantic domain models, used at every boundary
  data/catalog.py            closed vocabularies (StrEnums) and the fictional domain catalog
  data/generator.py          deterministic synthetic dataset generator
  db/connection.py           psycopg connection pool
  db/repositories.py         SQL for learners, profiles, chunks, keyword search, progress measures
  db/schema.sql              DDL + indexes
  ingestion/redact.py        PII redaction + leak detection
  ingestion/pipeline.py      chunk → metadata → embed → write Postgres + Pinecone
  retrieval/filters.py       SearchFilters + to_pinecone() / to_sql()
  retrieval/semantic.py      Pinecone query
  retrieval/keyword.py       Postgres FTS query (via repositories)
  retrieval/fusion.py        reciprocal_rank_fusion(), aggregate_by_learner() (pure functions)
  retrieval/hybrid.py        hybrid_search(): runs both searches, fuses, aggregates by learner
  errors.py                  recognised OpenAI/Pinecone failures + short actionable messages
  generation/context.py      context builder + source_map
  generation/schemas.py      Pydantic output schemas (CitedItem, SessionPlan, ...)
  generation/prompts.py      shared safety rules + prompt template per use case
  generation/citations.py    citation validation (pure function)
  generation/llm.py          OpenAI call via LangChain, Pydantic parsing, degradation
  agent.py                   conversational agent, tool limits and source validation
  services/rag.py            scoped hybrid retrieval for each service
  services/matching.py       use case orchestration (one function each)
  services/planning.py
  services/progress.py       + pandas trend / effectiveness stats; returns raw measures for the chart
scripts/  init_db.py · seed.py · build_index.py · search.py (hybrid search CLI)
tests/    unit: models, generator, redact, pipeline, filters, fusion, aggregation, context, citation
          validation (mocked OpenAI/Pinecone); integration: test_db, retrieval, services (skipped if
          PostgreSQL is down); UI smoke: test_app (Streamlit AppTest drives every page with a fake LLM)
```

The chat page calls the agent, and the standalone forms call services directly. Services share retrieval, generation and database helpers. Matching and planning reuse intervention statistics from the progress service.

## 9. Architectural Decisions

| # | Decision | Rationale | Trade-off |
|---|---|---|---|
| 1 | Modular monolith with Streamlit as the only runtime | Fits a small deployment, with one deploy unit and simple debugging | Not horizontally scalable; an API layer can be extracted later |
| 2 | Postgres is the source of truth; Pinecone is a derived index | One authoritative store; the index can always be rebuilt | Two writes on ingest; small risk of drift (handled by rebuild) |
| 3 | BM25 in PostgreSQL | No extra models or infrastructure; exact-term matching; same filters as the SQL data | Corpus statistics are computed per search |
| 4 | RRF (k=60) for fusion | No score normalisation or tuning; robust and well understood | Ignores score magnitude |
| 5 | Shared `SearchFilters` translated to both stores | Guarantees the same candidate set in both searches | Filter fields must be denormalised onto chunks |
| 6 | Learner aggregation = sum of top-3 chunk scores | Simple, explainable, and resistant to note volume | Heuristic; monitor matching quality on the evaluation set |
| 7 | Statistics in pandas, narrative in LangChain | The underlying computations are reproducible | Effectiveness is descriptive, not causal |
| 8 | LangChain agent and model clients with direct Pinecone access | Shared retrieval and explicit metadata controls | Chat requires a tool-capable model with structured output |
| 9 | Pydantic structured output + citation validation | Machine-checkable grounding; the UI can show unsupported claims | Slightly more prompt engineering |
| 10 | One agent with bounded tool execution | Simple routing for compound questions | Complex workflows may exceed the turn budget |
| 11 | Pydantic models at every boundary (seed → DB → chunks → Pinecone) | Invalid data fails fast; the Pinecone metadata whitelist is enforced by the `PineconeMetadata` schema (`extra="forbid"`) | A little conversion code at the DB boundary |
| 12 | Keyword search ORs query terms | Long natural-language queries (learner profiles) still match; ranking rewards coverage | Less precise than AND for short queries, which RRF and semantic search offset |
| 13 | Degrade to the remaining source when an external API fails | Search keeps working without OpenAI/Pinecone (e.g. no credits) | Quality drops silently unless the warning is shown, so the UI must display `warnings` |
| 14 | Profiles and statistics are citable blocks (`P`, `M`) | Every claim can be grounded, not only claims from notes, so validation can stay strict | Larger context; fixed blocks are never trimmed |
| 15 | Standalone matching form with computed overlap and one optional LLM call per match | Removes a real hallucination (the model comparing profiles) and guarantees every match is explained | N small calls instead of one |
| 16 | Effectiveness verdicts from fixed thresholds (±5 points, ≥1 baseline and ≥2 during measures) | Deterministic and explainable | Arbitrary cut-offs; descriptive only |
| 17 | Clickable citations under each claim and expandable source lists | Therapists can inspect sources without leaving the answer | A source can be relevant without supporting the entire claim |
| 18 | Progress chart: one y-axis (0–100), fixed domain colours, direct end labels, intervention rules, table view | Readable and accessible; colour is never the only identity cue | Light theme only; dark mode is 🗺️ |
| 19 | End-to-end smoke tests with Streamlit `AppTest` and a fake LLM | Every page is exercised in CI without API keys or cost | Does not test the real model's output quality |

## 10. Privacy Safeguards
- **Synthetic data only.** No real learner data exists in the repository or the database.
- **Redaction at the boundary.** PII is redacted on load, before chunking, embedding or any API call.
- **Pseudonymous identifiers.** `learner_id` values (`L-0xx`) carry no personal information.
- **Metadata whitelist.** Pinecone receives only `chunk_id`, `learner_id`, `record_type`, `record_date`, `diagnoses`, `medications` and `household_type`. Chunk text is stored only in Postgres and is fetched by id after retrieval.
- **Bounded LLM role.** The prompt forbids diagnoses and medication advice. Every output carries a decision-support disclaimer.
- **Secrets.** API keys live in `.env`, which is git-ignored; `.env.example` holds only placeholders.
- **Minimal logging.** Application logs record query metadata and chunk ids, not note text.
- 🗺️ Planned: authentication and role-based caseload access, audit log table, encryption at rest, data-retention policy, POPIA/GDPR review.

### Agent evaluation

The [CLI](../scripts/evaluate.py) calls the same learner-scoped `ask` as chat, with up to four independent turns in flight. An optional observer records the profile and each tool's sources after filtering, token budgeting and relabelling. The response retains accepted claims internally. The displayed answer and routing are unchanged. The harness evaluates chat independently of the standalone forms.

The 50 cases cover ten profile questions, eight each for matching, progress and planning, six combined requests, five missing facts and five clarification or learner-scope checks. Profile references and score endpoints come from seed 42. Other cases use expected behaviour and task criteria. These are synthetic fixtures pending expert review. Keep the seed, index, model settings and date consistent when comparing runs.

- **Faithfulness** uses RAGAS on factual statements extracted from accepted claims against all supplied source blocks. The judge is instructed to separate suggested activities from their factual premises. RAGAS answer relevance compares the prompt with questions generated from the answer. Its similarity score is a proxy for relevance.
- **Citation accuracy** counts distinct claim–label links credited by the judge divided by all such links. **Completeness** counts factual statements supported by at least one attached citation divided by all factual statements. The judge sees the cited subset and must assign labels within each claim. Missing claim indices or invented labels invalidate a judgement. A separate reference check allows rounding.
- **Context precision and recall** use unique retrieved chunk IDs in eight progress questions. Relevant chunks are session notes for the requested domain and period. Assessments can also be useful but are outside this label definition. Precision divides hits by returned chunks and recall divides hits by all labelled chunks. At most 12 chunks are returned by default, so full recall can be impossible. Compare at the same retrieval limit.
- **Behaviour** checks answer, clarification, abstention or scope correction. Tool selection compares executed tool names including multiplicity, ignoring order. An attempted call stopped before execution is absent. Isolation checks source ownership and permits peer records only from matching on a case requesting matching. This checks context scope, not access permissions.
- Means are per eligible case. Missing scores are excluded and sample sizes shown. Inspect answer rate, errors and abstention accuracy alongside faithfulness. Agent failures cannot earn abstention credit. Latency excludes judging. Retrying failed judgements retains the original response and records the earlier error.

Judge verdicts can overlook unsupported details, conflate suggestions with facts or miss valid paraphrases. Numeric flags compare literal values to the cited text and may include user-requested durations or rounded scores. They prompt review and do not change the measured scores. Targets are provisional engineering goals.

## 11. MVP Limitations
- **No authentication or access control.** Any user of the running app can see all synthetic learners.
- **Rule-based redaction.** Regex/dictionary redaction can miss PII in free text. This is acceptable only because the data is synthetic.
- **No reranking.** Retrieval labels cover a subset of progress queries.
- **No knowledge graph.** Relationship questions (e.g. "learners on medication X who responded to intervention Y") rely on structured filters plus retrieval, not graph traversal.
- **Descriptive effectiveness only.** Before/during deltas do not control for confounders and are not causal evidence. The system prompt forbids causal wording, but the model does not always comply, so the therapist must read narratives critically.
- **Citations prove a source exists, not that the claim is right.** Matching's main risk is reduced by the Overlap block; other narratives can still misread their sources. The offline benchmark estimates this risk and requires human calibration.
- **Synchronous, single-user.** Ingestion runs as a script; the app makes blocking API calls.
- **Light theme only.** The chart palette is validated for the light surface; dark mode is 🗺️.
- **English only.** FTS uses the `english` configuration, and prompts are English.
- **Two-store consistency** depends on running `build_index.py` after data changes.

## 12. Delivery Plan

| Day | Deliverable |
|---|---|
| 1 | ✅ Schema, config, synthetic data generator, redaction, ingestion to Postgres + Pinecone |
| 2 | ✅ `SearchFilters`, semantic + keyword search, RRF, learner aggregation, unit tests |
| 3 | ✅ Context builder, prompts, structured generation + citation validation, three services |
| 4 | ✅ Streamlit pages, citation UI, README/architecture polish, end-to-end smoke test |
| 5 | ✅ LangChain agent, multi-tool chat, scoped BM25 and Pinecone retrieval, validated sources |
| 6 | ✅ Learner context, linked citations and session clarification |
| 7 | ✅ Offline agent benchmark, RAGAS, citation review and reports |
