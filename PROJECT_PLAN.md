# Autonomous Research Agent — Project Blueprint

> **One-liner:** An autonomous multi-agent research engine that takes a natural-language question, plans a research strategy, searches and reads multiple web sources, cross-verifies claims, filters unreliable content, and produces a structured, fully-cited research report — powered entirely by free / open-source AI models.

---

## 1. Why This Project Is Resume-Worthy

This project demonstrates skills that companies hiring for AI/ML/Backend roles actively screen for in 2026:

| Skill Signal | Where It Shows Up |
|---|---|
| **Agentic AI / Multi-agent orchestration** | LangGraph state machine with Planner → Searcher → Reader → Verifier → Writer agents |
| **RAG (Retrieval-Augmented Generation)** | Embedding-based chunk retrieval, vector store, semantic reranking |
| **LLM engineering without paid APIs** | Local inference (Ollama) + free-tier fallback (Groq) behind a provider abstraction |
| **Production backend engineering** | Async FastAPI, SSE streaming, Pydantic v2 schemas, structured logging |
| **Information reliability / evaluation** | Cross-source claim verification, source credibility scoring, hallucination guards |
| **DevOps & quality** | Docker, docker-compose, GitHub Actions CI, pytest, ruff, pre-commit |
| **LLM observability** | Langfuse (open-source) tracing of every agent step |

**Resume bullets you'll be able to write honestly after building this** (keep for later):

- Built an autonomous multi-agent research system using **LangGraph** that decomposes natural-language queries into research plans, orchestrating 5 specialized agents (planner, searcher, reader, verifier, writer) through a cyclic state graph with conditional routing and self-correction loops.
- Implemented a **cross-verification pipeline** that extracts atomic claims from web sources, clusters them via sentence-transformer embeddings, and scores agreement across independent sources — flagging single-source and contradicted claims in the final report.
- Designed a **provider-agnostic LLM layer** supporting fully-local inference (Ollama / Llama 3.1) and free cloud fallback (Groq), enabling zero-cost operation with automatic failover and per-step model routing (small model for extraction, large for synthesis).
- Shipped a production-grade **async FastAPI** service with Server-Sent Events for live research progress, containerized with Docker and covered by CI (pytest, ruff) on GitHub Actions.

---

## 2. High-Level Architecture

```mermaid
flowchart TD
    U[User: natural-language query] --> API[FastAPI /research endpoint]
    API --> G{LangGraph Orchestrator}

    G --> P[Planner Agent<br/>decompose query into sub-questions]
    P --> S[Searcher Agent<br/>DuckDuckGo / SearXNG / Tavily-free]
    S --> R[Reader Agent<br/>fetch + extract + chunk + embed]
    R --> V[Verifier Agent<br/>claim extraction + cross-source check]
    V -->|gaps found| P
    V -->|sufficient evidence| W[Writer Agent<br/>synthesize cited report]
    W --> QA[Critic Agent<br/>self-review: citations valid? claims grounded?]
    QA -->|revise| W
    QA -->|approved| OUT[Structured Report<br/>Markdown + JSON + citations]

    subgraph Storage
        VS[(ChromaDB<br/>vector store)]
        C[(SQLite cache<br/>fetched pages)]
    end
    R <--> VS
    R <--> C

    subgraph LLM Layer
        L1[Ollama - local<br/>Llama 3.1 8B / Qwen 2.5 7B]
        L2[Groq free tier<br/>Llama 3.3 70B fallback]
    end
    G -.-> L1
    G -.-> L2

    OBS[Langfuse - self-hosted<br/>traces every agent step] -.-> G
```

### The core loop (what makes it "autonomous")

1. **Plan** — LLM breaks the query into 3–6 sub-questions and search strategies.
2. **Search** — runs multiple search queries per sub-question, deduplicates URLs.
3. **Read** — fetches pages, extracts main content, chunks, embeds, stores.
4. **Verify** — extracts claims, checks each claim against ≥2 independent sources, scores source credibility, detects contradictions.
5. **Reflect** — if evidence gaps or contradictions exist, generates *new* search queries and loops back (bounded, e.g. max 3 iterations).
6. **Write** — synthesizes a report where every factual sentence carries an inline citation `[1]`, `[2]`.
7. **Critique** — a critic pass validates every citation actually supports its sentence; failed sentences are rewritten or dropped.

The reflect loop (step 5) and critic loop (step 7) are what elevate this from "a RAG script" to "an agent" — emphasize them in interviews.

---

## 3. Tech Stack (all free / open-source)

| Layer | Choice | Why (interview justification) |
|---|---|---|
| Language | **Python 3.11+** | Ecosystem standard for AI engineering |
| Agent framework | **LangGraph** | Industry-standard for stateful multi-agent graphs (used by Uber, LinkedIn, Elastic); superior to plain LangChain chains for cyclic/conditional flows |
| LLM (primary) | **Ollama** running `llama3.1:8b` + `qwen2.5:7b` | Fully local, zero cost, no tokens, works offline; Qwen is strong at structured/JSON output |
| LLM (fallback) | **Groq API free tier** (`llama-3.3-70b-versatile`) | Free, extremely fast inference for demo day / weak laptops; same open-weight model family |
| LLM abstraction | **LiteLLM** | One interface over Ollama/Groq/anything — lets you say "provider-agnostic design" |
| Web search | **DuckDuckGo** (`ddgs`, no API key) + optional self-hosted **SearXNG** | Zero-cost, no key management; SearXNG = bonus "self-hosted metasearch" talking point |
| Content extraction | **trafilatura** (+ `httpx` async fetching, BeautifulSoup fallback) | Best-in-class open-source main-content extraction; strips ads/nav boilerplate |
| Embeddings | **sentence-transformers** `BAAI/bge-small-en-v1.5` | Local, fast, top of MTEB leaderboard for its size; zero cost |
| Vector store | **ChromaDB** (embedded mode) | Zero-ops local vector DB; swap-to-Qdrant path if asked about scale |
| Claim verification | Embedding similarity clustering + optional **cross-encoder NLI** (`cross-encoder/nli-deberta-v3-small`) | Real entailment checking, not just vibes — a standout differentiator |
| API | **FastAPI** + **SSE** (`sse-starlette`) | Async, typed, auto OpenAPI docs; SSE streams live agent progress to UI |
| Data models | **Pydantic v2** | Strict schemas for every agent's input/output; LLM structured-output validation |
| UI | **Streamlit** (v1) → optional **Next.js** (v2 stretch) | Fast to ship; the API-first design means the UI is swappable |
| Cache | **SQLite** (page cache, dedupe) | No infra; honest answer to "how do you avoid re-fetching?" |
| Observability | **Langfuse** (self-hosted, open-source) | Trace/inspect every LLM call & agent step — the "LLMOps" resume keyword |
| Testing | **pytest** + **pytest-asyncio** + **respx** (HTTP mocking) | Deterministic tests without live LLM/network |
| Quality | **ruff** (lint+format), **pre-commit**, **mypy** (loose) | Signals engineering discipline |
| Packaging | **uv** + `pyproject.toml` | Modern Python tooling (fast, 2025+ standard) |
| Deploy | **Docker** + **docker-compose** (app + Ollama + Langfuse) | One-command reproducible run: `docker compose up` |
| CI | **GitHub Actions** | Lint + type-check + tests on every push |

**Zero-cost guarantee:** the default path (Ollama + DuckDuckGo + local embeddings + ChromaDB + SQLite) requires **no API key and no money**. Groq/Tavily are optional `.env` upgrades.

---

## 4. Agent Design (LangGraph)

### 4.1 Shared State

```python
class ResearchState(TypedDict):
    query: str
    plan: ResearchPlan            # sub-questions + search strategies
    sources: list[Source]         # fetched & extracted documents
    claims: list[Claim]           # atomic claims with per-source support
    gaps: list[str]               # unanswered sub-questions / contradictions
    iteration: int                # bounded loop counter (max 3)
    draft: str | None
    critique: CritiqueResult | None
    report: Report | None
```

### 4.2 Nodes (agents) and routing

| Node | Model tier | Responsibility |
|---|---|---|
| `planner` | large (Groq 70B or local 8B) | Decompose query → `ResearchPlan` (3–6 sub-questions, each with 2–3 search queries, expected source types) |
| `searcher` | none (deterministic) | Execute searches, dedupe URLs, apply domain blocklist/credibility pre-filter, cap at ~15 URLs/iteration |
| `reader` | small (7–8B) | Async-fetch pages, trafilatura-extract, chunk (512 tokens, 64 overlap), embed → ChromaDB; small LLM tags each source with relevance 0–10, drops < 5 |
| `verifier` | small + NLI cross-encoder | Extract atomic claims per sub-question via retrieval; for each claim, find supporting/contradicting chunks across *different domains*; label each claim `corroborated` / `single-source` / `contradicted` |
| `router` (conditional edge) | none | If `gaps` non-empty and `iteration < 3` → back to `planner` (refine mode); else → `writer` |
| `writer` | large | Synthesize report from **verified claims only**; every factual sentence must cite `[n]`; contradictions reported explicitly with both sides |
| `critic` | small | For each sentence+citation pair, check the cited chunk actually entails the sentence; ≤2 revision loops, then force-finalize |

### 4.3 Source credibility scoring (the "filter unreliable content" requirement)

Composite score per source (0–100), computed in `searcher`/`reader`:

- **Domain tier** (hand-curated + heuristic): `.gov`/`.edu`/peer-reviewed/major-wire ≈ 90; established news/docs ≈ 70; blogs/Medium ≈ 45; content farms/SEO spam patterns ≈ 15.
- **Content signals:** author present, publication date present, outbound references, ratio of ads/boilerplate stripped by trafilatura.
- **Cross-agreement:** does this source agree with the corroborated-claim consensus?

Sources below a threshold (default 35) are excluded from synthesis but listed in an appendix ("consulted, excluded"). This transparency is a great demo moment.

### 4.4 Output schema

```python
class Report(BaseModel):
    query: str
    executive_summary: str
    sections: list[Section]          # heading, markdown body with [n] citations
    key_findings: list[Finding]      # claim, confidence, status (corroborated/single-source/contradicted)
    contradictions: list[Contradiction]
    citations: list[Citation]        # n, title, url, domain, credibility_score, accessed_at
    excluded_sources: list[ExcludedSource]
    metadata: ReportMetadata         # iterations, sources_read, model_used, duration
```

Rendered as: Markdown (primary), JSON (API), optional PDF via `weasyprint` (stretch).

---

## 5. Project Structure

```
autonomous-research-agent/
├── pyproject.toml                # uv-managed; deps + ruff + pytest config
├── docker-compose.yml            # app + ollama + langfuse
├── Dockerfile
├── .env.example                  # GROQ_API_KEY= (optional), all else keyless
├── .github/workflows/ci.yml
├── .pre-commit-config.yaml
├── README.md                     # demo GIF, architecture diagram, quickstart
├── src/research_agent/
│   ├── config.py                 # pydantic-settings; model routing table
│   ├── llm/
│   │   ├── client.py             # LiteLLM wrapper: tiers, fallback, retries
│   │   └── structured.py         # JSON-schema-constrained generation + repair
│   ├── agents/
│   │   ├── state.py              # ResearchState + Pydantic models
│   │   ├── planner.py
│   │   ├── searcher.py
│   │   ├── reader.py
│   │   ├── verifier.py
│   │   ├── writer.py
│   │   ├── critic.py
│   │   └── graph.py              # LangGraph wiring: nodes, edges, router
│   ├── tools/
│   │   ├── search.py             # ddgs / SearXNG / Tavily adapters
│   │   ├── fetch.py              # async httpx, robots.txt respect, timeout, retry
│   │   ├── extract.py            # trafilatura + BS4 fallback
│   │   └── credibility.py        # domain tiers + content signals scorer
│   ├── retrieval/
│   │   ├── chunker.py
│   │   ├── embedder.py           # sentence-transformers, batched
│   │   └── store.py              # ChromaDB per-session collections
│   ├── verification/
│   │   ├── claims.py             # atomic claim extraction
│   │   └── nli.py                # cross-encoder entailment
│   ├── report/
│   │   ├── models.py
│   │   └── renderer.py           # md / json / (pdf)
│   ├── api/
│   │   ├── main.py               # FastAPI app factory
│   │   ├── routes.py             # POST /research, GET /research/{id}/events (SSE)
│   │   └── events.py             # progress event bus
│   └── observability.py          # Langfuse callbacks
├── ui/
│   └── app.py                    # Streamlit: query box, live agent timeline, report view
├── tests/
│   ├── unit/                     # chunker, credibility, claim clustering, renderer
│   ├── integration/              # graph run with mocked LLM + mocked HTTP (respx)
│   └── fixtures/                 # canned search results + HTML pages
└── evals/
    ├── questions.jsonl           # 20 benchmark research questions
    └── run_eval.py               # citation-validity %, corroboration rate, latency
```

---

## 6. Build Phases & Milestones

Ordered so you always have something demoable. Estimated at ~4–6 weeks part-time.

### Phase 0 — Foundations (2–3 days)
- Repo scaffolding: `uv init`, pyproject, ruff, pre-commit, pytest skeleton, CI workflow.
- `config.py` with pydantic-settings; `.env.example`.
- LLM layer: LiteLLM client with `small`/`large` tiers, Ollama default, Groq fallback, retry + timeout. Structured-output helper (generate → validate against Pydantic → auto-repair prompt on failure).
- ✅ **Milestone:** `python -m research_agent.llm.client "hello"` works locally via Ollama.

### Phase 1 — Tools: search, fetch, extract (3–4 days)
- `search.py` (ddgs adapter, interface allows SearXNG/Tavily later), `fetch.py` (async httpx, robots.txt, 10s timeout, SQLite cache), `extract.py` (trafilatura → clean text + metadata).
- `credibility.py` v1: domain tiers + content signals.
- Unit tests with fixture HTML; respx-mocked fetch tests.
- ✅ **Milestone:** CLI `research-agent fetch "<query>"` prints top-10 extracted, credibility-scored sources.

### Phase 2 — Retrieval layer (2–3 days)
- Chunker, embedder (bge-small), ChromaDB store with per-research-session collections.
- ✅ **Milestone:** ingest 10 pages, run semantic query, get relevant chunks back.

### Phase 3 — The agent graph (1–1.5 weeks) ← the heart
- `state.py` models; planner, searcher, reader nodes; wire minimal graph (plan → search → read → write) **without** verification first — get an end-to-end cited report ASAP.
- Then add `verifier` (claims + cross-source corroboration), the `router` reflect loop, and `critic`.
- Integration test: full graph run with mocked LLM responses + fixture pages (deterministic, runs in CI).
- ✅ **Milestone:** `research-agent run "What are the health effects of intermittent fasting?"` produces a Markdown report with citations, claim statuses, and a contradiction section.

### Phase 4 — API + UI (4–5 days)
- FastAPI: `POST /research` → id; SSE endpoint streaming events (`planning`, `searching: <query>`, `reading: <url>`, `verifying claim 3/12`, `writing`, `done`).
- Streamlit UI: query input, live agent-activity timeline (this is your demo-GIF money shot), rendered report with expandable citations and the excluded-sources appendix.
- ✅ **Milestone:** end-to-end in the browser with live progress.

### Phase 5 — Observability, evals, polish (3–5 days)
- Langfuse self-hosted via compose; trace every node + LLM call.
- `evals/`: 20 questions; auto-metrics — % sentences with valid citations, corroboration rate, sources consulted, wall-clock time. Put the numbers in the README.
- Dockerfile + compose (app, ollama with model pull, langfuse); README with architecture diagram, demo GIF, quickstart (`docker compose up`), eval results table.
- ✅ **Milestone:** fresh machine → `docker compose up` → working system. This is the "it's real" proof for interviews.

### Stretch goals (only after Phase 5 — each is an extra resume line)
1. **Next.js + Tailwind UI** with streaming report rendering (full-stack signal).
2. **Academic mode:** arXiv + Semantic Scholar APIs (both free) as additional search tools.
3. **PDF ingestion** (`pymupdf`) so the reader handles paper/report links.
4. **Human-in-the-loop:** LangGraph interrupt to let the user approve/edit the plan before execution.
5. **Multi-format export:** PDF via weasyprint, docx via python-docx.
6. **Deploy free:** Hugging Face Spaces (UI + Groq backend) for a live public demo link on the resume.

---

## 7. Key Design Decisions (interview prep — know these cold)

1. **Why LangGraph over CrewAI/AutoGen/plain code?** Explicit state machine → debuggable, testable, supports cycles (reflect loop) and conditional edges; checkpointing for free; you can draw the graph.
2. **Why local models, and how do you handle their weakness?** Zero cost + privacy; mitigated by *model routing* (cheap 7B for extraction/tagging, biggest available for planning/synthesis), *structured-output validation with repair loops*, and *task decomposition* so each call is small and focused.
3. **How do you prevent hallucinated citations?** Writer can only cite chunk IDs that exist in the store; critic re-checks entailment of every sentence–citation pair; sentences that fail are rewritten or dropped. Report metrics quantify it.
4. **How do you define "reliable"?** Composite credibility score (domain tier + content signals + cross-agreement) — transparent and tunable, excluded sources are disclosed, not hidden.
5. **What breaks at scale and what's the path?** ChromaDB→Qdrant, SQLite→Postgres+Redis, in-process graph→queue-backed workers (arq/Celery), per-domain rate limiting. Knowing the path matters more than building it.
6. **Ethics/legality of scraping:** robots.txt respected, rate-limited, cached to avoid re-fetching, user-agent identified, only public pages.

---

## 8. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| 7–8B models produce broken JSON | Structured-output helper with schema-repair reprompt; Qwen 2.5 for JSON-heavy steps; cap retries then degrade gracefully |
| DuckDuckGo rate limits / blocks | Backoff + jitter; SQLite result cache; SearXNG self-hosted fallback; keep Tavily free tier (1k req/mo) as adapter |
| Slow local inference on laptop | Model routing (small model for 80% of calls); Groq fallback flag; async everywhere; report generation is not real-time-critical |
| Paywalled/JS-heavy pages extract poorly | Relevance-tag in reader drops them; fetch more URLs than needed (15 fetched → ~8 used) |
| Agent loops forever | Hard iteration caps (reflect ≤ 3, critic ≤ 2), per-run token/time budget in state |
| Verification is the hard part | Ship corroboration-by-embedding-cluster first (works, simple); add NLI cross-encoder as an upgrade — both are demoable stages |

---

## 9. Definition of Done (v1)

- [ ] `docker compose up` on a clean machine yields a working system with no API keys.
- [ ] A query produces a report in < 5 min (local 8B) with: exec summary, sections with inline citations, key-findings table with corroboration status, contradictions section, full bibliography, excluded-sources appendix.
- [ ] ≥ 95% of factual sentences carry a citation that passes the critic's entailment check (measured by `evals/run_eval.py`).
- [ ] CI green: ruff, mypy, unit + integration tests (no network, no live LLM).
- [ ] README: architecture diagram, 30-sec demo GIF, quickstart, eval-results table, design-decisions section.

---

## 10. First Commands to Start (Phase 0)

```bash
# prerequisites: install uv (https://docs.astral.sh/uv) and Ollama (https://ollama.com)
ollama pull llama3.1:8b
ollama pull qwen2.5:7b

uv init --package autonomous-research-agent
uv add langgraph litellm pydantic pydantic-settings httpx trafilatura \
       ddgs sentence-transformers chromadb fastapi sse-starlette uvicorn \
       streamlit langfuse
uv add --dev pytest pytest-asyncio respx ruff mypy pre-commit
```
