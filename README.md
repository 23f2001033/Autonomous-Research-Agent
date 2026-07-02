# Autonomous Research Agent

An autonomous multi-agent research engine: give it a natural-language question, it plans a
research strategy, searches and reads multiple web sources, cross-verifies claims across
independent domains, filters out unreliable sources, and produces a structured, fully-cited
Markdown/JSON report — with a self-correcting critic pass that checks every citation actually
supports what it's cited for.

Runs entirely on **free, open-source models** (Ollama, local by default) with no API keys and
no per-token cost. See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full architecture write-up and
design rationale.

## How it works

```
plan -> search -> read -> verify --[gaps remain]--> plan (reflect loop, capped)
                                  \--[evidence sufficient]--> write -> critique --[issues]--> write (self-correction loop, capped)
                                                                                \--[approved]--> finalize -> report
```

Built as a [LangGraph](https://github.com/langchain-ai/langgraph) state machine with six agents:

| Agent | Job |
|---|---|
| **Planner** | Breaks the query into sub-questions + search queries; re-plans around evidence gaps |
| **Searcher** | Runs web searches (DuckDuckGo by default, no key needed) and dedupes results |
| **Reader** | Fetches pages, extracts main content, scores credibility & relevance, embeds into a vector store |
| **Verifier** | Extracts atomic claims per sub-question and checks corroboration across independent domains |
| **Writer** | Synthesizes a report where every factual sentence carries a citation, drawn only from verified claims |
| **Critic** | Runs local NLI entailment checks on every cited sentence; sends unsupported ones back to the writer |

A claim is `corroborated` if ≥2 independent domains support it, `single_source` if only one does,
and `contradicted` if sources disagree — all three statuses are shown in the report, including
sources that were consulted but excluded for low credibility.

## Stack

Python 3.12 · LangGraph · LiteLLM (Ollama + Groq fallback) · DuckDuckGo search · trafilatura ·
sentence-transformers (`bge-small-en-v1.5`) · ChromaDB · cross-encoder NLI · FastAPI + SSE ·
Streamlit · pytest · ruff · Docker.

## Quickstart

### Option A — Docker (zero setup)

```bash
docker compose up
```

This starts Ollama (auto-pulling `llama3.1:8b` + `qwen2.5:7b`), the FastAPI backend on
`:8000`, and the Streamlit UI on `:8501`. Open http://localhost:8501.

### Option B — Local dev

```bash
# 1. Install Ollama (https://ollama.com) and pull the models
ollama pull llama3.1:8b
ollama pull qwen2.5:7b

# 2. Install Python deps
uv sync --dev

# 3a. CLI
uv run research-agent "What are the health effects of intermittent fasting?"

# 3b. API + UI
uv run uvicorn research_agent.api.main:app --reload
uv run streamlit run ui/app.py
```

No API key is required for any of the above. Optionally copy `.env.example` to `.env` to add a
free [Groq](https://console.groq.com/keys) key as an LLM fallback, or a `TAVILY_API_KEY` /
`SEARXNG_URL` for a different search backend.

## Development

```bash
uv run pytest              # unit + integration tests (no network, no live LLM — fully mocked)
uv run ruff check src/ tests/
uv run ruff format src/ tests/
uv run mypy src/
```

The integration test (`tests/integration/test_graph_end_to_end.py`) runs the *real* LangGraph
wiring — planning, routing, the reflect loop, the critic loop — with every external call (LLM,
search, fetch, embeddings, NLI) mocked, so it's fast and deterministic while still catching
graph-wiring regressions.

## Project layout

```
src/research_agent/
├── llm/           # provider-agnostic LLM client + schema-validated structured generation
├── tools/         # search, fetch (+ SQLite cache, robots.txt), extract, credibility scoring
├── retrieval/     # chunking, embeddings, ChromaDB vector store
├── verification/  # atomic claim extraction, NLI entailment checks
├── agents/        # the six LangGraph nodes + graph wiring + shared state
├── report/        # report schema + Markdown/JSON renderer
└── api/           # FastAPI app, SSE progress streaming, in-memory run registry
ui/app.py          # Streamlit client
```
