"""LangGraph wiring for the autonomous research pipeline.

    plan -> search -> read -> verify --[gaps remain & budget left]--> plan
                                      \\--[sufficient evidence]--> write -> critique --[issues & budget left]--> write
                                                                                      \\--[approved]--> finalize -> END

Two bounded cycles make this "agentic" rather than a linear pipeline:
  1. The reflect loop (verify -> plan) lets the agent notice it hasn't
     answered part of the question and go search for more evidence.
  2. The critic loop (critique -> write) lets the agent catch and fix its
     own unsupported citations before the report ships.

Both are capped (``max_reflect_iterations`` / ``max_critic_iterations``) so a
run always terminates.
"""

from __future__ import annotations

import time
import uuid

from langgraph.graph import END, StateGraph

from research_agent.agents.critic import critique
from research_agent.agents.finalize import finalize
from research_agent.agents.planner import plan
from research_agent.agents.reader import read_sources
from research_agent.agents.searcher import run_search
from research_agent.agents.state import ResearchState
from research_agent.agents.verifier import verify
from research_agent.agents.writer import write
from research_agent.config import settings


def _route_after_verify(state: ResearchState) -> str:
    gaps = state.get("gaps") or []
    iteration = state.get("iteration", 0)
    if gaps and iteration < settings.max_reflect_iterations:
        return "plan"
    return "write"


def _route_after_critique(state: ResearchState) -> str:
    critique_result = state.get("critique")
    if critique_result is not None and not critique_result.approved:
        return "write"
    return "finalize"


def build_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("plan", plan)
    graph.add_node("search", run_search)
    graph.add_node("read", read_sources)
    graph.add_node("verify", verify)
    graph.add_node("write", write)
    graph.add_node("critique", critique)
    graph.add_node("finalize", finalize)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "search")
    graph.add_edge("search", "read")
    graph.add_edge("read", "verify")
    graph.add_conditional_edges("verify", _route_after_verify, {"plan": "plan", "write": "write"})
    graph.add_edge("write", "critique")
    graph.add_conditional_edges(
        "critique", _route_after_critique, {"write": "write", "finalize": "finalize"}
    )
    graph.add_edge("finalize", END)

    return graph.compile()


def run_research(query: str, session_id: str | None = None) -> ResearchState:
    """Synchronously run the full research graph for a query and return final state."""
    app = build_graph()
    initial_state: ResearchState = {
        "session_id": session_id or str(uuid.uuid4()),
        "query": query,
        "started_at": time.monotonic(),
        "iteration": 0,
        "critic_iteration": 0,
        "gaps": [],
        "sources": [],
        "claims": [],
        "events": [],
    }
    return app.invoke(initial_state, config={"recursion_limit": 60})


def stream_research(query: str, session_id: str | None = None):
    """Yield incremental state updates as the graph executes (for SSE progress)."""
    app = build_graph()
    initial_state: ResearchState = {
        "session_id": session_id or str(uuid.uuid4()),
        "query": query,
        "started_at": time.monotonic(),
        "iteration": 0,
        "critic_iteration": 0,
        "gaps": [],
        "sources": [],
        "claims": [],
        "events": [],
    }
    yield from app.stream(initial_state, config={"recursion_limit": 60})
