"""Planner agent: decomposes the user query into sub-questions + search queries.

On subsequent iterations (when the router sends state back for a "reflect"
pass), the planner is given the current gaps/contradictions and asked to
produce *new* search queries that target them specifically, rather than
repeating the same searches.
"""

from __future__ import annotations

from research_agent.agents.state import ResearchPlan, ResearchState
from research_agent.llm.client import ModelTier
from research_agent.llm.structured import generate_structured

SYSTEM_PROMPT = (
    "You are a meticulous research planner. Given a user's research question, break it "
    "down into 3-6 focused sub-questions that together fully answer it. For each "
    "sub-question, propose 2-3 concrete web search queries likely to surface authoritative "
    "sources (prefer specific, factual phrasing over vague terms)."
)

REFLECT_SYSTEM_PROMPT = (
    "You are a meticulous research planner doing a follow-up pass. The original research "
    "question was partially answered, but some gaps or contradictions remain. Given the "
    "list of gaps, propose 1-4 new sub-questions with targeted search queries that would "
    "resolve them. Do not repeat sub-questions already covered."
)


def plan(state: ResearchState) -> dict:
    query = state["query"]
    gaps = state.get("gaps") or []
    iteration = state.get("iteration", 0)

    if iteration == 0 or not gaps:
        prompt = f"Research question: {query}"
        system = SYSTEM_PROMPT
    else:
        gaps_text = "\n".join(f"- {g}" for g in gaps)
        prompt = f"Original research question: {query}\n\nRemaining gaps to resolve:\n{gaps_text}"
        system = REFLECT_SYSTEM_PROMPT

    new_plan = generate_structured(prompt, ResearchPlan, system=system, tier=ModelTier.LARGE)

    if iteration == 0:
        merged = new_plan
    else:
        existing = state.get("plan")
        merged_qs = (existing.sub_questions if existing else []) + new_plan.sub_questions
        merged = ResearchPlan(sub_questions=merged_qs)

    event = f"Planned {len(new_plan.sub_questions)} sub-question(s) (iteration {iteration + 1})"
    return {
        "plan": merged,
        "pending_sub_questions": new_plan.sub_questions,
        "iteration": iteration + 1,
        "events": [event],
    }
