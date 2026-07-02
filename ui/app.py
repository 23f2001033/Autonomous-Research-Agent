"""Streamlit UI: query box, live agent-activity timeline, rendered report.

Talks to the FastAPI backend over HTTP/SSE so the UI stays a thin client —
the actual agent logic lives entirely in ``research_agent`` and is reusable
from the CLI too.

Run with: streamlit run ui/app.py
"""

from __future__ import annotations

import json
import os

import httpx
import streamlit as st

API_BASE = os.environ.get("RESEARCH_AGENT_API_BASE", "http://localhost:8000")

st.set_page_config(page_title="Autonomous Research Agent", page_icon="🔎", layout="wide")
st.title("🔎 Autonomous Research Agent")
st.caption("Ask a question. The agent plans, searches, reads, cross-verifies, and writes a cited report.")

query = st.text_input("Research question", placeholder="What are the health effects of intermittent fasting?")
start = st.button("Research", type="primary", disabled=not query.strip())

timeline_box = st.empty()
report_box = st.empty()


def _stream_run(query_text: str) -> None:
    resp = httpx.post(f"{API_BASE}/research", json={"query": query_text}, timeout=15.0)
    resp.raise_for_status()
    run_id = resp.json()["run_id"]

    events: list[str] = []
    with httpx.stream("GET", f"{API_BASE}/research/{run_id}/events", timeout=None) as stream:
        for line in stream.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            raw = line[len("data:"):].strip()
            if not raw:
                continue
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                continue

            if payload.get("type") == "progress":
                events.append(f"**{payload['node']}** — {payload['message']}")
                timeline_box.markdown("\n\n".join(f"- {e}" for e in events))
            elif payload.get("type") == "error":
                st.error(payload["message"])
                return
            elif payload.get("report_ready"):
                break
            elif "report_ready" in payload:
                st.error(payload.get("error") or "Run finished without a report.")
                return

    report_resp = httpx.get(f"{API_BASE}/research/{run_id}/report", params={"format": "markdown"}, timeout=15.0)
    report_resp.raise_for_status()
    report_box.markdown(report_resp.json()["markdown"])


if start and query.strip():
    with st.spinner("Researching..."):
        try:
            _stream_run(query.strip())
        except httpx.HTTPError as exc:
            st.error(f"Could not reach the research API at {API_BASE}: {exc}")
