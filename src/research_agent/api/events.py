"""In-memory research-run registry and background execution.

LangGraph's ``.stream()`` is a blocking generator, and several tools in the
graph (reader) call ``asyncio.run`` internally, so a run cannot execute on
FastAPI's event loop. Each run instead executes on its own background
thread; progress events are pushed onto a thread-safe queue that the SSE
endpoint drains asynchronously via ``asyncio.to_thread``.

This is an in-memory registry (single-process). Fine for a demo/portfolio
deployment; a production version would back this with Redis/Postgres so runs
survive a restart and can be observed from multiple API replicas.
"""

from __future__ import annotations

import queue
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

from research_agent.agents.graph import stream_research
from research_agent.report.models import Report

_DONE_SENTINEL = object()


@dataclass
class ResearchRun:
    run_id: str
    query: str
    _queue: queue.Queue = field(default_factory=queue.Queue)
    report: Report | None = None
    error: str | None = None
    finished: bool = False

    def push(self, event: dict[str, Any]) -> None:
        self._queue.put(event)

    def get_next(self, timeout: float | None = None):
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None


_RUNS: dict[str, ResearchRun] = {}
_LOCK = threading.Lock()


def _execute(run: ResearchRun) -> None:
    try:
        for step in stream_research(run.query, session_id=run.run_id):
            for node_name, node_output in step.items():
                events = (node_output or {}).get("events") or []
                for e in events:
                    run.push({"type": "progress", "node": node_name, "message": e})
                if "report" in (node_output or {}) and node_output["report"] is not None:
                    run.report = node_output["report"]
    except Exception as exc:  # noqa: BLE001
        run.error = str(exc)
        run.push({"type": "error", "message": str(exc)})
    finally:
        run.finished = True
        run.push({"type": "done"})


def start_run(query: str) -> ResearchRun:
    run_id = str(uuid.uuid4())
    run = ResearchRun(run_id=run_id, query=query)
    with _LOCK:
        _RUNS[run_id] = run
    thread = threading.Thread(target=_execute, args=(run,), daemon=True)
    thread.start()
    return run


def get_run(run_id: str) -> ResearchRun | None:
    with _LOCK:
        return _RUNS.get(run_id)
