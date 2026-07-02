"""HTTP routes: kick off a research run, stream its progress, fetch the report."""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from research_agent.api.events import get_run, start_run
from research_agent.report.renderer import to_markdown

router = APIRouter()


class ResearchRequest(BaseModel):
    query: str


class ResearchAck(BaseModel):
    run_id: str


@router.post("/research", response_model=ResearchAck)
def create_research(req: ResearchRequest) -> ResearchAck:
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query must not be empty")
    run = start_run(req.query.strip())
    return ResearchAck(run_id=run.run_id)


@router.get("/research/{run_id}/events")
async def research_events(run_id: str):
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="unknown run_id")

    async def event_generator():
        while True:
            item = await asyncio.to_thread(run.get_next, 30.0)
            if item is None:
                yield {"event": "ping", "data": ""}
                continue
            if item["type"] == "done":
                payload = {
                    "report_ready": run.report is not None,
                    "error": run.error,
                }
                yield {"event": "done", "data": json.dumps(payload)}
                break
            yield {"event": item["type"], "data": json.dumps(item)}

    return EventSourceResponse(event_generator())


@router.get("/research/{run_id}/report")
def research_report(run_id: str, format: str = "json"):
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="unknown run_id")
    if run.report is None:
        raise HTTPException(
            status_code=409, detail="report not ready" if not run.finished else "run failed"
        )
    if format == "markdown":
        return {"markdown": to_markdown(run.report)}
    return run.report
