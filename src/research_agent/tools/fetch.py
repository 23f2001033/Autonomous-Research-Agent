"""Async page fetching with a SQLite cache and robots.txt compliance.

Caching avoids re-fetching the same URL across a run (or across runs), which
matters both for politeness to source sites and for keeping local demos fast.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from contextlib import closing
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

from research_agent.config import settings

logger = logging.getLogger(__name__)

USER_AGENT = "ResearchAgentBot/0.1 (+https://github.com/; research purposes)"
_ROBOTS_CACHE: dict[str, RobotFileParser] = {}


def _init_cache_db(path) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS page_cache (
                url TEXT PRIMARY KEY,
                status_code INTEGER,
                content_type TEXT,
                html TEXT,
                fetched_at REAL
            )
            """
        )
        conn.commit()


def _cache_get(url: str) -> dict | None:
    path = settings.cache_db_path
    _init_cache_db(path)
    with closing(sqlite3.connect(path)) as conn:
        row = conn.execute(
            "SELECT status_code, content_type, html, fetched_at FROM page_cache WHERE url = ?",
            (url,),
        ).fetchone()
    if row is None:
        return None
    return {"status_code": row[0], "content_type": row[1], "html": row[2], "fetched_at": row[3]}


def _cache_put(url: str, status_code: int, content_type: str, html: str) -> None:
    path = settings.cache_db_path
    _init_cache_db(path)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO page_cache (url, status_code, content_type, html, fetched_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (url, status_code, content_type, html, time.time()),
        )
        conn.commit()


def _robots_allows(url: str, timeout: float = 5.0) -> bool:
    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    parser = _ROBOTS_CACHE.get(origin)
    if parser is None:
        parser = RobotFileParser()
        parser.set_url(f"{origin}/robots.txt")
        try:
            resp = httpx.get(
                f"{origin}/robots.txt", timeout=timeout, headers={"User-Agent": USER_AGENT}
            )
            if resp.status_code < 400:
                parser.parse(resp.text.splitlines())
            else:
                parser.parse([])  # no robots.txt -> allow all
        except Exception:  # noqa: BLE001
            parser.parse([])  # network error -> fail open, be permissive
        _ROBOTS_CACHE[origin] = parser
    return parser.can_fetch(USER_AGENT, url)


class FetchedPage:
    def __init__(self, url: str, status_code: int, content_type: str, html: str, from_cache: bool):
        self.url = url
        self.status_code = status_code
        self.content_type = content_type
        self.html = html
        self.from_cache = from_cache

    @property
    def ok(self) -> bool:
        return 200 <= self.status_code < 300 and bool(self.html)


async def fetch_page(client: httpx.AsyncClient, url: str, timeout: float = 10.0) -> FetchedPage:
    cached = _cache_get(url)
    if cached is not None:
        return FetchedPage(
            url, cached["status_code"], cached["content_type"] or "", cached["html"] or "", True
        )

    if not _robots_allows(url):
        logger.info("robots.txt disallows fetching %s", url)
        _cache_put(url, 999, "", "")
        return FetchedPage(url, 999, "", "", False)

    try:
        resp = await client.get(
            url, timeout=timeout, headers={"User-Agent": USER_AGENT}, follow_redirects=True
        )
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        logger.warning("Fetch failed for %s: %s", url, exc)
        return FetchedPage(url, 0, "", "", False)

    content_type = resp.headers.get("content-type", "")
    html = resp.text if "text/html" in content_type or "text/plain" in content_type else ""
    _cache_put(url, resp.status_code, content_type, html)
    return FetchedPage(url, resp.status_code, content_type, html, False)


async def fetch_many(
    urls: list[str], concurrency: int = 5, timeout: float = 10.0
) -> list[FetchedPage]:
    import asyncio

    semaphore = asyncio.Semaphore(concurrency)

    async def _bounded(client: httpx.AsyncClient, url: str) -> FetchedPage:
        async with semaphore:
            return await fetch_page(client, url, timeout=timeout)

    async with httpx.AsyncClient(http2=False) as client:
        return await asyncio.gather(*(_bounded(client, u) for u in urls))
