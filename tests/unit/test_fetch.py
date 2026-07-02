import httpx
import respx

from research_agent.config import settings
from research_agent.tools import fetch as fetch_mod


def test_fetch_page_success(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    fetch_mod._ROBOTS_CACHE.clear()

    with respx.mock(assert_all_called=False) as router:
        router.get("https://example.com/robots.txt").mock(return_value=httpx.Response(404))
        router.get("https://example.com/page").mock(
            return_value=httpx.Response(
                200, text="<html>hi</html>", headers={"content-type": "text/html"}
            )
        )

        import asyncio

        async def run():
            async with httpx.AsyncClient() as client:
                return await fetch_mod.fetch_page(client, "https://example.com/page")

        page = asyncio.run(run())

    assert page.ok
    assert page.status_code == 200
    assert "hi" in page.html
    assert page.from_cache is False


def test_fetch_page_uses_cache_on_second_call(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    fetch_mod._ROBOTS_CACHE.clear()

    with respx.mock(assert_all_called=False) as router:
        router.get("https://example.com/robots.txt").mock(return_value=httpx.Response(404))
        route = router.get("https://example.com/cached").mock(
            return_value=httpx.Response(
                200, text="<html>cached</html>", headers={"content-type": "text/html"}
            )
        )

        import asyncio

        async def run():
            async with httpx.AsyncClient() as client:
                first = await fetch_mod.fetch_page(client, "https://example.com/cached")
                second = await fetch_mod.fetch_page(client, "https://example.com/cached")
                return first, second

        first, second = asyncio.run(run())

    assert first.from_cache is False
    assert second.from_cache is True
    assert route.call_count == 1


def test_fetch_page_respects_robots_disallow(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    fetch_mod._ROBOTS_CACHE.clear()

    robots_txt = "User-agent: *\nDisallow: /private\n"
    with respx.mock(assert_all_called=False) as router:
        router.get("https://example.com/robots.txt").mock(
            return_value=httpx.Response(200, text=robots_txt)
        )

        import asyncio

        async def run():
            async with httpx.AsyncClient() as client:
                return await fetch_mod.fetch_page(client, "https://example.com/private/page")

        page = asyncio.run(run())

    assert not page.ok
    assert page.status_code == 999
