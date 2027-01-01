"""Unit tests for Sim-to-Real LiveWebSearchClient (`serper://` & `tavily://`) with C++ ReadDoc."""

from __future__ import annotations

from typing import Any

import httpx

from prismsearch.config import EngineConfig
from prismsearch.env.client import build_env_client
from prismsearch.env.web_client import LiveWebSearchClient


def test_serper_live_web_search_and_cpp_focused_read_doc(monkeypatch: Any) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "google.serper.dev":
            return httpx.Response(
                200,
                json={
                    "organic": [
                        {
                            "title": "PrismSearch Deep Research Overview",
                            "link": "https://example.org/prism",
                            "snippet": "Lead overview of multi-hop search agents and retrieval sandboxes.",
                        }
                    ]
                },
            )
        if request.url.host == "example.org":
            html = (
                "<html><head><script>var secret = 1;</script></head><body>"
                "<p>General introduction sentence about information retrieval systems.</p>"
                "<p>The project codename Zephyr99 achieved 98.4% grounded accuracy in production.</p>"
                "</body></html>"
            )
            return httpx.Response(200, text=html)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=transport)
    with LiveWebSearchClient("serper://google", api_key="mock_key", http_client=http_client) as client:
        sr = client.search("PrismSearch overview", filter_expr="year>=2025", top_k=3)
        assert sr.route_used == "live_web:serper"
        assert len(sr.hits) == 1 and sr.hits[0].doc_id == "WEB0001"

        rr = client.read_doc("WEB0001", focus_query="Zephyr99 accuracy", max_words=24)
        assert rr.found and "Zephyr99" in rr.content and "var secret" not in rr.content
        assert client.stats()["cached_web_docs"] == 1
    http_client.close()


def test_build_env_client_routes_live_web_schemes(monkeypatch: Any) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "dummy_tavily_key")
    cfg = EngineConfig(server_url="tavily://search")
    with build_env_client(cfg) as client:
        assert isinstance(client, LiveWebSearchClient)
        assert client.provider == "tavily"
