"""Integration tests for FastAPI lifespan, /metrics, and InProcess vs HttpClient parity."""

from __future__ import annotations

from fastapi.testclient import TestClient

from prismsearch.env.client import HttpClient, InProcessClient
from prismsearch.env.server import create_app


def test_http_server_and_client_parity(mini_env_client: InProcessClient) -> None:
    app = create_app(preloaded_client=mini_env_client)
    with TestClient(app) as tc:
        assert tc.get("/health").json() == {"status": "ok", "docs": 4}
        assert tc.get("/stats").json()["doc_count"] == 4

        http_client = HttpClient(base_url="http://testserver", http_client=tc)

        s_local = mini_env_client.search(
            "人工智能全球治理上海宣言", mode="hybrid", filter_expr="year>=2024", top_k=3
        )
        s_http = http_client.search(
            "人工智能全球治理上海宣言", mode="hybrid", filter_expr="year>=2024", top_k=3
        )
        assert [h.doc_id for h in s_http.hits] == [h.doc_id for h in s_local.hits] == ["ZH0001"]
        assert s_http.route_used == s_local.route_used

        b_http = http_client.batch_search(["Shirley Temple", "上海世博中心"], modes=["bm25", "bm25"], top_k=2)
        assert len(b_http) == 2 and b_http[0].hits[0].doc_id == "D002"

        r_http = http_client.read_doc("ZH0003", focus_query="行政区")
        assert r_http.found and "浦东新区" in r_http.content

        exp = http_client.explain_trajectory(
            steps=[
                {
                    "action": "search",
                    "query": "世界人工智能大会",
                    "mode": "bm25",
                    "filter": "year>=2025",
                    "returned_doc_ids": [],
                    "returned_snippets": [],
                }
            ],
            gold_doc_ids=["ZH0001"],
            gold_answer="上海",
            top_k=5,
        )
        assert exp.root_cause == "E2_FILTER_CUT"

        metrics = tc.get("/metrics").json()
        assert metrics["request_counts"]["search"] >= 3
        assert metrics["engine"]["doc_count"] == 4
        assert metrics["search_latency_ms"]["p50"] >= 0.0
