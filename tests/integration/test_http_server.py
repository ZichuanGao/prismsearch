"""Integration tests for FastAPI lifespan, bounds, tracing headers, /metrics, and client parity."""

from __future__ import annotations

from fastapi.testclient import TestClient

from prismsearch.env.client import HttpClient, InProcessClient
from prismsearch.env.server import create_app


def test_http_server_and_client_parity(mini_env_client: InProcessClient) -> None:
    app = create_app(preloaded_client=mini_env_client)
    with TestClient(app) as tc, HttpClient(base_url="http://testserver", http_client=tc) as http_client:
        health_rsp = tc.get("/health", headers={"X-Request-ID": "req-check-01"})
        assert health_rsp.json() == {"status": "ok", "docs": 4}
        assert health_rsp.headers["X-Request-ID"] == "req-check-01"
        assert float(health_rsp.headers["X-Process-Time-Ms"]) >= 0.0
        assert tc.get("/stats").json()["doc_count"] == 4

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

        for ids, answer, cause in [
            (["absent"], "actress", "NOT_IN_CORPUS"),
            (["D002"], "no", "INSUFFICIENT_EVIDENCE"),
            ([], "actress", "INSUFFICIENT_EVIDENCE"),
        ]:
            steps = [
                {
                    "action": "search",
                    "query": "Temple",
                    "returned_doc_ids": ["D002"],
                    "returned_snippets": ["American actress"],
                }
            ]
            diagnostic = http_client.explain_trajectory(steps, ids, answer)
            assert diagnostic == mini_env_client.explain_trajectory(steps, ids, answer)
            assert diagnostic.root_cause == cause
            assert not diagnostic.diagnostic_hint

        # Request validation bounds
        assert tc.post("/batch_search", json={"queries": []}).status_code == 422
        assert tc.post("/search", json={"query": ""}).status_code == 422

        metrics = tc.get("/metrics").json()
        assert metrics["request_counts"]["search"] >= 3
        assert metrics["engine"]["doc_count"] == 4
        assert metrics["search_latency_ms"]["p50"] >= 0.0

        prom_rsp = tc.get("/metrics/prometheus")
        assert prom_rsp.status_code == 200
        assert "prismsearch_doc_count 4" in prom_rsp.text
        assert "prismsearch_requests_total" in prom_rsp.text
        assert "prismsearch_route_hits_total" in prom_rsp.text
