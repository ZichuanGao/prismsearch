"""FastAPI rollout server with lifespan loading, request tracing, bounds, and Prometheus metrics."""

from __future__ import annotations

import os
import threading
import time
import uuid
from collections import Counter, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from prismsearch.config import EngineConfig
from prismsearch.env.client import InProcessClient, SearchResponseDTO
from prismsearch.utils.logging import get_logger

logger = get_logger(__name__)


class _ServerMetrics:
    def __init__(self, window: int = 2048) -> None:
        self._lock = threading.Lock()
        self.started_at = time.monotonic()
        self.requests: Counter[str] = Counter()
        self.routes: Counter[str] = Counter()
        self.search_lat_ms: deque[float] = deque(maxlen=window)

    def record_search(self, route: str, latency_ms: float) -> None:
        with self._lock:
            self.requests["search"] += 1
            self.routes[route] += 1
            self.search_lat_ms.append(latency_ms)

    def record_endpoint(self, name: str) -> None:
        with self._lock:
            self.requests[name] += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            lats = list(self.search_lat_ms)
            p50 = float(np.percentile(lats, 50)) if lats else 0.0
            p99 = float(np.percentile(lats, 99)) if lats else 0.0
            return {
                "uptime_sec": round(time.monotonic() - self.started_at, 2),
                "request_counts": dict(self.requests),
                "route_counts": dict(self.routes),
                "search_latency_ms": {"p50": round(p50, 3), "p99": round(p99, 3), "samples": len(lats)},
            }

    def render_prometheus(self, engine_stats: dict[str, Any]) -> str:
        snap = self.snapshot()
        lines = [
            "# HELP prismsearch_uptime_seconds Server uptime in seconds.",
            "# TYPE prismsearch_uptime_seconds gauge",
            f"prismsearch_uptime_seconds {snap['uptime_sec']}",
            "# HELP prismsearch_doc_count Indexed document count.",
            "# TYPE prismsearch_doc_count gauge",
            f"prismsearch_doc_count {engine_stats.get('doc_count', 0)}",
            "# HELP prismsearch_posting_compression_ratio Raw to compressed posting byte ratio.",
            "# TYPE prismsearch_posting_compression_ratio gauge",
            f"prismsearch_posting_compression_ratio {engine_stats.get('compression_ratio', 0.0)}",
            "# HELP prismsearch_search_latency_ms Rolling search latency quantiles in milliseconds.",
            "# TYPE prismsearch_search_latency_ms gauge",
            f'prismsearch_search_latency_ms{{quantile="0.50"}} {snap["search_latency_ms"]["p50"]}',
            f'prismsearch_search_latency_ms{{quantile="0.99"}} {snap["search_latency_ms"]["p99"]}',
            "# HELP prismsearch_requests_total Endpoint request counter.",
            "# TYPE prismsearch_requests_total counter",
        ]
        for ep, cnt in sorted(snap["request_counts"].items()):
            lines.append(f'prismsearch_requests_total{{endpoint="{ep}"}} {cnt}')
        lines.append("# HELP prismsearch_route_hits_total Search execution route counter.")
        lines.append("# TYPE prismsearch_route_hits_total counter")
        for rt, cnt in sorted(snap["route_counts"].items()):
            lines.append(f'prismsearch_route_hits_total{{route="{rt}"}} {cnt}')
        return "\n".join(lines) + "\n"


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2048)
    mode: str = Field(default="bm25", description="bm25 or hybrid")
    filter: str = Field(default="", max_length=256, description="e.g. year>=2024;type=event")
    top_k: int = Field(default=5, ge=1, le=500)
    summary_sents: int = Field(default=2, ge=1, le=10)
    summary_words: int = Field(default=45, ge=8, le=300)
    enable_summary: bool = True
    include_rank_features: bool = False
    query_vec: list[float] = Field(default_factory=list, max_length=4096)


class BatchSearchRequest(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=1024)
    modes: list[str] = Field(default_factory=list, max_length=1024)
    filters: list[str] = Field(default_factory=list, max_length=1024)
    top_k: int = Field(default=5, ge=1, le=500)
    summary_sents: int = Field(default=2, ge=1, le=10)
    summary_words: int = Field(default=45, ge=8, le=300)
    enable_summary: bool = True
    include_rank_features: bool = False
    num_threads: int = Field(default=0, ge=0, le=128)
    query_vecs: list[list[float]] = Field(default_factory=list, max_length=1024)


class ReadRequest(BaseModel):
    doc_id: str = Field(min_length=1, max_length=128)
    focus_query: str = Field(default="", max_length=1024)
    max_words: int = Field(default=120, ge=16, le=1000)


class StepItem(BaseModel):
    action: str = Field(max_length=32)
    query: str = Field(default="", max_length=2048)
    mode: str = Field(default="bm25", max_length=32)
    filter: str = Field(default="", max_length=256)
    doc_id: str = Field(default="", max_length=128)
    returned_doc_ids: list[str] = Field(default_factory=list, max_length=500)
    returned_snippets: list[str] = Field(default_factory=list, max_length=500)
    query_vec: list[float] = Field(default_factory=list, max_length=4096)


class ExplainRequest(BaseModel):
    steps: list[StepItem] = Field(max_length=64)
    gold_doc_ids: list[str] = Field(max_length=64)
    gold_answer: str = Field(max_length=1024)
    top_k: int = Field(default=5, ge=1, le=500)


def _ser_search(dto: SearchResponseDTO, include_rank_features: bool = False) -> dict[str, Any]:
    return {
        "route_used": dto.route_used,
        "latency_us": round(dto.latency_us, 2),
        "candidates_scored": dto.candidates_scored,
        **({"query_features": dto.query_features} if include_rank_features else {}),
        "hits": [
            {
                "doc_id": h.doc_id,
                "title": h.title,
                "snippet": h.snippet,
                "score": h.score if include_rank_features else round(h.score, 4),
                **({"rank_features": h.rank_features} if include_rank_features else {}),
                "year": h.year,
                "category": h.category,
                "raw_chars": h.raw_chars,
                "snippet_chars": h.snippet_chars,
            }
            for h in dto.hits
        ],
    }


def create_app(
    engine_cfg: EngineConfig | None = None,
    preloaded_client: InProcessClient | None = None,
) -> FastAPI:
    """Build a FastAPI application backed by PrismSearch."""
    metrics = _ServerMetrics()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if preloaded_client is not None:
            application.state.client = preloaded_client
        else:
            cfg = engine_cfg or EngineConfig(
                corpus_path=os.environ.get("PRISM_CORPUS", "data/processed/corpus.jsonl"),
                snapshot_path=os.environ.get("PRISM_SNAPSHOT", "data/processed/corpus.psidx"),
                embeddings_npy=os.environ.get("PRISM_EMBEDDINGS_NPY", ""),
            )
            application.state.client = InProcessClient.from_config(cfg)
        logger.info("PrismSearch HTTP server ready")
        yield
        logger.info("PrismSearch HTTP server stopped")

    app = FastAPI(title="PrismSearch Rollout Server", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def _trace_headers_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.3f}"
        return response

    def _get_client() -> InProcessClient:
        client: InProcessClient | None = getattr(app.state, "client", None)
        if client is None:
            raise HTTPException(status_code=503, detail="Search engine not initialized")
        return client

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error: %s", exc)
        return JSONResponse(status_code=500, content={"error": str(exc)})

    @app.get("/health")
    def health() -> dict[str, Any]:
        metrics.record_endpoint("health")
        st = _get_client().stats()
        return {"status": "ok", "docs": st["doc_count"]}

    @app.get("/stats")
    def stats() -> dict[str, Any]:
        metrics.record_endpoint("stats")
        return _get_client().stats()

    @app.get("/metrics")
    def get_metrics() -> dict[str, Any]:
        data = metrics.snapshot()
        data["engine"] = _get_client().stats()
        return data

    @app.get("/metrics/prometheus", response_class=PlainTextResponse)
    def get_prometheus_metrics() -> PlainTextResponse:
        body = metrics.render_prometheus(_get_client().stats())
        return PlainTextResponse(content=body, media_type="text/plain; version=0.0.4")

    @app.post("/search")
    def search(req: SearchRequest) -> dict[str, Any]:
        rsp = _get_client().search(
            req.query,
            req.mode,
            req.filter,
            req.top_k,
            req.summary_sents,
            req.summary_words,
            req.enable_summary,
            req.query_vec,
        )
        metrics.record_search(rsp.route_used, rsp.latency_us / 1000.0)
        return _ser_search(rsp, req.include_rank_features)

    @app.post("/batch_search")
    def batch_search(req: BatchSearchRequest) -> dict[str, Any]:
        metrics.record_endpoint("batch_search")
        t0 = time.perf_counter()
        rsps = _get_client().batch_search(
            req.queries,
            req.modes,
            req.filters,
            req.top_k,
            req.summary_sents,
            req.summary_words,
            req.enable_summary,
            req.num_threads,
            req.query_vecs,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        for r in rsps:
            metrics.record_search(r.route_used, r.latency_us / 1000.0)
        return {
            "batch_size": len(rsps),
            "wall_ms": round(wall_ms, 2),
            "results": [_ser_search(r, req.include_rank_features) for r in rsps],
        }

    @app.post("/read")
    def read_doc(req: ReadRequest) -> dict[str, Any]:
        metrics.record_endpoint("read")
        r = _get_client().read_doc(req.doc_id, req.focus_query, req.max_words)
        return {
            "found": r.found,
            "doc_id": r.doc_id,
            "title": r.title,
            "content": r.content,
            "year": r.year,
            "category": r.category,
            "latency_us": round(r.latency_us, 2),
        }

    @app.post("/explain")
    def explain(req: ExplainRequest) -> dict[str, Any]:
        metrics.record_endpoint("explain")
        er = _get_client().explain_trajectory(
            [s.model_dump() for s in req.steps],
            req.gold_doc_ids,
            req.gold_answer,
            req.top_k,
        )
        return {
            "root_cause": er.root_cause,
            "diagnostic_hint": er.diagnostic_hint,
            "doc_traces": er.doc_traces,
        }

    return app


app = create_app()
