"""FastAPI rollout server with lifespan index loading and /metrics telemetry."""

from __future__ import annotations

import os
import threading
import time
from collections import Counter, deque
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from prismsearch.config import EngineConfig
from prismsearch.env.client import InProcessClient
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


class SearchRequest(BaseModel):
    query: str
    mode: str = Field(default="bm25", description="bm25 or hybrid")
    filter: str = Field(default="", description="Filter expression, e.g. year>=2024;type=event")
    top_k: int = Field(default=5, ge=1, le=500)
    summary_sents: int = Field(default=2, ge=1, le=10)
    summary_words: int = Field(default=45, ge=8, le=300)
    enable_summary: bool = True
    query_vec: list[float] = Field(default_factory=list)


class BatchSearchRequest(BaseModel):
    queries: list[str]
    modes: list[str] = Field(default_factory=list)
    filters: list[str] = Field(default_factory=list)
    top_k: int = Field(default=5, ge=1, le=500)
    summary_sents: int = Field(default=2, ge=1, le=10)
    summary_words: int = Field(default=45, ge=8, le=300)
    enable_summary: bool = True
    num_threads: int = Field(default=0, ge=0)
    query_vecs: list[list[float]] = Field(default_factory=list)


class ReadRequest(BaseModel):
    doc_id: str
    focus_query: str = ""
    max_words: int = Field(default=120, ge=16, le=1000)


class StepItem(BaseModel):
    action: str
    query: str = ""
    mode: str = "bm25"
    filter: str = ""
    doc_id: str = ""
    returned_doc_ids: list[str] = Field(default_factory=list)
    returned_snippets: list[str] = Field(default_factory=list)
    query_vec: list[float] = Field(default_factory=list)


class ExplainRequest(BaseModel):
    steps: list[StepItem]
    gold_doc_ids: list[str]
    gold_answer: str
    top_k: int = Field(default=5, ge=1, le=500)


def _ser_search(dto: Any) -> dict[str, Any]:
    return {
        "route_used": dto.route_used,
        "latency_us": round(dto.latency_us, 2),
        "candidates_scored": dto.candidates_scored,
        "hits": [
            {
                "doc_id": h.doc_id,
                "title": h.title,
                "snippet": h.snippet,
                "score": round(h.score, 4),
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
    async def lifespan(application: FastAPI):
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

    def _get_client() -> InProcessClient:
        client = getattr(app.state, "client", None)
        if client is None:
            raise HTTPException(status_code=503, detail="Search engine not initialized")
        return client

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(_request: Any, exc: Exception) -> JSONResponse:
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
        return _ser_search(rsp)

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
            "results": [_ser_search(r) for r in rsps],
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
