"""Transport-agnostic SearchEnvClient abstraction (in-process C++ and remote HTTP)."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any

import httpx
import numpy as np

from prismsearch.config import EngineConfig, resolve_path
from prismsearch.engine import _core
from prismsearch.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class SearchHitDTO:
    doc_id: str
    title: str
    snippet: str
    score: float
    year: int = 0
    category: str = ""
    raw_chars: int = 0
    snippet_chars: int = 0
    rank_features: dict[str, float] = field(default_factory=dict)


@dataclass
class SearchResponseDTO:
    hits: list[SearchHitDTO] = field(default_factory=list)
    latency_us: float = 0.0
    route_used: str = ""
    candidates_scored: int = 0
    query_features: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReadResponseDTO:
    found: bool
    doc_id: str
    title: str = ""
    content: str = ""
    year: int = 0
    category: str = ""
    latency_us: float = 0.0


@dataclass
class ExplainResultDTO:
    root_cause: str
    diagnostic_hint: str
    doc_traces: list[dict[str, Any]] = field(default_factory=list)


class SearchEnvClient(ABC):
    """Unified search environment interface supporting `with` context management."""

    def close(self) -> None:  # noqa: B027
        """Release underlying network resources if any."""

    def __enter__(self) -> SearchEnvClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @abstractmethod
    def search(
        self,
        query: str,
        mode: str = "bm25",
        filter_expr: str = "",
        top_k: int = 5,
        summary_sents: int = 2,
        summary_words: int = 45,
        enable_summary: bool = True,
        query_vec: list[float] | None = None,
    ) -> SearchResponseDTO: ...

    @abstractmethod
    def batch_search(
        self,
        queries: list[str],
        modes: list[str] | None = None,
        filters: list[str] | None = None,
        top_k: int = 5,
        summary_sents: int = 2,
        summary_words: int = 45,
        enable_summary: bool = True,
        num_threads: int = 0,
        query_vecs: list[list[float]] | None = None,
    ) -> list[SearchResponseDTO]: ...

    @abstractmethod
    def read_doc(self, doc_id: str, focus_query: str = "", max_words: int = 120) -> ReadResponseDTO: ...

    @abstractmethod
    def explain_trajectory(
        self,
        steps: list[dict[str, Any]],
        gold_doc_ids: list[str],
        gold_answer: str,
        top_k: int = 5,
    ) -> ExplainResultDTO: ...

    @abstractmethod
    def stats(self) -> dict[str, Any]: ...


def _from_cpp_search(rsp: _core.SearchResponse) -> SearchResponseDTO:
    qf = rsp.query_features
    return SearchResponseDTO(
        hits=[
            SearchHitDTO(
                doc_id=h.doc_id,
                title=h.title,
                snippet=h.snippet,
                score=float(h.score),
                year=int(h.year),
                category=h.category,
                raw_chars=int(h.raw_chars),
                snippet_chars=int(h.snippet_chars),
                rank_features=h.rank_features,
            )
            for h in rsp.hits
        ],
        latency_us=float(rsp.latency_us),
        route_used=rsp.route_used,
        candidates_scored=int(rsp.candidates_scored),
        query_features={
            "terms": list(qf.terms),
            "term_weights": [float(w) for w in qf.term_weights],
            "phrase": qf.phrase,
            "phrase_quoted": bool(qf.phrase_quoted),
            "filter_active": bool(qf.filter_active),
            "filter_min_year": int(qf.filter_min_year) if qf.filter_min_year >= 0 else None,
            "filter_max_year": int(qf.filter_max_year) if qf.filter_max_year < 999999 else None,
            "filter_category": qf.filter_category,
            "candidate_window": int(qf.candidate_window),
            "lexical_candidates": int(qf.lexical_candidates),
            "vector_candidates": int(qf.vector_candidates),
            "fused_candidates": int(qf.fused_candidates),
        },
    )


class InProcessClient(SearchEnvClient):
    """In-process wrapper around the native C++17 SearchEngine."""

    def __init__(self, engine: _core.SearchEngine) -> None:
        self.engine = engine

    @classmethod
    def from_config(cls, cfg: EngineConfig, auto_save_snapshot: bool = False) -> InProcessClient:
        def new_engine() -> _core.SearchEngine:
            return _core.SearchEngine(
                vec_dim=cfg.vec_dim,
                ivf_nlist=cfg.ivf_nlist,
                title_weight=cfg.title_weight,
                phrase_boost=cfg.phrase_boost,
                hash_rrf_weight=cfg.hash_rrf_weight,
                dense_rrf_weight=cfg.dense_rrf_weight,
            )

        t0 = time.perf_counter()
        engine = new_engine()
        snap_path = resolve_path(cfg.snapshot_path) if cfg.snapshot_path else None
        emb_path = resolve_path(cfg.embeddings_npy) if cfg.embeddings_npy else None
        has_ext_emb = bool(emb_path and emb_path.exists())

        if snap_path and snap_path.exists() and not has_ext_emb:
            try:
                engine.load_index(str(snap_path))
                logger.info(
                    "Loaded snapshot %s (%d docs) in %.3fs",
                    snap_path.name,
                    engine.num_docs(),
                    time.perf_counter() - t0,
                )
                return cls(engine)
            except RuntimeError as exc:
                logger.warning("Rebuilding index after snapshot load mismatch (%s)", exc)
                engine = new_engine()

        corpus_path = resolve_path(cfg.corpus_path)
        with corpus_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                engine.add_document(
                    d["doc_id"], d["title"], d["text"], d.get("year", 0), d.get("category", "")
                )
        engine.build_index(cfg.build_vectors and not has_ext_emb)
        if has_ext_emb and emb_path is not None:
            mat = np.load(str(emb_path)).astype(np.float32)
            engine.set_external_embeddings(mat)
        if auto_save_snapshot and snap_path is not None:
            snap_path.parent.mkdir(parents=True, exist_ok=True)
            engine.save_index(str(snap_path))
            logger.info("Saved snapshot to %s", snap_path)

        st = engine.stats()
        logger.info(
            "Built index (%d docs, vocab=%d, postings=%.2fMB, u8_vec=%.2fMB) in %.2fs",
            st.doc_count,
            st.vocab_size,
            st.compressed_posting_bytes / 1048576.0,
            st.vector_uint8_bytes / 1048576.0,
            time.perf_counter() - t0,
        )
        return cls(engine)

    def search(
        self,
        query: str,
        mode: str = "bm25",
        filter_expr: str = "",
        top_k: int = 5,
        summary_sents: int = 2,
        summary_words: int = 45,
        enable_summary: bool = True,
        query_vec: list[float] | None = None,
    ) -> SearchResponseDTO:
        rsp = self.engine.search(
            query,
            mode,
            filter_expr,
            top_k,
            summary_sents,
            summary_words,
            enable_summary,
            query_vec or [],
        )
        return _from_cpp_search(rsp)

    def batch_search(
        self,
        queries: list[str],
        modes: list[str] | None = None,
        filters: list[str] | None = None,
        top_k: int = 5,
        summary_sents: int = 2,
        summary_words: int = 45,
        enable_summary: bool = True,
        num_threads: int = 0,
        query_vecs: list[list[float]] | None = None,
    ) -> list[SearchResponseDTO]:
        rsps = self.engine.batch_search(
            queries,
            modes or [],
            filters or [],
            top_k,
            summary_sents,
            summary_words,
            enable_summary,
            num_threads,
            query_vecs or [],
        )
        return [_from_cpp_search(r) for r in rsps]

    def read_doc(self, doc_id: str, focus_query: str = "", max_words: int = 120) -> ReadResponseDTO:
        r = self.engine.read_doc(doc_id, focus_query, max_words)
        return ReadResponseDTO(
            found=bool(r.found),
            doc_id=r.doc_id,
            title=r.title,
            content=r.content,
            year=int(r.year),
            category=r.category,
            latency_us=float(r.latency_us),
        )

    def explain_trajectory(
        self,
        steps: list[dict[str, Any]],
        gold_doc_ids: list[str],
        gold_answer: str,
        top_k: int = 5,
    ) -> ExplainResultDTO:
        cpp_steps = []
        for s in steps:
            st = _core.TrajectoryStep()
            st.action = s.get("action", "")
            st.query = s.get("query", "")
            st.mode = s.get("mode", "bm25")
            st.filter = s.get("filter", "")
            st.doc_id = s.get("doc_id", "")
            st.returned_doc_ids = s.get("returned_doc_ids", [])
            st.returned_snippets = s.get("returned_snippets", [])
            if s.get("query_vec"):
                st.query_vec = s["query_vec"]
            cpp_steps.append(st)
        er = self.engine.explain_trajectory(cpp_steps, gold_doc_ids, gold_answer, top_k)
        return ExplainResultDTO(
            root_cause=er.root_cause,
            diagnostic_hint=er.diagnostic_hint,
            doc_traces=[
                {
                    "gold_doc_id": tr.gold_doc_id,
                    "in_corpus": tr.in_corpus,
                    "best_unfiltered_rank": tr.best_unfiltered_rank,
                    "best_filtered_rank": tr.best_filtered_rank,
                    "deep_unfiltered_rank": tr.deep_unfiltered_rank,
                    "deep_filtered_rank": tr.deep_filtered_rank,
                    "returned_in_topk": tr.returned_in_topk,
                    "answer_in_snippet": tr.answer_in_snippet,
                    "read_called": tr.read_called,
                    "doc_stage_cause": tr.doc_stage_cause,
                }
                for tr in er.doc_traces
            ],
        )

    def stats(self) -> dict[str, Any]:
        st = self.engine.stats()
        return {
            "doc_count": st.doc_count,
            "vocab_size": st.vocab_size,
            "total_postings": st.total_postings,
            "raw_posting_bytes": st.raw_posting_bytes,
            "compressed_posting_bytes": st.compressed_posting_bytes,
            "compression_ratio": round(st.raw_posting_bytes / max(1, st.compressed_posting_bytes), 3),
            "vector_dim": st.vector_dim,
            "vector_uint8_bytes": st.vector_uint8_bytes,
            "external_embeddings": self.engine.has_external_embeddings(),
            "codecs": {
                "dgap": st.count_dgap,
                "simd_bp128": st.count_simdbp,
                "bitmap": st.count_bitmap,
            },
        }


class HttpClient(SearchEnvClient):
    """Remote HTTP client with connection pooling, context management, and backoff retries."""

    def __init__(
        self,
        base_url: str,
        timeout_s: float = 30.0,
        max_retries: int = 3,
        http_client: Any | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self._owns_client = http_client is None
        self._client: Any = http_client or httpx.Client(base_url=self.base_url, timeout=timeout_s)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.request(method, path, json=payload)
                resp.raise_for_status()
                data: dict[str, Any] = resp.json()
                return data
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(0.2 * (2**attempt))
        raise RuntimeError(f"HTTP {method} {path} failed after {self.max_retries} attempts") from last_err

    @staticmethod
    def _parse_search(data: dict[str, Any]) -> SearchResponseDTO:
        return SearchResponseDTO(
            hits=[SearchHitDTO(**h) for h in data.get("hits", [])],
            latency_us=float(data.get("latency_us", 0.0)),
            route_used=str(data.get("route_used", "")),
            candidates_scored=int(data.get("candidates_scored", 0)),
            query_features=dict(data.get("query_features", {})),
        )

    def search(
        self,
        query: str,
        mode: str = "bm25",
        filter_expr: str = "",
        top_k: int = 5,
        summary_sents: int = 2,
        summary_words: int = 45,
        enable_summary: bool = True,
        query_vec: list[float] | None = None,
    ) -> SearchResponseDTO:
        data = self._request(
            "POST",
            "/search",
            {
                "query": query,
                "mode": mode,
                "filter": filter_expr,
                "top_k": top_k,
                "summary_sents": summary_sents,
                "summary_words": summary_words,
                "enable_summary": enable_summary,
                "include_rank_features": True,
                "query_vec": query_vec or [],
            },
        )
        return self._parse_search(data)

    def batch_search(
        self,
        queries: list[str],
        modes: list[str] | None = None,
        filters: list[str] | None = None,
        top_k: int = 5,
        summary_sents: int = 2,
        summary_words: int = 45,
        enable_summary: bool = True,
        num_threads: int = 0,
        query_vecs: list[list[float]] | None = None,
    ) -> list[SearchResponseDTO]:
        data = self._request(
            "POST",
            "/batch_search",
            {
                "queries": queries,
                "modes": modes or [],
                "filters": filters or [],
                "top_k": top_k,
                "summary_sents": summary_sents,
                "summary_words": summary_words,
                "enable_summary": enable_summary,
                "include_rank_features": True,
                "num_threads": num_threads,
                "query_vecs": query_vecs or [],
            },
        )
        return [self._parse_search(item) for item in data.get("results", [])]

    def read_doc(self, doc_id: str, focus_query: str = "", max_words: int = 120) -> ReadResponseDTO:
        data = self._request(
            "POST",
            "/read",
            {"doc_id": doc_id, "focus_query": focus_query, "max_words": max_words},
        )
        return ReadResponseDTO(**data)

    def explain_trajectory(
        self,
        steps: list[dict[str, Any]],
        gold_doc_ids: list[str],
        gold_answer: str,
        top_k: int = 5,
    ) -> ExplainResultDTO:
        data = self._request(
            "POST",
            "/explain",
            {
                "steps": steps,
                "gold_doc_ids": gold_doc_ids,
                "gold_answer": gold_answer,
                "top_k": top_k,
            },
        )
        return ExplainResultDTO(**data)

    def stats(self) -> dict[str, Any]:
        return self._request("GET", "/stats")


def build_env_client(cfg: EngineConfig, auto_save_snapshot: bool = False) -> SearchEnvClient:
    """Create LiveWebSearchClient, HttpClient, or zero-overhead InProcessClient from EngineConfig."""
    if cfg.server_url.startswith(("serper://", "tavily://")):
        from prismsearch.env.web_client import LiveWebSearchClient

        logger.info("Using Sim-to-Real LiveWebSearchClient (%s)", cfg.server_url)
        return LiveWebSearchClient(cfg.server_url)
    if cfg.server_url:
        logger.info("Using remote PrismSearch server at %s", cfg.server_url)
        return HttpClient(cfg.server_url)
    return InProcessClient.from_config(cfg, auto_save_snapshot=auto_save_snapshot)
