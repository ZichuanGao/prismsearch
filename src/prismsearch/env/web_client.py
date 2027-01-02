"""Sim-to-Real live web search environment client (`serper://` and `tavily://`) backed by C++ focus windows."""

from __future__ import annotations

import os
import re
import threading
import time
from html.parser import HTMLParser
from typing import Any

import httpx

from prismsearch.engine import _core
from prismsearch.env.client import (
    ExplainResultDTO,
    ReadResponseDTO,
    SearchEnvClient,
    SearchHitDTO,
    SearchResponseDTO,
)


class _HTMLTextExtractor(HTMLParser):
    """Lightweight stdlib HTML-to-text stripper skipping script/style blocks."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg"):
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg") and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            stripped = data.strip()
            if stripped:
                self._chunks.append(stripped)

    def get_text(self) -> str:
        return re.sub(r"\s+", " ", " ".join(self._chunks)).strip()


def strip_html_to_text(raw_html: str, max_chars: int = 24000) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(raw_html[: max_chars * 3])
    return parser.get_text()[:max_chars]


class LiveWebSearchClient(SearchEnvClient):
    """Adapter bridging trained PrismSearch RLVR agents directly onto live Web Search APIs (Sim-to-Real).

    Configure `server_url: "serper://google"` (requires `SERPER_API_KEY`) or `"tavily://search"`
    (requires `TAVILY_API_KEY`). Uses PrismSearch's C++17 `SearchEngine` focus-window extractor
    for `<read doc_id="WEB0001">focus keywords</read>` on fetched web pages.
    """

    def __init__(
        self,
        provider_url: str = "serper://google",
        api_key: str | None = None,
        timeout_s: float = 20.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        scheme = provider_url.split("://", 1)[0].strip().lower()
        if scheme not in ("serper", "tavily"):
            raise ValueError(f"Unsupported live web provider scheme: {provider_url}")
        self.provider = scheme
        env_var = "SERPER_API_KEY" if scheme == "serper" else "TAVILY_API_KEY"
        self.api_key = api_key or os.environ.get(env_var, "")
        if not self.api_key and http_client is None:
            raise ValueError(f"{env_var} environment variable is required for {provider_url}")

        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            timeout=timeout_s,
            follow_redirects=True,
            headers={"User-Agent": "PrismSearch-DeepResearchAgent/0.2"},
        )
        self._lock = threading.Lock()
        self._url_to_id: dict[str, str] = {}
        self._docs: dict[str, dict[str, str]] = {}

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _register_web_hit(self, url: str, title: str, snippet: str, raw_content: str = "") -> str:
        key = url.strip() or f"urn:snippet:{title}:{snippet[:40]}"
        with self._lock:
            existing_id = self._url_to_id.get(key)
            if existing_id is not None:
                if raw_content and not self._docs[existing_id]["full_text"]:
                    self._docs[existing_id]["full_text"] = raw_content
                return existing_id
            did = f"WEB{len(self._docs) + 1:04d}"
            self._url_to_id[key] = did
            clean_title = re.sub(r"\s+", " ", title).strip() or url.strip()
            clean_snip = re.sub(r"\s+", " ", snippet).strip()
            self._docs[did] = {
                "url": url.strip(),
                "title": clean_title,
                "snippet": clean_snip,
                "full_text": raw_content.strip(),
            }
            return did

    def search(
        self,
        query: str,
        mode: str = "bm25",
        filter_expr: str = "",
        top_k: int = 5,
        summary_sents: int = 1,
        summary_words: int = 22,
        enable_summary: bool = True,
        query_vec: list[float] | None = None,
    ) -> SearchResponseDTO:
        t0 = time.perf_counter()
        eff_q = query.strip()
        if filter_expr:
            for part in filter_expr.split(";"):
                if part.startswith("year>="):
                    eff_q = f"{eff_q} after:{int(part[6:]) - 1}"
                elif part.startswith("year<="):
                    eff_q = f"{eff_q} before:{int(part[6:]) + 1}"

        raw_items: list[tuple[str, str, str, str]] = []
        if self.provider == "serper":
            rsp = self._client.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": self.api_key, "Content-Type": "application/json"},
                json={"q": eff_q, "num": max(1, top_k)},
            )
            rsp.raise_for_status()
            for item in rsp.json().get("organic", [])[:top_k]:
                raw_items.append(
                    (
                        str(item.get("link", "")),
                        str(item.get("title", "")),
                        str(item.get("snippet", "")),
                        "",
                    )
                )
        else:
            rsp = self._client.post(
                "https://api.tavily.com/search",
                headers={"Content-Type": "application/json"},
                json={
                    "api_key": self.api_key,
                    "query": eff_q,
                    "max_results": max(1, top_k),
                    "include_raw_content": True,
                },
            )
            rsp.raise_for_status()
            for item in rsp.json().get("results", [])[:top_k]:
                raw_items.append(
                    (
                        str(item.get("url", "")),
                        str(item.get("title", "")),
                        str(item.get("content", "")),
                        str(item.get("raw_content") or ""),
                    )
                )

        hits: list[SearchHitDTO] = []
        for rank_idx, (url, title, snip, raw_body) in enumerate(raw_items, 1):
            did = self._register_web_hit(url, title, snip, raw_body)
            out_snip = snip
            if enable_summary and len(snip) > summary_words * 6:
                eng = _core.SearchEngine(vec_dim=16, ivf_nlist=1)
                eng.add_document(did, title or did, snip, 0, "web")
                eng.build_index(False)
                sub = eng.search(query, "bm25", "", 1, summary_sents, summary_words, True)
                if sub.hits:
                    out_snip = sub.hits[0].snippet
            hits.append(
                SearchHitDTO(
                    doc_id=did,
                    title=title or url,
                    snippet=out_snip,
                    score=round(1.0 / rank_idx, 4),
                    raw_chars=len(raw_body or snip),
                    snippet_chars=len(out_snip),
                )
            )

        lat_us = (time.perf_counter() - t0) * 1_000_000.0
        return SearchResponseDTO(
            hits=hits,
            latency_us=round(lat_us, 1),
            route_used=f"live_web:{self.provider}",
            candidates_scored=len(hits),
        )

    def batch_search(
        self,
        queries: list[str],
        modes: list[str] | None = None,
        filters: list[str] | None = None,
        top_k: int = 5,
        summary_sents: int = 1,
        summary_words: int = 22,
        enable_summary: bool = True,
        num_threads: int = 0,
        query_vecs: list[list[float]] | None = None,
    ) -> list[SearchResponseDTO]:
        m_list = modes or ["bm25"] * len(queries)
        f_list = filters or [""] * len(queries)
        return [
            self.search(q, m_list[i], f_list[i], top_k, summary_sents, summary_words, enable_summary)
            for i, q in enumerate(queries)
        ]

    def read_doc(self, doc_id: str, focus_query: str = "", max_words: int = 120) -> ReadResponseDTO:
        t0 = time.perf_counter()
        with self._lock:
            entry = dict(self._docs[doc_id]) if doc_id in self._docs else None
        if entry is None:
            return ReadResponseDTO(found=False, doc_id=doc_id)

        body = entry["full_text"]
        if not body and entry["url"].startswith(("http://", "https://")):
            try:
                page_rsp = self._client.get(entry["url"])
                if page_rsp.status_code == 200:
                    body = strip_html_to_text(page_rsp.text)
                    with self._lock:
                        if doc_id in self._docs:
                            self._docs[doc_id]["full_text"] = body
            except httpx.HTTPError:
                body = ""
        if not body:
            body = entry["snippet"]

        eng = _core.SearchEngine(vec_dim=16, ivf_nlist=1)
        eng.add_document(doc_id, entry["title"], body, 0, "web")
        eng.build_index(False)
        rr = eng.read_doc(doc_id, focus_query, max_words=max_words)
        lat_us = (time.perf_counter() - t0) * 1_000_000.0
        return ReadResponseDTO(
            found=True,
            doc_id=doc_id,
            title=entry["title"],
            content=rr.content,
            latency_us=round(lat_us, 1),
        )

    def explain_trajectory(
        self,
        steps: list[dict[str, Any]],
        gold_doc_ids: list[str],
        gold_answer: str,
        top_k: int = 5,
    ) -> ExplainResultDTO:
        ans_low = gold_answer.strip().lower()
        observed_ans = any(
            ans_low and ans_low in snip.lower() for st in steps for snip in st.get("returned_snippets", [])
        )
        cause = "E5_REASON_HALLUCINATION" if observed_ans else "INSUFFICIENT_EVIDENCE"
        return ExplainResultDTO(root_cause=cause, diagnostic_hint="", doc_traces=[])

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"provider": self.provider, "cached_web_docs": len(self._docs)}
