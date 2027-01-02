"""Rollout throughput, context compression, and snapshot cold-start benchmark."""

from __future__ import annotations

import gc
import json
import re
import time
from typing import Any

import numpy as np

from prismsearch.config import EngineConfig, resolve_path
from prismsearch.engine import _core
from prismsearch.utils.logging import get_logger

logger = get_logger(__name__)


def run_rollout_benchmark(
    cfg: EngineConfig,
    dev_qa_path: str = "data/processed/dev_qa.jsonl",
    out_report_path: str = "",
    py_compare_docs: int = 30000,
) -> dict[str, Any]:
    """Benchmark 155k build/snapshot load, OpenMP Batch-256 QPS, and rank-bm25 parity."""
    corpus_path = resolve_path(cfg.corpus_path)
    snap_path = resolve_path(cfg.snapshot_path)
    qa_path = resolve_path(dev_qa_path)

    docs = [json.loads(line) for line in corpus_path.open("r", encoding="utf-8")]
    qas = [json.loads(line) for line in qa_path.open("r", encoding="utf-8")][:512]
    queries = [q["question"] for q in qas]
    gold_sets = [set(q["gold_doc_ids"]) for q in qas]

    t0 = time.perf_counter()
    engine = _core.SearchEngine(vec_dim=cfg.vec_dim, ivf_nlist=cfg.ivf_nlist)
    for d in docs:
        engine.add_document(d["doc_id"], d["title"], d["text"], d.get("year", 0), d.get("category", ""))
    t_ingest = time.perf_counter() - t0

    t1 = time.perf_counter()
    engine.build_index(True)
    t_build = time.perf_counter() - t1

    snap_path.parent.mkdir(parents=True, exist_ok=True)
    t_sv0 = time.perf_counter()
    engine.save_index(str(snap_path))
    t_save = time.perf_counter() - t_sv0

    t_ld0 = time.perf_counter()
    loaded = _core.SearchEngine()
    loaded.load_index(str(snap_path))
    t_load = time.perf_counter() - t_ld0
    st = loaded.stats()

    del engine
    gc.collect()

    bm25_lats, hyb_lats = [], []
    bm25_hits, hyb_hits = 0, 0
    raw_chars, snip_chars = 0, 0
    for q, gset in zip(queries, gold_sets, strict=True):
        r_b = loaded.search(
            q, "bm25", "", cfg.top_k, cfg.summary_sents, cfg.summary_words, cfg.enable_summary
        )
        bm25_lats.append(r_b.latency_us / 1000.0)
        if any(h.doc_id in gset for h in r_b.hits):
            bm25_hits += 1
        for h in r_b.hits:
            raw_chars += h.raw_chars
            snip_chars += h.snippet_chars
        r_h = loaded.search(
            q, "hybrid", "", cfg.top_k, cfg.summary_sents, cfg.summary_words, cfg.enable_summary
        )
        hyb_lats.append(r_h.latency_us / 1000.0)
        if any(h.doc_id in gset for h in r_h.hits):
            hyb_hits += 1

    q256 = queries[:256]
    t_b0 = time.perf_counter()
    loaded.batch_search(
        q256,
        ["bm25"] * 256,
        [""] * 256,
        cfg.top_k,
        cfg.summary_sents,
        cfg.summary_words,
        cfg.enable_summary,
        0,
    )
    b256_bm25_ms = (time.perf_counter() - t_b0) * 1000.0

    t_h0 = time.perf_counter()
    loaded.batch_search(
        q256,
        ["hybrid"] * 256,
        [""] * 256,
        cfg.top_k,
        cfg.summary_sents,
        cfg.summary_words,
        cfg.enable_summary,
        0,
    )
    b256_hyb_ms = (time.perf_counter() - t_h0) * 1000.0

    del loaded
    gc.collect()

    from rank_bm25 import BM25Okapi

    sub_docs = docs[:py_compare_docs]
    sub_qs = queries[:64]

    def _py_tok(s: str) -> list[str]:
        return re.findall(r"[a-z0-9]{2,}", s.lower())

    t_pb0 = time.perf_counter()
    py_bm25 = BM25Okapi([_py_tok(f"{d['title']} {d['title']} {d['text']}") for d in sub_docs])
    t_py_build = time.perf_counter() - t_pb0

    py_lats = []
    t_pq0 = time.perf_counter()
    for q in sub_qs:
        tq0 = time.perf_counter()
        scores = py_bm25.get_scores(_py_tok(q))
        np.argpartition(scores, -5)[-5:]
        py_lats.append((time.perf_counter() - tq0) * 1000.0)
    py_total_ms = (time.perf_counter() - t_pq0) * 1000.0
    del py_bm25
    gc.collect()

    t_cb0 = time.perf_counter()
    env30 = _core.SearchEngine(vec_dim=cfg.vec_dim, ivf_nlist=cfg.ivf_nlist)
    for d in sub_docs:
        env30.add_document(d["doc_id"], d["title"], d["text"], d.get("year", 0), d.get("category", ""))
    env30.build_index(False)
    t_cpp_build = time.perf_counter() - t_cb0

    c_lats = []
    t_cq0 = time.perf_counter()
    for q in sub_qs:
        r = env30.search(q, "bm25", "", cfg.top_k, cfg.summary_sents, cfg.summary_words, cfg.enable_summary)
        c_lats.append(r.latency_us / 1000.0)
    cpp_total_ms = (time.perf_counter() - t_cq0) * 1000.0

    t_cm0 = time.perf_counter()
    env30.batch_search(
        sub_qs,
        ["bm25"] * len(sub_qs),
        [""] * len(sub_qs),
        cfg.top_k,
        cfg.summary_sents,
        cfg.summary_words,
        cfg.enable_summary,
        0,
    )
    cpp_batch_ms = (time.perf_counter() - t_cm0) * 1000.0

    cold_speedup = (t_ingest + t_build) / max(1e-6, t_load)
    codec_ratio = st.raw_posting_bytes / max(1, st.compressed_posting_bytes)
    ctx_saved_pct = 100.0 * (1.0 - snip_chars / max(1, raw_chars))
    py_qps = len(sub_qs) * 1000.0 / py_total_ms
    cpp_1t_qps = len(sub_qs) * 1000.0 / cpp_total_ms
    cpp_mt_qps = len(sub_qs) * 1000.0 / cpp_batch_ms

    lines = [
        f"PrismSearch Benchmark ({st.doc_count} passages, {st.vocab_size} vocab, {st.total_postings} postings)",
        "",
        "1. Index Build & Binary Snapshot Cold-Start",
        f"   Fresh build:   ingest={t_ingest:.2f}s, build={t_build:.2f}s, total={t_ingest + t_build:.2f}s",
        f"   Snapshot:      {snap_path.stat().st_size / 1048576:.2f} MB | save={t_save:.2f}s | load={t_load:.2f}s ({cold_speedup:.1f}x faster)",
        f"   Postings:      raw={st.raw_posting_bytes / 1048576:.2f} MB -> compressed={st.compressed_posting_bytes / 1048576:.2f} MB ({codec_ratio:.2f}x; dgap={st.count_dgap}, bp128={st.count_simdbp}, bitmap={st.count_bitmap})",
        f"   Vectors ({st.vector_dim}d): fp32={st.vector_uint8_bytes * 4 / 1048576:.2f} MB -> uint8={st.vector_uint8_bytes / 1048576:.2f} MB (-75.0%)",
        "",
        f"2. 512 HotpotQA Validation Queries ({st.doc_count:,} passages)",
        f"   BM25+Summary:   p50={np.percentile(bm25_lats, 50):.2f} ms | p99={np.percentile(bm25_lats, 99):.2f} ms | hop1_hit@5={100.0 * bm25_hits / len(queries):.1f}%",
        f"   Hybrid+Summary: p50={np.percentile(hyb_lats, 50):.2f} ms | p99={np.percentile(hyb_lats, 99):.2f} ms | hop1_hit@5={100.0 * hyb_hits / len(queries):.1f}%",
        f"   Summary compression: -{ctx_saved_pct:.1f}% chars",
        f"   OpenMP Batch-256: BM25={b256_bm25_ms:.1f} ms ({256000.0 / b256_bm25_ms:.1f} QPS) | Hybrid={b256_hyb_ms:.1f} ms ({256000.0 / b256_hyb_ms:.1f} QPS)",
        "",
        f"3. Comparison vs Python rank-bm25 ({py_compare_docs} docs, 64 queries)",
        f"   Index build:   rank-bm25={t_py_build:.2f}s vs prismsearch={t_cpp_build:.2f}s",
        f"   rank-bm25 (no summary):   p50={np.percentile(py_lats, 50):.2f} ms | qps={py_qps:.1f}",
        f"   prismsearch 1T (+summary): p50={np.percentile(c_lats, 50):.2f} ms | qps={cpp_1t_qps:.1f} ({cpp_1t_qps / py_qps:.1f}x)",
        f"   prismsearch MP (+summary): qps={cpp_mt_qps:.1f} ({cpp_mt_qps / py_qps:.1f}x)",
    ]
    report = "\n".join(lines) + "\n"
    if out_report_path:
        out_path = resolve_path(out_report_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
    print(report)
    return {
        "cold_load_sec": round(t_load, 3),
        "cold_start_speedup": round(cold_speedup, 2),
        "codec_ratio": round(codec_ratio, 3),
        "ctx_saved_pct": round(ctx_saved_pct, 1),
        "bm25_p50_ms": round(float(np.percentile(bm25_lats, 50)), 2),
        "bm25_p99_ms": round(float(np.percentile(bm25_lats, 99)), 2),
        "batch256_bm25_qps": round(256000.0 / b256_bm25_ms, 1),
        "batch256_hyb_qps": round(256000.0 / b256_hyb_ms, 1),
        "speedup_1t": round(cpp_1t_qps / py_qps, 1),
        "speedup_mp": round(cpp_mt_qps / py_qps, 1),
    }
