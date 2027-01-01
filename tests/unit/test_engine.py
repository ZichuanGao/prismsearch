"""Unit tests for C++17 SearchEngine: external embeddings, UTF-8 fallback, bridge E4, snapshots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from prismsearch.engine import _core


def test_external_384d_embeddings_utf8_and_hybrid_attribution() -> None:
    engine = _core.SearchEngine(vec_dim=384, ivf_nlist=4)
    zh_long = "人工智能大模型与搜索引擎架构深度融合实践，" * 25
    engine.add_document("M0", "Alpha", "Geology and rocks filler text.", 2020, "general")
    engine.add_document("M1", "Beta", "Oceanography filler text.", 2021, "general")
    engine.add_document("M2", "Gamma", "Botany and flowers filler text.", 2022, "general")
    engine.add_document("M3", "Semantic Target", zh_long, 2024, "tech")
    engine.build_index(False)

    rng = np.random.RandomState(42)
    mat = rng.randn(4, 384).astype(np.float32) * 0.05
    qvec = np.zeros(384, dtype=np.float32)
    qvec[17] = 1.0
    mat[3] = qvec
    engine.set_external_embeddings(mat)
    assert engine.has_external_embeddings()

    sr = engine.search("zero_lexical_overlap_query", "hybrid", "", 3, 2, 45, True, qvec.tolist())
    assert sr.hits[0].doc_id == "M3"
    snip = sr.hits[0].snippet
    snip.encode("utf-8").decode("utf-8")
    assert "\ufffd" not in snip and len(snip.encode("utf-8")) <= 260

    bs = engine.batch_search(
        ["zero_lexical_overlap_query"], ["hybrid"], [""], 3, 2, 45, True, 0, [qvec.tolist()]
    )
    assert bs[0].hits[0].doc_id == "M3"

    st = _core.TrajectoryStep()
    st.action = "search"
    st.query = "zero_lexical_overlap_query"
    st.mode = "hybrid"
    st.filter = "year>=2025"
    st.query_vec = qvec.tolist()
    er = engine.explain_trajectory([st], ["M3"], "大模型", 3)
    assert er.root_cause == "E2_FILTER_CUT"
    assert er.doc_traces[0].best_unfiltered_rank == 1
    assert "year>=2025" in er.diagnostic_hint


def test_bridge_entity_e4_and_boolean_guard() -> None:
    engine = _core.SearchEngine(vec_dim=64, ivf_nlist=2)
    hop1_text = (
        "Starlight Chronicles is a sci-fi novel published in 1995 about deep space navigation. "
        "Critics praised its pacing and world-building across three volumes released worldwide. "
        "The book won several literary awards in Europe and North America during the late nineties. "
        "Many readers noted its orbital physics and crew dialogues throughout the plot. "
        "In the epilogue, the protagonist arrives at the star system Alpha Centauri."
    )
    engine.add_document("B_HOP1", "Starlight Chronicles", hop1_text, 1995, "general")
    engine.add_document(
        "B_HOP2", "Alpha Centauri", "Alpha Centauri contains the red dwarf star Proxima.", 1995, "general"
    )
    engine.add_document(
        "B_YN", "Policy Note", "The old rule is no longer active. Details follow. " * 8, 2020, "policy"
    )
    engine.build_index(True)

    sr = engine.search("Starlight Chronicles", "bm25", "", 5, 1, 18, True)
    assert sr.hits[0].doc_id == "B_HOP1"
    st = _core.TrajectoryStep()
    st.action = "search"
    st.query = "Starlight Chronicles"
    st.mode = "bm25"
    st.returned_doc_ids = [h.doc_id for h in sr.hits]
    st.returned_snippets = [h.snippet for h in sr.hits]
    er = engine.explain_trajectory([st], ["B_HOP1", "B_HOP2"], "Proxima", 5)
    assert er.root_cause == "E4_COMPRESS_LOSS"
    assert "B_HOP1" not in er.diagnostic_hint and "B_HOP2" not in er.diagnostic_hint
    assert "Search first" in er.diagnostic_hint and "bridge" in er.diagnostic_hint

    st_yn = _core.TrajectoryStep()
    st_yn.action = "search"
    st_yn.query = "Policy Note"
    st_yn.mode = "bm25"
    st_yn.returned_doc_ids = ["B_YN"]
    st_yn.returned_snippets = ["Details follow."]
    er_yn = engine.explain_trajectory([st_yn], ["B_YN"], "no", 5)
    assert er_yn.root_cause == "INSUFFICIENT_EVIDENCE"
    assert not er_yn.diagnostic_hint


def test_binary_snapshot_parity_and_crc(tmp_path: Path) -> None:
    snap = tmp_path / "mini.psidx"
    e1 = _core.SearchEngine(vec_dim=64, ivf_nlist=4)
    e1.add_document("D1", "Shirley Temple", "Chief of Protocol of the United States.", 1976, "person")
    e1.add_document(
        "ZH1", "2024世界人工智能大会", "上海世博中心发布人工智能全球治理上海宣言。", 2024, "event"
    )
    e1.build_index(True)
    e1.save_index(str(snap))

    e2 = _core.SearchEngine()
    e2.load_index(str(snap))
    r1 = e1.search("Shirley Temple Chief of Protocol", "hybrid", "", 2)
    r2 = e2.search("Shirley Temple Chief of Protocol", "hybrid", "", 2)
    assert [h.doc_id for h in r1.hits] == [h.doc_id for h in r2.hits]
    assert r1.hits[0].score == pytest.approx(r2.hits[0].score, abs=1e-6)

    raw = bytearray(snap.read_bytes())
    raw[24] ^= 0xFF
    snap.write_bytes(bytes(raw))
    with pytest.raises(RuntimeError, match="CRC32"):
        _core.SearchEngine().load_index(str(snap))
