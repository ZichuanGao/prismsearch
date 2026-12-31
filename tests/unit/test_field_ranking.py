"""Field, phrase, retrieval lane and diagnostic invariants on synthetic documents."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from prismsearch.engine import _core


def test_title_weight_is_a_query_setting_not_baked_into_snapshot(tmp_path: Path) -> None:
    engine = _core.SearchEngine(phrase_boost=0)
    engine.add_document("T", "Aurora", "shapes")
    engine.add_document("B", "Shapes", "aurora")
    engine.build_index(False)
    snap = tmp_path / "fields.psidx"
    engine.save_index(str(snap))
    assert snap.read_bytes()[:8] == b"PRISM003"
    assert engine.search("Aurora").hits[0].doc_id == "T"
    reloaded = _core.SearchEngine(title_weight=0.5, phrase_boost=0)
    reloaded.load_index(str(snap))
    assert reloaded.search("Aurora").hits[0].doc_id == "B"
    with pytest.raises(ValueError, match="unique"):
        engine.add_document("B", "Duplicate", "ambiguous")


def test_phrase_preserves_order_and_boundaries() -> None:
    engine = _core.SearchEngine()
    for doc_id, name in [("R", "York New"), ("E", "New York"), ("P", "New Yorkshire")]:
        engine.add_document(doc_id, name, "New rail terminal in York.")
    engine.build_index(False)
    hits = engine.search('"New York" rail').hits
    assert hits[0].doc_id == "E"
    assert hits[0].rank_features["exact_title"] == 1
    assert all(not h.rank_features["phrase_match"] for h in hits[1:])
    assert [h.doc_id for h in engine.search("York New").hits][:1] == ["R"]


def test_query_identifiers_and_word_versions() -> None:
    engine = _core.SearchEngine()
    engine.add_document("a", "C++", "Tools for GPT-4")
    engine.add_document("b", "C#", "Tools for GPT-5")
    engine.build_index()
    for query, doc_id in [("C#", "b"), ("c++", "a"), ("GPT-5", "b"), ("GPT-4", "a")]:
        assert engine.search(query, "hybrid").hits[0].doc_id == doc_id
    assert not engine.search("zzz-nonexistent-keyword", "hybrid").hits


def test_dense_index_requires_compatible_query_and_allows_new_documents() -> None:
    engine = _core.SearchEngine(vec_dim=16)
    engine.add_document("a", "Aurora", "cold")
    engine.add_document("b", "Orion", "warm")
    engine.build_index(False)
    mat = np.eye(2, 16, dtype=np.float32)
    engine.set_external_embeddings(mat)
    for vector in ([], [1.0], [float("nan")] * 16, [0.0] * 16):
        rsp = engine.search("Aurora", "hybrid", query_vec=vector)
        assert [h.doc_id for h in rsp.hits] == ["a"]
        assert "dense_query_unavailable" in rsp.route_used
    hit = engine.search("unrelated", "hybrid", query_vec=mat[1].tolist()).hits[0]
    assert hit.doc_id == "b"
    assert hit.rank_features["vector_rank"] == 1
    assert hit.rank_features["lexical_rank"] == 0
    assert hit.rank_features["base_score"] == pytest.approx(0.85 / 61)


def test_field_normalization_and_filter_alignment() -> None:
    engine = _core.SearchEngine(phrase_boost=0)
    engine.add_document("x", "mercury", "unrelated " * 60, 2010, "music")
    engine.add_document("y", "mercury", "unrelated", 2011, "music")
    engine.add_document("z", "unrelated", "mercury", 2012, "science")
    engine.build_index(False)
    hits = {h.doc_id: h for h in engine.search("mercury").hits}
    assert hits["x"].score == hits["y"].score
    assert hits["x"].rank_features["title_coverage"] == 1
    filtered = engine.search("mercury", filter="year>=2011;type=music").hits
    assert len(filtered) == 1 and filtered[0].doc_id == "y"
    assert filtered[0].score == hits["y"].score


def test_hybrid_replay_uses_same_selection_window_as_search() -> None:
    engine = _core.SearchEngine(64, 4)
    for i in range(48):
        engine.add_document(str(i), "record", "red moon" if i == 2 else "moon red")
    engine.build_index()
    hits = engine.search("red moon", "hybrid", top_k=3).hits
    step = _core.TrajectoryStep()
    step.action, step.query, step.mode = "search", "red moon", "hybrid"
    step.returned_doc_ids = [h.doc_id for h in hits]
    step.returned_snippets = [h.snippet for h in hits]
    traces = engine.explain_trajectory([step], step.returned_doc_ids + ["47"], "red", 3).doc_traces
    assert [t.best_filtered_rank for t in traces[:3]] == [1, 2, 3]
    assert traces[-1].best_filtered_rank == -1
    assert traces[-1].deep_filtered_rank == 48
    assert traces[-1].doc_stage_cause == "E3_RANK_CUTOFF"


def test_read_only_credits_text_actually_returned() -> None:
    engine = _core.SearchEngine()
    engine.add_document("d", "City", "Aster Lake is near Sofia.")
    engine.build_index(False)
    step = _core.TrajectoryStep()
    step.action, step.doc_id = "read", "d"
    step.returned_doc_ids = ["d"]
    step.returned_snippets = ["Aster Lake"]
    explanation = engine.explain_trajectory([step], ["d"], "Sofia")
    assert explanation.root_cause == "E4_COMPRESS_LOSS"
    assert not explanation.doc_traces[0].answer_in_snippet
    step.returned_snippets = ["Aster Lake is near Sofia."]
    assert engine.explain_trajectory([step], ["d"], "Sofia").doc_traces[0].answer_in_snippet


@pytest.mark.parametrize("query", ["《雪山飞狐》作者", "“雪山飞狐”作者"])
def test_chinese_quoted_entity(query: str) -> None:
    engine = _core.SearchEngine()
    engine.add_document("a", "飞狐雪山", "作者未详")
    engine.add_document("b", "雪山飞狐", "作者介绍")
    engine.build_index(False)
    hit = engine.search(query).hits[0]
    assert hit.doc_id == "b"
    assert hit.rank_features["exact_title"] == 1
