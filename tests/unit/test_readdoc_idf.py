"""IDF-weighted focus window and sentence selection in ReadDoc."""

from __future__ import annotations

from prismsearch.engine import _core
from prismsearch.env.client import InProcessClient


def test_readdoc_english_long_sentence_centers_on_rare_term_over_leading_common_words() -> None:
    filler = " ".join(f"background{i}" for i in range(90))
    long_sentence = f"This annual report reviews {filler} before revealing project Orbit9 in Geneva."
    engine = _core.SearchEngine()
    engine.add_document("target", " Operations ", long_sentence)
    for idx in range(1, 9):
        engine.add_document(f"bg_{idx}", "Summary", "This annual report covers routine quarterly metrics.")
    engine.build_index(False)

    excerpt = engine.read_doc("target", "annual report Orbit9", max_words=20).content
    assert "Orbit9" in excerpt
    assert "Geneva" in excerpt


def test_readdoc_prefers_rare_entity_sentence_across_multi_sentence_document() -> None:
    boilerplate_sents = [f"第{i}节记录了年度工作会议的常规简报与部门日常巡检安排。" for i in range(1, 8)]
    target_sent = "第8节披露核心载荷代号为玄鸟九号，总设计师在西昌完成交付。"
    full_text = "".join(boilerplate_sents + [target_sent])

    engine = _core.SearchEngine()
    engine.add_document("D1", "工程档案", full_text)
    for idx in range(2, 10):
        engine.add_document(f"D{idx}", "例行简报", "本年度工作会议简报汇总了各部门常规巡检记录。")
    engine.build_index(False)

    client = InProcessClient(engine)
    read_rsp = client.read_doc("D1", "年度 简报 玄鸟九号", max_words=36)
    assert "玄鸟九号" in read_rsp.content

    steps = [
        {
            "action": "read",
            "doc_id": "D1",
            "query": "年度 简报 玄鸟九号",
            "returned_doc_ids": ["D1"],
            "returned_snippets": [read_rsp.content],
        }
    ]
    explain = client.explain_trajectory(steps, ["D1"], "玄鸟九号")
    assert explain.root_cause == "E5_REASON_HALLUCINATION"
    assert explain.doc_traces[0]["answer_in_snippet"] is True


def test_readdoc_unbuilt_engine_falls_back_to_uniform_weights() -> None:
    text = "常规说明" * 30 + "关键节点Alpha77启用" + "后续章节" * 30
    engine = _core.SearchEngine()
    engine.add_document("D1", "未构建索引", text)
    # Intentionally do not call engine.build_index(...)
    excerpt = engine.read_doc("D1", "alpha77", max_words=10).content
    assert "Alpha77" in excerpt
