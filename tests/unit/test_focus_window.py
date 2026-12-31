"""Small search/read regressions for byte-bounded, query-focused snippets."""

from __future__ import annotations

from prismsearch.engine import _core


def test_search_keeps_sentence_final_han_entity() -> None:
    text = "🌊沿岸风光与路线介绍" * 15 + "签约地点为星河剧院。"
    engine = _core.SearchEngine()
    engine.add_document("D1", "会务", text)
    engine.build_index(False)

    snippet = engine.search("星河剧院", summary_words=8).hits[0].snippet
    assert "签约地点为星河剧院" in snippet
    assert text.endswith(snippet)
    assert len(snippet.encode()) <= 8 * 6


def test_search_prefers_rare_term_in_mixed_text_with_spaces() -> None:
    text = "年度 report one two three " + "年度" * 50 + "历届回顾" * 12 + "本期代号为Orbit9。"
    engine = _core.SearchEngine()
    engine.add_document("D1", "项目记录", text)
    for i in range(2, 7):
        engine.add_document(f"D{i}", "简报", "年度简报")
    engine.build_index(False)

    snippet = engine.search("年度 orbit9", summary_words=8).hits[0].snippet
    assert "本期代号为Orbit9" in snippet
    assert "年度" not in snippet
    assert len(snippet.encode()) <= 8 * 6


def test_focused_read_rewards_distinct_terms_once_and_preserves_utf8() -> None:
    text = "青松" * 30 + "🚀参观路线" * 12 + "青松展馆Vega42开放" + "🎨展览" * 20
    engine = _core.SearchEngine()
    engine.add_document("D1", "场馆", text)
    engine.build_index(False)

    snippet = engine.read_doc("D1", "青松 vega42", max_words=8).content
    assert "青松展馆Vega42开放" in snippet
    assert snippet in text
    assert len(snippet.encode()) <= 8 * 6


def test_read_without_matching_terms_keeps_prefix_fallback() -> None:
    text = "沿海城市与自然风光" * 20
    engine = _core.SearchEngine()
    engine.add_document("D1", "游记", text)
    engine.build_index(False)

    snippet = engine.read_doc("D1", "火车站", max_words=8).content
    assert snippet == text.encode()[:260].decode(errors="ignore")
