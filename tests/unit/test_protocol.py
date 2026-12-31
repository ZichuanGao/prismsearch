"""Unit tests for XML protocol parsing and truncation."""

from __future__ import annotations

from prismsearch.rlvr.protocol import parse_agent_turn, truncate_at_earliest_action_tag


def test_parse_search_with_embedded_gt() -> None:
    act = parse_agent_turn(
        '<think>Filter to 2024-2025.</think><search mode="hybrid" filter="year>=2024;year<=2025">世界人工智能大会</search>'
    )
    assert act.format_valid
    assert act.kind == "search"
    assert act.mode == "hybrid"
    assert act.filter_expr == "year>=2024;year<=2025"
    assert act.query == "世界人工智能大会"


def test_parse_single_quoted_attributes() -> None:
    act = parse_agent_turn(
        "<think>Single quotes.</think><search mode='hybrid' filter='year>=2024'>AI</search>"
    )
    assert act.format_valid
    assert act.mode == "hybrid"
    assert act.filter_expr == "year>=2024"


def test_parse_read_and_answer() -> None:
    r = parse_agent_turn('<think>Inspect document.</think><read doc_id="D001">Corliss Archer</read>')
    assert r.format_valid and r.kind == "read" and r.doc_id == "D001" and r.query == "Corliss Archer"

    a = parse_agent_turn('<think>Verified.</think><answer cite="D001, D002">Chief of Protocol</answer>')
    assert a.format_valid and a.kind == "answer" and a.citations == ["D001", "D002"]


def test_rejects_malformed_turns() -> None:
    assert not parse_agent_turn('<answer cite="D1">yes</answer><think>late</think>').format_valid
    assert not parse_agent_turn("<think>t</think><search>a</search><answer>b</answer>").format_valid
    assert not parse_agent_turn('<think>t</think><answer cite="D1">yes</answer> extra').format_valid


def test_earliest_closing_tag_truncation() -> None:
    raw = '<think>t</think><read doc_id="D1">q</read><search>extra</search>'
    assert truncate_at_earliest_action_tag(raw) == '<think>t</think><read doc_id="D1">q</read>'
