"""Unit tests for XML protocol parsing and truncation."""

from __future__ import annotations

from prismsearch.rlvr.protocol import (
    parse_agent_turn,
    restore_stopped_action_tag,
    truncate_at_earliest_action_tag,
)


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


def test_tag_mentions_inside_think_do_not_corrupt_parsing_or_vllm_stop() -> None:
    # Model mentions <search> and <read> inside <think>, then vLLM strips closing </answer> on stop
    raw_stopped = (
        "<think>My earlier <search> and <read> calls confirmed D001 and D002.</think>"
        '<answer cite="D001,D002">Chief of Protocol'
    )
    restored = truncate_at_earliest_action_tag(restore_stopped_action_tag(raw_stopped, "stop"))
    act = parse_agent_turn(restored)
    assert act.format_valid and act.kind == "answer"
    assert act.answer == "Chief of Protocol" and act.citations == ["D001", "D002"]

    # Unclosed <search> inside <think> followed by a real <search> action
    retry_turn = (
        '<think>Previous <search> missed the entity.</think><search mode="hybrid">Corliss Archer</search>'
    )
    act_retry = parse_agent_turn(retry_turn)
    assert act_retry.format_valid and act_retry.kind == "search"
    assert act_retry.mode == "hybrid" and act_retry.query == "Corliss Archer"

    # Length-truncated turns must NOT have a closing tag fabricated
    truncated = '<think>Thinking...</think><answer cite="D001">Partial ans'
    assert not parse_agent_turn(restore_stopped_action_tag(truncated, "length")).format_valid
