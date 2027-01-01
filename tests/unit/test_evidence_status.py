"""Evidence checks that must precede attribution to the model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from prismsearch.engine import _core
from prismsearch.env.client import InProcessClient
from prismsearch.evolution.curriculum import analyze_pass_at_g, export_active_curriculum


def _read(doc_id: str, text: str) -> dict[str, Any]:
    return {"action": "read", "doc_id": doc_id, "returned_doc_ids": [doc_id], "returned_snippets": [text]}


@pytest.mark.parametrize("ids", [["missing"], ["D001", "missing"], ["missing", "D001"]])
def test_missing_corpus_takes_precedence(mini_env_client: InProcessClient, ids: list[str]) -> None:
    result = mini_env_client.explain_trajectory([], ids, "Shirley Temple")
    assert result.root_cause == "NOT_IN_CORPUS"
    assert not result.diagnostic_hint
    assert [t["gold_doc_id"] for t in result.doc_traces] == ids
    for trace in result.doc_traces:
        if trace["gold_doc_id"] == "missing":
            assert not trace["in_corpus"]
            assert trace["doc_stage_cause"] == "NOT_IN_CORPUS"
        else:
            assert trace["doc_stage_cause"] == "E1_QUERY_MISS"


@pytest.mark.parametrize(
    ("answer", "text"),
    [("yes", "She was an actress."), ("unknown", "No such fact."), ("actress", "   "), ("", "actress")],
)
def test_unverifiable_observation(mini_env_client: InProcessClient, answer: str, text: str) -> None:
    result = mini_env_client.explain_trajectory([_read("D002", text)], ["D002"], answer)
    assert result.root_cause == "INSUFFICIENT_EVIDENCE"
    assert result.doc_traces[0]["doc_stage_cause"] == result.root_cause
    assert not result.diagnostic_hint


def test_empty_labels_and_missing_snippets(mini_env_client: InProcessClient) -> None:
    assert mini_env_client.explain_trajectory([], [], "Paris").root_cause == "INSUFFICIENT_EVIDENCE"
    steps = [{"action": "search", "query": "Shirley Temple", "returned_doc_ids": ["D002"]}]
    result = mini_env_client.explain_trajectory(steps, ["D002"], "actress")
    assert result.root_cause == "INSUFFICIENT_EVIDENCE"


def test_chinese_boolean_in_ordinary_text_is_not_an_answer_span() -> None:
    engine = _core.SearchEngine()
    engine.add_document("A", "场馆", "这是一个场馆。")
    engine.build_index(False)
    result = InProcessClient(engine).explain_trajectory([_read("A", "这是一个场馆。")], ["A"], "是")
    assert result.root_cause == "INSUFFICIENT_EVIDENCE"
    assert not result.doc_traces[0]["answer_in_snippet"]


def test_bridge_alone_cannot_establish_the_answer(mini_env_client: InProcessClient) -> None:
    steps = [_read("D001", "Shirley Temple"), _read("D002", "American actress")]
    ids = ["D001", "D002"]
    explain = mini_env_client.explain_trajectory
    assert explain(steps, ids, "yes").root_cause == "INSUFFICIENT_EVIDENCE"
    assert explain(steps, ids, "diplomat").root_cause == "E4_COMPRESS_LOSS"
    steps.append(_read("D002", "American diplomat"))
    verified = explain(steps, ids, "diplomat")
    assert verified.root_cause == "E5_REASON_HALLUCINATION"
    assert all(trace["doc_stage_cause"] == "EVIDENCE_OBSERVED" for trace in verified.doc_traces)
    assert not verified.doc_traces[0]["answer_in_snippet"]
    assert verified.doc_traces[1]["answer_in_snippet"]


def test_review_cases_are_counted_but_never_retried_or_exported(tmp_path: Path) -> None:
    def record(cause: str, em: float = 0.0) -> dict[str, Any]:
        return {
            "question": "Q",
            "gold_answer": "A",
            "gold_doc_ids": ["D"],
            "reward": {"em": em},
            "explain": {"root_cause": cause, "diagnostic_hint": ""} if not em else None,
        }

    missing = record("NOT_IN_CORPUS")
    unknown = record("INSUFFICIENT_EVIDENCE")
    miss = record("E1_QUERY_MISS")
    old = record("E5_REASON_HALLUCINATION")
    old["explain"]["doc_traces"] = [{"in_corpus": False, "doc_stage_cause": "NOT_IN_CORPUS"}]
    ambiguous = record("E5_REASON_HALLUCINATION")
    ambiguous["explain"]["doc_traces"] = [
        {"in_corpus": True, "doc_stage_cause": "E5_REASON_HALLUCINATION", "answer_in_snippet": False}
    ]
    analysis = analyze_pass_at_g(
        {
            "missing": [missing, record("", 1.0)],
            "unknown": [unknown, unknown, miss],
            "legacy": [old],
            "tie": [miss, ambiguous],
            "retry": [miss, miss, unknown],
        }
    )
    review = {item["qid"]: item["review_reason"] for item in analysis["needs_review"]}
    assert review == {
        "missing": "NOT_IN_CORPUS",
        "unknown": "INSUFFICIENT_EVIDENCE",
        "legacy": "NOT_IN_CORPUS",
        "tie": "INSUFFICIENT_EVIDENCE",
    }
    assert analysis["needs_review_count"] == 4
    assert analysis["total_failed_rollouts"] == 10
    assert analysis["failure_root_causes"]["NOT_IN_CORPUS"]["count"] == 2
    assert analysis["failure_root_causes"]["INSUFFICIENT_EVIDENCE"]["count"] == 4
    assert old["explain"]["root_cause"] == "E5_REASON_HALLUCINATION"
    assert [item["qid"] for item in analysis["deadlocked"]] == ["retry"]
    path = tmp_path / "active.jsonl"
    assert export_active_curriculum(analysis, path) == 1
    assert "retry" in path.read_text()


def test_missing_labels_never_enter_the_active_curriculum(tmp_path: Path) -> None:
    record = {"question": "Q", "gold_answer": "A", "gold_doc_ids": [], "reward": {"em": 1.0}}
    analysis = analyze_pass_at_g({"unlabelled": [record]})
    assert analysis["needs_review"][0]["review_reason"] == "INSUFFICIENT_EVIDENCE"
    assert analysis["mastered_count"] == 0
    assert export_active_curriculum(analysis, tmp_path / "active.jsonl") == 0


def test_blank_causes_do_not_mask_insufficient_evidence_review() -> None:
    blank = {
        "question": "Q",
        "gold_answer": "A",
        "gold_doc_ids": ["D"],
        "reward": {"em": 0.0},
        "explain": {"root_cause": "   "},
    }
    insuff = {
        "question": "Q",
        "gold_answer": "A",
        "gold_doc_ids": ["D"],
        "reward": {"em": 0.0},
        "explain": {"root_cause": " INSUFFICIENT_EVIDENCE "},
    }
    analysis = analyze_pass_at_g({"q": [blank, blank, insuff]})
    assert analysis["needs_review_count"] == 1
    assert analysis["needs_review"][0]["review_reason"] == "INSUFFICIENT_EVIDENCE"
    assert analysis["deadlocked_count"] == 0
