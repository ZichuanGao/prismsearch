"""Unit tests for Pass@G stratification, anti-leakage filtering, and resumable JSONL I/O."""

from __future__ import annotations

import json
from pathlib import Path

from prismsearch.evolution.curriculum import (
    analyze_pass_at_g,
    export_active_curriculum,
    strip_diagnostic_hint_for_rft,
)
from prismsearch.utils.repro import append_jsonl_atomic, load_completed_qids


def test_pass_at_g_stratification_and_curriculum(tmp_path: Path) -> None:
    def _rec(qid: str, em: float, cause: str = "E1_QUERY_MISS") -> dict:
        return {
            "qid": qid,
            "question": f"Q-{qid}",
            "gold_answer": "Ans",
            "gold_doc_ids": ["D1", "D2"],
            "reward": {"em": em, "citations_valid": em == 1.0},
            "explain": None if em >= 1.0 else {"root_cause": cause, "diagnostic_hint": "Refine query."},
        }

    grouped = {
        "q_mastered": [_rec("q_mastered", 1.0)] * 8,
        "q_frontier": [_rec("q_frontier", 1.0)] * 3 + [_rec("q_frontier", 0.0, "E4_COMPRESS_LOSS")] * 5,
        "q_deadlocked": [_rec("q_deadlocked", 0.0, "E2_FILTER_CUT")] * 8,
    }
    analysis = analyze_pass_at_g(grouped)
    assert analysis["mastered_count"] == 1
    assert analysis["frontier_count"] == 1
    assert analysis["deadlocked_count"] == 1
    assert analysis["deadlocked"][0]["dominant_cause"] == "E2_FILTER_CUT"

    out_curr = tmp_path / "curriculum.jsonl"
    n = export_active_curriculum(analysis, out_curr, mastered_keep_ratio=0.10)
    assert n == 3
    rows = [json.loads(line) for line in out_curr.read_text(encoding="utf-8").splitlines()]
    assert {"id", "question", "answer", "gold_doc_ids"}.issubset(rows[0].keys())


def test_anti_leakage_guard_strips_prompt_and_rejects_cot_mentions() -> None:
    clean = [
        {"role": "user", "content": "Question: Q1\n[Offline Diagnostic Hint for Training Unlock]: Read D1."},
        {
            "role": "assistant",
            "content": '<think>Snippet is incomplete, read D1.</think><read doc_id="D1">k</read>',
        },
    ]
    leak_en = [
        {"role": "user", "content": "Question: Q1\n[Offline Diagnostic Hint for Training Unlock]: Read D1."},
        {
            "role": "assistant",
            "content": '<think>According to the diagnostic hint, read D1.</think><read doc_id="D1">k</read>',
        },
    ]
    leak_zh = [
        {
            "role": "user",
            "content": "Question: Q1\n[Offline Diagnostic Hint for Training Unlock]: 去掉过滤。",
        },
        {
            "role": "assistant",
            "content": '<think>根据提示我应该去掉过滤条件。</think><search mode="bm25">上海</search>',
        },
    ]

    cleaned, ok, _ = strip_diagnostic_hint_for_rft(clean, strict_think_check=True)
    assert ok and "Offline Diagnostic Hint" not in cleaned[0]["content"]
    _, ok_en, reason_en = strip_diagnostic_hint_for_rft(leak_en, strict_think_check=True)
    assert (not ok_en) and "diagnostic hint" in reason_en.lower()
    _, ok_zh, reason_zh = strip_diagnostic_hint_for_rft(leak_zh, strict_think_check=True)
    assert (not ok_zh) and "根据提示" in reason_zh


def test_resumable_jsonl_roundtrip(tmp_path: Path) -> None:
    ckpt = tmp_path / "run.jsonl"
    append_jsonl_atomic(ckpt, {"qid": "q1", "em": 1.0})
    append_jsonl_atomic(ckpt, {"qid": "q2", "em": 0.0})
    assert load_completed_qids(ckpt) == {"q1", "q2"}
