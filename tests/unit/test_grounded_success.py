"""Keep answer correctness separate from evidence-backed self-evolution wins."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from prismsearch.env.client import InProcessClient
from prismsearch.evolution.curriculum import analyze_pass_at_g
from prismsearch.evolution.pipeline import _rft_training_tokens, select_rft_unlocked_sample
from prismsearch.rlvr.rollout import RolloutRecord, run_multi_turn_rollout


def _play(
    client: InProcessClient,
    cite: str,
    *,
    search: bool = True,
    baseline: bool = False,
) -> RolloutRecord:
    qa = {
        "id": "q",
        "question": "What office did the star of Kiss and Tell hold?",
        "answer": "Chief of Protocol",
        "gold_doc_ids": ["D001", "D002"],
    }
    turns = ["<think>Find evidence.</think><search>Shirley Temple 上海</search>"] if search else []
    turns.append(f'<think>Done.</think><answer cite="{cite}">Chief of Protocol</answer>')
    return run_multi_turn_rollout(client, qa, lambda _, i, __: turns[i], two_action_baseline=baseline)


def _row(record: RolloutRecord) -> dict[str, Any]:
    return dataclasses.asdict(record)


@pytest.mark.parametrize(
    ("cite", "search"),
    [
        ("", False),
        ("D001,D002", False),
        ("", True),
        ("ZH0001", True),
        ("D001", True),
        ("D001,D002,ZH0001", True),
        ("D001,D002,D001", True),
        ("D001,D002,ghost", True),
    ],
)
def test_unsupported_answers_neither_unlock_nor_master(
    mini_env_client: InProcessClient, cite: str, search: bool
) -> None:
    rec = _play(mini_env_client, cite, search=search)
    assert rec.reward and rec.reward.em == 1.0 and not rec.reward.citations_valid
    if search:
        assert {"D001", "D002", "ZH0001"} <= set(rec.observed_doc_ids)
    assert rec.explain and rec.explain["root_cause"] == "UNGROUNDED_CITATIONS"
    assert select_rft_unlocked_sample([rec], "E1_QUERY_MISS") == (None, 0)
    result = analyze_pass_at_g({"q": [_row(rec)] * 8})
    entry = result["deadlocked"][0]
    assert entry["pass_rate"] == 0.0 and entry["answer_pass_rate"] == 1.0
    assert entry["dominant_cause"] == "UNGROUNDED_CITATIONS" and entry["diagnostic_hint"]
    assert result["total_failed_rollouts"] == 8


def test_complete_citations_unlock_and_count_separately(mini_env_client: InProcessClient) -> None:
    good = _play(mini_env_client, "D002,D001")
    partial = _play(mini_env_client, "D001")
    assert good.reward and good.reward.citations_valid and good.explain is None
    assert partial.reward and 0.0 < partial.reward.r_ev < 1.0
    sample, _ = select_rft_unlocked_sample([partial, good], "E1_QUERY_MISS")
    assert sample and sample["messages"] == good.messages
    result = analyze_pass_at_g({"q": [_row(good)] * 6 + [_row(partial)] * 2})
    assert result["frontier"][0]["pass_rate"] == 0.75
    assert result["frontier"][0]["answer_pass_rate"] == 1.0
    assert analyze_pass_at_g({"q": [_row(good)] * 7 + [_row(partial)]})["mastered_count"] == 1


def test_correct_legacy_record_without_citation_proof_needs_review() -> None:
    row = {"question": "Q", "gold_answer": "A", "gold_doc_ids": ["D"], "reward": {"em": 1.0, "r_ev": 1.0}}
    result = analyze_pass_at_g({"q": [row] * 8})
    assert result["needs_review"][0]["review_reason"] == "UNVERIFIED_CITATIONS"
    assert not result["mastered"] and not result["deadlocked"]


def test_two_action_baseline_keeps_answer_only_scoring(mini_env_client: InProcessClient) -> None:
    rec = _play(mini_env_client, "", search=False, baseline=True)
    assert rec.reward and rec.reward.total == 1.1 and rec.reward.em == 1.0
    assert rec.explain is None


def test_rft_never_truncates_away_verified_answer(
    mini_env_client: InProcessClient, mock_qwen_tokenizer: Any
) -> None:
    msgs = _play(mini_env_client, "D001,D002").messages
    tokens = _rft_training_tokens(mock_qwen_tokenizer, msgs, 10000)
    assert tokens is not None
    limit = len(tokens[0])
    assert _rft_training_tokens(mock_qwen_tokenizer, msgs, limit) == tokens
    assert _rft_training_tokens(mock_qwen_tokenizer, msgs, limit - 1) is None
