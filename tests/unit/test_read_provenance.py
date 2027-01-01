"""A read must be justified by a search in the same conversation."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from prismsearch.env.client import InProcessClient
from prismsearch.evolution.pipeline import select_rft_unlocked_sample
from prismsearch.rlvr.grpo import run_batched_group_rollouts
from prismsearch.rlvr.modeling import run_remote_api_group_rollouts
from prismsearch.rlvr.protocol import parse_agent_turn
from prismsearch.rlvr.rollout import run_multi_turn_rollout

QA = {
    "id": "temple",
    "question": "What diplomatic post did Shirley Temple hold?",
    "answer": "Chief of Protocol",
    "gold_doc_ids": ["D002"],
}
SEARCH = "<think>Check the diplomat.</think><search>diplomat</search>"
OTHER = "<think>Check the film.</think><search>comedy</search>"
READ = '<think>Inspect the post.</think><read doc_id="D002">post</read>'
ANSWER = '<think>Found it.</think><answer cite="D002">Chief of Protocol</answer>'
OLD_HINT = 'Retrieved document D002 appeared in Top-5. Call <read doc_id="D002">.'


@pytest.mark.parametrize("prefix", [[], [OTHER]])
def test_unseen_read_is_never_dispatched(mini_env_client: InProcessClient, prefix: list[str]) -> None:
    with patch.object(mini_env_client, "read_doc") as read:
        rec = run_multi_turn_rollout(
            mini_env_client, QA, Mock(side_effect=[*prefix, READ, ANSWER]), diagnostic_hint=OLD_HINT
        )
    read.assert_not_called()
    assert "D002" not in rec.messages[1]["content"]
    assert not rec.format_valid and not rec.pred_answer
    assert rec.reward and rec.reward.total < 0
    assert "D002" not in rec.observed_doc_ids


def test_read_survives_later_search_but_needs_visible_provenance_for_rft(
    mini_env_client: InProcessClient,
) -> None:
    rec = run_multi_turn_rollout(
        mini_env_client, QA, Mock(side_effect=[SEARCH, OTHER, READ, ANSWER]), diagnostic_hint=OLD_HINT
    )
    assert rec.format_valid and rec.reward and rec.reward.r_ev == 1.0
    assert [step["action"] for step in rec.steps] == ["search", "search", "read"]
    assert select_rft_unlocked_sample([rec], "E4_COMPRESS_LOSS")[0] is not None

    # An old record can carry perfect scores even when only the removed hint supplied the ID.
    rec.messages[3]["content"] = "<tool_response>Empty</tool_response>"
    assert select_rft_unlocked_sample([rec], "E4_COMPRESS_LOSS")[0] is None
    rec.messages = rec.messages[:2] + rec.messages[6:]
    rec.steps = rec.steps[2:]
    assert select_rft_unlocked_sample([rec], "E4_COMPRESS_LOSS")[0] is None


def test_batched_read_permissions_are_per_trajectory(mini_env_client: InProcessClient) -> None:
    # Two rollouts of the same question see different documents. Only the first can read D002.
    tokenizer = Mock(padding_side="right", pad_token_id=0)
    tokenizer.return_value.to.return_value = {"input_ids": SimpleNamespace(shape=(2, 1))}
    tokenizer.decode.side_effect = [SEARCH, OTHER, READ, READ, ANSWER]
    model = Mock()
    model.generate.return_value = [[], []]
    with (
        patch.dict("sys.modules", torch=SimpleNamespace(no_grad=nullcontext)),
        patch.object(mini_env_client, "read_doc", wraps=mini_env_client.read_doc) as read,
    ):
        ok, rejected = run_batched_group_rollouts(
            mini_env_client, model, tokenizer, [QA, QA], diagnostic_hints=[OLD_HINT, OLD_HINT]
        )
    read.assert_called_once_with("D002", "post", max_words=120)
    assert ok.format_valid and ok.reward and ok.reward.r_ev == 1.0
    assert not rejected.format_valid and rejected.observed_doc_ids == ["D001"]
    assert "D002" not in rejected.messages[1]["content"]


def test_rft_rechecks_visible_citations_even_without_a_read(mini_env_client: InProcessClient) -> None:
    rec = run_multi_turn_rollout(mini_env_client, QA, Mock(side_effect=[SEARCH, ANSWER]))
    assert select_rft_unlocked_sample([rec], "E1_QUERY_MISS")[0] is not None
    rec.messages[-1]["content"] = ANSWER.replace("D002", "unknown")
    assert select_rft_unlocked_sample([rec], "E1_QUERY_MISS")[0] is None
    rec.messages[-1]["content"] = ANSWER
    rec.messages[3]["content"] = "<tool_response>Empty</tool_response>"
    assert select_rft_unlocked_sample([rec], "E1_QUERY_MISS")[0] is None
    rec.messages = rec.messages[:2] + rec.messages[-1:]
    rec.steps = []
    assert select_rft_unlocked_sample([rec], "E1_QUERY_MISS")[0] is None


def test_reject_ambiguous_document_ids() -> None:
    assert not parse_agent_turn(READ.replace("doc_id=", 'DOC_ID="unknown" doc_id=')).format_valid
    assert not parse_agent_turn(ANSWER.replace("cite=", 'cite="ghost" cite=')).format_valid


def test_remote_policy_cannot_read_from_hint(mini_env_client: InProcessClient) -> None:
    with (
        patch("prismsearch.rlvr.modeling.OpenAICompatiblePolicy") as policy,
        patch.object(mini_env_client, "read_doc") as read,
    ):
        policy.return_value.side_effect = [READ, ANSWER]
        (rec,) = run_remote_api_group_rollouts(
            mini_env_client, "http://mock.local", "unused", "mock", [QA], diagnostic_hints=[OLD_HINT]
        )
    read.assert_not_called()
    assert not rec.format_valid and rec.observed_doc_ids == []


def test_answer_compression_hint_does_not_give_away_doc_id(mini_env_client: InProcessClient) -> None:
    step = {
        "action": "search",
        "query": "diplomat",
        "returned_doc_ids": ["D002"],
        "returned_snippets": ["Shirley Temple was an American actress."],
    }
    result = mini_env_client.explain_trajectory([step], ["D002"], "Chief of Protocol")
    assert result.root_cause == "E4_COMPRESS_LOSS"
    assert "D002" not in result.diagnostic_hint and "Search first" in result.diagnostic_hint
