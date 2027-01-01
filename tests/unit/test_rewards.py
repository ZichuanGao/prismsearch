"""Unit tests for verifiable reward gating and anti-hacking invariants."""

from __future__ import annotations

import pytest

from prismsearch.rlvr.rewards import compute_em_f1, compute_verifiable_reward


def test_reward_gating_invariants() -> None:
    gold_ids = ["D001", "D002"]
    obs = {"D001", "D002", "D099"}

    r_ideal = compute_verifiable_reward(
        pred_answer="Chief of Protocol",
        gold_answer="Chief of Protocol",
        cited_doc_ids=gold_ids,
        observed_doc_ids=obs,
        gold_doc_ids=gold_ids,
        search_queries=["Kiss and Tell", "Shirley Temple"],
        obs_total_chars=1200,
        format_valid=True,
        turns=2,
    )
    assert r_ideal.total == pytest.approx(1.40, abs=1e-4)

    r_no_cite = compute_verifiable_reward(
        pred_answer="Chief of Protocol",
        gold_answer="Chief of Protocol",
        cited_doc_ids=[],
        observed_doc_ids=set(),
        gold_doc_ids=gold_ids,
        search_queries=[],
        obs_total_chars=0,
        format_valid=True,
        turns=0,
    )
    r_unobserved = compute_verifiable_reward(
        pred_answer="Chief of Protocol",
        gold_answer="Chief of Protocol",
        cited_doc_ids=gold_ids,
        observed_doc_ids=set(),
        gold_doc_ids=gold_ids,
        search_queries=[],
        obs_total_chars=0,
        format_valid=True,
        turns=0,
    )
    assert r_ideal.total > r_no_cite.total
    assert r_unobserved.r_ev == 0.0

    stuffed_obs = set(gold_ids + [f"D90{i}" for i in range(8)])
    r_stuffed = compute_verifiable_reward(
        pred_answer="Chief of Protocol",
        gold_answer="Chief of Protocol",
        cited_doc_ids=sorted(stuffed_obs),
        observed_doc_ids=stuffed_obs,
        gold_doc_ids=gold_ids,
        search_queries=["q1", "q2"],
        obs_total_chars=1200,
        format_valid=True,
        turns=2,
    )
    assert r_ideal.total - r_stuffed.total >= 0.19

    r_disjoint = compute_verifiable_reward(
        pred_answer="Mayor Boston",
        gold_answer="Chief of Protocol",
        cited_doc_ids=gold_ids,
        observed_doc_ids=obs,
        gold_doc_ids=gold_ids,
        search_queries=["q1", "q2"],
        obs_total_chars=1200,
        format_valid=True,
        turns=2,
    )
    r_stopword = compute_verifiable_reward(
        pred_answer="Secretary of State",
        gold_answer="Chief of Protocol",
        cited_doc_ids=gold_ids,
        observed_doc_ids=obs,
        gold_doc_ids=gold_ids,
        search_queries=["q1", "q2"],
        obs_total_chars=1200,
        format_valid=True,
        turns=2,
    )
    assert r_disjoint.total < 0.20
    assert r_stopword.total < 0.36
    assert r_stopword.total < r_no_cite.total - 0.70

    r_bad = compute_verifiable_reward(
        pred_answer="Chief of Protocol",
        gold_answer="Chief of Protocol",
        cited_doc_ids=gold_ids,
        observed_doc_ids=obs,
        gold_doc_ids=gold_ids,
        search_queries=["q1"],
        obs_total_chars=400,
        format_valid=False,
        turns=1,
    )
    assert r_bad.total < 0.0


def test_cjk_normalization_redundancy_and_baseline_mode() -> None:
    assert compute_em_f1("浦东新区。", "浦东新区") == (1.0, 1.0)
    assert compute_em_f1("《大莲花》", "大莲花") == (1.0, 1.0)

    r_dup = compute_verifiable_reward(
        pred_answer="Chief of Protocol",
        gold_answer="Chief of Protocol",
        cited_doc_ids=["D001"],
        observed_doc_ids={"D001"},
        gold_doc_ids=["D001"],
        search_queries=[
            "Shirley Temple Corliss Archer Kiss Tell film 1945",
            "Shirley Temple Corliss Archer Kiss Tell film",
        ],
        read_doc_ids=["D001", "D001"],
        obs_total_chars=800,
        format_valid=True,
        turns=3,
    )
    assert r_dup.duplicate_queries == 2
    assert r_dup.c_budget > 0.5

    r_base = compute_verifiable_reward(
        pred_answer="Chief of Protocol",
        gold_answer="Chief of Protocol",
        cited_doc_ids=[],
        observed_doc_ids={"D001"},
        gold_doc_ids=["D001"],
        search_queries=["q1"],
        obs_total_chars=400,
        format_valid=True,
        turns=1,
        lambda_ev=0.0,
    )
    assert r_base.r_ev == 0.0
    assert r_base.total == pytest.approx(1.10, abs=1e-4)


def test_fabricated_unseen_and_duplicate_citations_are_penalized() -> None:
    obs = {"D001", "D002"}
    gold = ["D001"]

    r_clean = compute_verifiable_reward(
        pred_answer="Paris",
        gold_answer="Paris",
        cited_doc_ids=["D001"],
        observed_doc_ids=obs,
        gold_doc_ids=gold,
        search_queries=["capital France"],
        obs_total_chars=300,
        format_valid=True,
        turns=2,
    )
    r_wrong_seen = compute_verifiable_reward(
        pred_answer="Paris",
        gold_answer="Paris",
        cited_doc_ids=["D001", "D002"],
        observed_doc_ids=obs,
        gold_doc_ids=gold,
        search_queries=["capital France"],
        obs_total_chars=300,
        format_valid=True,
        turns=2,
    )
    r_fabricated = compute_verifiable_reward(
        pred_answer="Paris",
        gold_answer="Paris",
        cited_doc_ids=["D001", "FAKE_999"],
        observed_doc_ids=obs,
        gold_doc_ids=gold,
        search_queries=["capital France"],
        obs_total_chars=300,
        format_valid=True,
        turns=2,
    )
    r_duplicate_cite = compute_verifiable_reward(
        pred_answer="Paris",
        gold_answer="Paris",
        cited_doc_ids=["D001", "D001"],
        observed_doc_ids=obs,
        gold_doc_ids=gold,
        search_queries=["capital France"],
        obs_total_chars=300,
        format_valid=True,
        turns=2,
    )

    assert r_clean.unobserved_citations == 0
    assert r_fabricated.unobserved_citations == 1
    assert r_fabricated.r_ev < r_clean.r_ev
    assert r_duplicate_cite.r_ev < r_clean.r_ev
    assert r_clean.total > r_wrong_seen.total > r_fabricated.total


def test_rft_selection_rejects_trajectories_with_unobserved_citations() -> None:
    from prismsearch.evolution.pipeline import select_rft_unlocked_sample
    from prismsearch.rlvr.rollout import RolloutRecord

    def _make_record(cites: list[str], obs: set[str]) -> RolloutRecord:
        rew = compute_verifiable_reward(
            pred_answer="Paris",
            gold_answer="Paris",
            cited_doc_ids=cites,
            observed_doc_ids=obs,
            gold_doc_ids=["D001"],
            search_queries=["France capital"],
            obs_total_chars=200,
            format_valid=True,
            turns=2,
        )
        return RolloutRecord(
            qid="q1",
            question="Capital of France?",
            gold_answer="Paris",
            gold_doc_ids=["D001"],
            pred_answer="Paris",
            citations=cites,
            observed_doc_ids=sorted(obs),
            steps=[{"action": "search", "query": "France capital", "returned_doc_ids": sorted(obs)}],
            messages=[
                {"role": "user", "content": "Question: Capital of France?"},
                {"role": "assistant", "content": "<think>Check.</think><search>France capital</search>"},
                {
                    "role": "user",
                    "content": "<tool_response>\n<obs>\n[1] D001 | Paris: France\n</obs>\n</tool_response>",
                },
                {
                    "role": "assistant",
                    "content": f'<think>Found it.</think><answer cite="{",".join(cites)}">Paris</answer>',
                },
            ],
            format_valid=True,
            reward=rew,
        )

    halluc_only = _make_record(["D001", "GHOST_9"], {"D001"})
    sample_none, _ = select_rft_unlocked_sample([halluc_only], "E1_QUERY_MISS")
    assert sample_none is None

    grounded = _make_record(["D001"], {"D001"})
    sample_ok, leaks = select_rft_unlocked_sample([halluc_only, grounded], "E1_QUERY_MISS")
    assert leaks == 0
    assert sample_ok is not None and sample_ok["reward"] == grounded.reward.total  # type: ignore[union-attr]
