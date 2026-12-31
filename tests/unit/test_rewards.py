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
