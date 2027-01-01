"""Unit tests for 3-way deadlock unlock ablation, diversity SFT selection, and Direct-CoT/RAG eval."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from prismsearch.config import EngineConfig, WarmupSFTConfig, load_yaml_config
from prismsearch.env.client import InProcessClient
from prismsearch.eval.pilot import run_api_pilot
from prismsearch.evolution.pipeline import GENERIC_REFLECTION_HINT, run_deadlock_unlock_ablation
from prismsearch.rlvr.rollout import RolloutRecord, run_multi_turn_rollout
from prismsearch.rlvr.warmup import select_diverse_sft_samples, trajectory_diversity_bucket


def test_three_way_deadlock_unlock_ablation_measures_whitebox_gain(
    mini_env_client: InProcessClient,
) -> None:
    deadlocked = [
        {
            "qid": "q_e4",
            "question": "What office did the star of Kiss and Tell hold?",
            "gold_answer": "Chief of Protocol",
            "gold_doc_ids": ["D001", "D002"],
            "dominant_cause": "E4_COMPRESS_LOSS",
            "diagnostic_hint": "A snippet omitted bridge details. Search first, then read a relevant returned document.",
        },
        {
            "qid": "q_e2",
            "question": "2024年发布人工智能全球治理上海宣言的大会举办场馆位于上海哪个行政区？",
            "gold_answer": "浦东新区",
            "gold_doc_ids": ["ZH0001", "ZH0003"],
            "dominant_cause": "E2_FILTER_CUT",
            "diagnostic_hint": 'Your filter="year>=2025" eliminated a relevant document. Relax or remove the filter expression.',
        },
    ]

    def runner(items: list[dict[str, Any]], hints: list[str] | None) -> list[RolloutRecord]:
        out: list[RolloutRecord] = []
        for idx, qa in enumerate(items):
            hint = hints[idx] if hints else ""
            is_whitebox = ("Search first, then read" in hint) or ("Relax or remove" in hint)
            is_generic = hint == GENERIC_REFLECTION_HINT

            def pol(
                _m: list[dict[str, str]],
                turn: int,
                q: dict[str, Any],
                wb: bool = is_whitebox,
                gen: bool = is_generic,
            ) -> str:
                if q["id"] == "q_e4":
                    if wb:
                        if turn == 0:
                            return "<think>Find cast.</think><search>Kiss and Tell 1945</search>"
                        if turn == 1:
                            return "<think>Check diplomat.</think><search>Shirley Temple diplomat</search>"
                        return '<think>Confirmed.</think><answer cite="D001,D002">Chief of Protocol</answer>'
                    return "<think>Guess.</think><answer>Unknown</answer>"
                # q_e2 succeeds on whitebox and generic, fails on unhinted
                if wb or gen:
                    if turn == 0:
                        return '<think>Search event.</think><search filter="year>=2024">人工智能全球治理上海宣言</search>'
                    if turn == 1:
                        return "<think>Search venue.</think><search>上海世博中心 行政区</search>"
                    return '<think>Done.</think><answer cite="ZH0001,ZH0003">浦东新区</answer>'
                return '<think>Wrong filter.</think><answer cite="">静安区</answer>'

            out.append(run_multi_turn_rollout(mini_env_client, qa, pol, max_turns=4, diagnostic_hint=hint))
        return out

    report, cached_wb = run_deadlock_unlock_ablation(deadlocked, unlock_attempts=2, rollout_runner=runner)
    assert set(cached_wb.keys()) == {"q_e4", "q_e2"}
    assert report["conditions"]["no_hint_retry"]["grounded_unlock_rate"] == 0.0
    assert report["conditions"]["generic_reflection_hint"]["grounded_unlock_rate"] == 0.5
    assert report["conditions"]["whitebox_e1_e5_hint"]["grounded_unlock_rate"] == 1.0
    assert report["delta_whitebox_vs_no_hint"] == 1.0
    assert report["delta_whitebox_vs_generic"] == 0.5


def test_warmup_sft_config_and_diversity_prioritization() -> None:
    cfg = load_yaml_config("configs/warmup_sft.yaml", WarmupSFTConfig)
    assert cfg.model == "Qwen/Qwen2.5-3B-Instruct"
    assert (
        trajectory_diversity_bucket([{"action": "search", "mode": "bm25", "filter": ""}])
        == "lexical_multihop"
    )
    assert (
        trajectory_diversity_bucket(
            [{"action": "search", "mode": "hybrid", "filter": "year>=2024"}, {"action": "read"}]
        )
        == "read_plus_hybrid_or_filter"
    )
    pool = [
        {"qid": "1", "bucket": "lexical_multihop", "reward": 1.35},
        {"qid": "2", "bucket": "lexical_multihop", "reward": 1.30},
        {"qid": "3", "bucket": "read_plus_hybrid_or_filter", "reward": 1.15},
        {"qid": "4", "bucket": "read_multihop", "reward": 1.20},
    ]
    picked = select_diverse_sft_samples(pool, target_count=2, use_guided_diversity=True)
    assert [p["qid"] for p in picked] == ["3", "4"]


def test_pilot_direct_cot_and_single_turn_rag_modes(tmp_path: Path, mini_env_client: InProcessClient) -> None:
    qa_file = tmp_path / "mini_qa.jsonl"
    qa_file.write_text(
        '{"id": "q1", "question": "Shirley Temple Chief of Protocol?", "answer": "Chief of Protocol", "gold_doc_ids": ["D002"]}\n',
        encoding="utf-8",
    )
    ecfg = EngineConfig()

    def cot_policy(_msgs: list[dict[str, str]], _t: int, _qa: dict[str, Any]) -> str:
        return "<think>Recall from memory.</think><answer>Chief of Protocol</answer>"

    cot_sum = run_api_pilot(
        ecfg,
        qa_path=str(qa_file),
        out_dir=str(tmp_path / "cot"),
        num_questions=1,
        eval_mode="direct-cot",
        policy_override=cot_policy,
        env_override=mini_env_client,
    )
    assert cot_sum["mode"] == "direct-cot" and cot_sum["em"] == 1.0 and cot_sum["avg_turns"] == 0.0

    def rag_policy(msgs: list[dict[str, str]], _t: int, _qa: dict[str, Any]) -> str:
        assert "<obs" in msgs[-1]["content"]
        return '<think>Read passage D002.</think><answer cite="D002">Chief of Protocol</answer>'

    rag_sum = run_api_pilot(
        ecfg,
        qa_path=str(qa_file),
        out_dir=str(tmp_path / "rag"),
        num_questions=1,
        eval_mode="single-rag",
        policy_override=rag_policy,
        env_override=mini_env_client,
    )
    assert rag_sum["mode"] == "single-turn-rag"
    assert rag_sum["em"] == 1.0 and rag_sum["citations_valid_rate"] == 1.0 and rag_sum["avg_turns"] == 1.0
