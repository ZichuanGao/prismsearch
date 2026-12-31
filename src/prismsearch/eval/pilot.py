"""Resumable multi-turn evaluation harness for OpenAI-compatible API endpoints."""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from typing import Any

from prismsearch.config import EngineConfig, RewardConfig, resolve_path
from prismsearch.env.client import build_env_client
from prismsearch.rlvr.rollout import OpenAICompatiblePolicy, run_multi_turn_rollout
from prismsearch.utils.logging import get_logger
from prismsearch.utils.repro import (
    append_jsonl_atomic,
    load_completed_qids,
    seed_everything,
    write_run_manifest,
)

logger = get_logger(__name__)


def run_api_pilot(
    engine_cfg: EngineConfig,
    qa_path: str = "data/processed/dev_qa.jsonl",
    out_dir: str = "runs/eval_3act",
    num_questions: int = 100,
    max_turns: int = 5,
    temperature: float = 0.2,
    two_action_baseline: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate a remote or local OpenAI-compatible model with incremental JSONL checkpointing."""
    seed_everything(seed)
    out_root = resolve_path(out_dir)
    write_run_manifest(
        out_root,
        {
            "qa_path": qa_path,
            "num_questions": num_questions,
            "max_turns": max_turns,
            "temperature": temperature,
            "two_action_baseline": two_action_baseline,
            "engine": engine_cfg.model_dump(),
        },
        seed,
    )

    env_client = build_env_client(engine_cfg)
    policy = OpenAICompatiblePolicy(temperature=temperature)
    with resolve_path(qa_path).open("r", encoding="utf-8") as fh:
        qa_list = [json.loads(line) for line in fh][:num_questions]

    ckpt_jsonl = out_root / "records.jsonl"
    done_qids = load_completed_qids(ckpt_jsonl)
    logger.info(
        "Evaluation (%s, model=%s): %d/%d resumed",
        "2act-baseline" if two_action_baseline else "3act-prismsearch",
        policy.model,
        len(done_qids),
        len(qa_list),
    )

    try:
        for idx, item in enumerate(qa_list, 1):
            qid = str(item["id"])
            if qid in done_qids:
                continue
            rec = run_multi_turn_rollout(
                env_client=env_client,
                qa_item=item,
                policy_fn=policy,
                max_turns=max_turns,
                top_k=engine_cfg.top_k,
                summary_sents=engine_cfg.summary_sents,
                summary_words=engine_cfg.summary_words,
                enable_summary=engine_cfg.enable_summary,
                two_action_baseline=two_action_baseline,
                reward_cfg=RewardConfig(lambda_ev=0.0 if two_action_baseline else 0.30),
            )
            append_jsonl_atomic(
                ckpt_jsonl,
                {
                    "qid": rec.qid,
                    "question": rec.question,
                    "gold": rec.gold_answer,
                    "pred": rec.pred_answer,
                    "obs_total_chars": rec.obs_total_chars,
                    "turns": len(rec.steps),
                    "reward": dataclasses.asdict(rec.reward) if rec.reward else {},
                    "explain": rec.explain,
                },
            )
            if idx % 10 == 0 or idx == len(qa_list):
                logger.info("Progress: %d/%d", idx, len(qa_list))
    finally:
        policy.close()

    rows = [json.loads(line) for line in ckpt_jsonl.open("r", encoding="utf-8") if line.strip()]
    n = max(1, len(rows))
    causes: Counter[str] = Counter()
    for r in rows:
        if r.get("explain"):
            causes[r["explain"]["root_cause"]] += 1

    summary = {
        "mode": "2act-baseline" if two_action_baseline else "3act-prismsearch",
        "model": policy.model,
        "num_questions": len(rows),
        "em": round(sum(r["reward"]["em"] for r in rows) / n, 4),
        "f1": round(sum(r["reward"]["f1"] for r in rows) / n, 4),
        "avg_citation_reward": round(sum(r["reward"]["r_ev"] for r in rows) / n, 4),
        "avg_turns": round(sum(r["turns"] for r in rows) / n, 3),
        "avg_obs_chars": round(sum(r["obs_total_chars"] for r in rows) / n, 1),
        "failure_causes": dict(causes),
    }
    (out_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("Summary: %s", summary)
    return summary
