"""Concurrent, resumable multi-turn evaluation harness for OpenAI-compatible endpoints."""

from __future__ import annotations

import dataclasses
import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from prismsearch.config import EngineConfig, RewardConfig, resolve_path
from prismsearch.env.client import SearchEnvClient, build_env_client
from prismsearch.rlvr.rollout import OpenAICompatiblePolicy, compact_steps_for_log, run_multi_turn_rollout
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
    concurrency: int = 4,
    seed: int = 42,
    policy_override: OpenAICompatiblePolicy | None = None,
    env_override: SearchEnvClient | None = None,
) -> dict[str, Any]:
    """Evaluate an OpenAI-compatible model concurrently with thread-safe JSONL checkpointing."""
    seed_everything(seed)
    workers = max(1, concurrency)
    out_root = resolve_path(out_dir)
    write_run_manifest(
        out_root,
        {
            "qa_path": qa_path,
            "num_questions": num_questions,
            "max_turns": max_turns,
            "temperature": temperature,
            "two_action_baseline": two_action_baseline,
            "concurrency": workers,
            "engine": engine_cfg.model_dump(),
        },
        seed,
    )

    owns_env = env_override is None
    env_client = env_override or build_env_client(engine_cfg)
    owns_policy = policy_override is None
    policy = policy_override or OpenAICompatiblePolicy(temperature=temperature)

    with resolve_path(qa_path).open("r", encoding="utf-8") as fh:
        qa_list = [json.loads(line) for line in fh][:num_questions]

    ckpt_jsonl = out_root / "records.jsonl"
    done_qids = load_completed_qids(ckpt_jsonl)
    pending_items = [item for item in qa_list if str(item["id"]) not in done_qids]
    logger.info(
        "Evaluation (%s, model=%s, concurrency=%d): %d/%d already done, %d pending",
        "2act-baseline" if two_action_baseline else "3act-prismsearch",
        policy.model,
        workers,
        len(done_qids),
        len(qa_list),
        len(pending_items),
    )

    query_encoder = None
    if (
        pending_items
        and not two_action_baseline
        and engine_cfg.embeddings_npy
        and resolve_path(engine_cfg.embeddings_npy).is_file()
    ):
        from prismsearch.data.embeddings import DenseQueryEncoder

        query_encoder = DenseQueryEncoder(model_name=engine_cfg.embed_model).encode

    write_lock = threading.Lock()
    reward_cfg = RewardConfig(lambda_ev=0.0 if two_action_baseline else 0.30)

    def _eval_one(item: dict[str, Any]) -> None:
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
            reward_cfg=reward_cfg,
            query_encoder=query_encoder,
        )
        row = {
            "qid": rec.qid,
            "question": rec.question,
            "gold": rec.gold_answer,
            "pred": rec.pred_answer,
            "obs_total_chars": rec.obs_total_chars,
            "turns": len(rec.steps),
            "steps": compact_steps_for_log(rec.steps),
            "reward": dataclasses.asdict(rec.reward) if rec.reward else {},
            "explain": rec.explain,
        }
        with write_lock:
            append_jsonl_atomic(ckpt_jsonl, row)

    try:
        if pending_items:
            completed_now = 0
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_eval_one, item) for item in pending_items]
                for fut in as_completed(futures):
                    fut.result()
                    completed_now += 1
                    if completed_now % 10 == 0 or completed_now == len(pending_items):
                        logger.info("Progress: %d/%d pending completed", completed_now, len(pending_items))
    finally:
        usage = policy.usage_snapshot()
        if owns_policy:
            policy.close()
        if owns_env:
            env_client.close()

    rows = (
        [json.loads(line) for line in ckpt_jsonl.open("r", encoding="utf-8") if line.strip()]
        if ckpt_jsonl.exists()
        else []
    )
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
        "token_usage": usage,
    }
    (out_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("Summary: %s", summary)
    return summary
