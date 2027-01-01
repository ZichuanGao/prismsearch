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
    manifest_fields,
    seed_everything,
    verify_or_write_run_manifest,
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
    overwrite: bool = False,
    policy_override: Any | None = None,
    env_override: SearchEnvClient | None = None,
) -> dict[str, Any]:
    """Evaluate an OpenAI-compatible model concurrently with thread-safe JSONL checkpointing."""
    seed_everything(seed)
    workers = max(1, concurrency)
    out_root = resolve_path(out_dir)
    resolved_qa = resolve_path(qa_path)
    owns_policy = policy_override is None
    policy = policy_override or OpenAICompatiblePolicy(temperature=temperature)
    policy_fp = _build_policy_fingerprint(policy)
    mode_name = "2act-baseline" if two_action_baseline else "3act-prismsearch"
    run_fp = {
        "mode": mode_name,
        "two_action_baseline": bool(two_action_baseline),
        "policy": policy_fp,
        "qa_path": str(resolved_qa),
        "max_turns": int(max_turns),
        "temperature": float(temperature),
        "engine": engine_cfg.model_dump(),
    }
    try:
        verify_or_write_run_manifest(
            out_root,
            {
                **run_fp,
                "num_questions": num_questions,
                "concurrency": workers,
            },
            seed,
            fingerprint=run_fp,
            checkpoint_files=("records.jsonl",),
            overwrite=overwrite,
        )
    except Exception:
        if owns_policy and hasattr(policy, "close"):
            policy.close()
        raise
    if overwrite:
        (out_root / "summary.json").unlink(missing_ok=True)

    owns_env = env_override is None
    env_client = env_override or build_env_client(engine_cfg)

    with resolve_path(qa_path).open("r", encoding="utf-8") as fh:
        qa_list = [json.loads(line) for line in fh][:num_questions]

    ckpt_jsonl = out_root / "records.jsonl"
    done_qids = load_completed_qids(ckpt_jsonl)
    pending_items = [item for item in qa_list if str(item["id"]) not in done_qids]
    logger.info(
        "Evaluation (%s, model=%s, concurrency=%d): %d/%d already done, %d pending",
        "2act-baseline" if two_action_baseline else "3act-prismsearch",
        getattr(policy, "model", policy_fp["type"]),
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
        usage = policy.usage_snapshot() if hasattr(policy, "usage_snapshot") else {}
        if owns_policy:
            policy.close()
        if owns_env:
            env_client.close()

    target_ids = [str(item["id"]) for item in qa_list]
    target_set = set(target_ids)
    by_qid: dict[str, dict[str, Any]] = {}
    if ckpt_jsonl.exists():
        with ckpt_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec_row = json.loads(line)
                    qid_str = str(rec_row.get("qid", ""))
                    if qid_str in target_set:
                        by_qid[qid_str] = rec_row
    rows = [by_qid[qid] for qid in target_ids if qid in by_qid]
    n = max(1, len(rows))
    causes: Counter[str] = Counter()
    for r in rows:
        if r.get("explain"):
            causes[r["explain"]["root_cause"]] += 1

    summary = {
        "mode": mode_name,
        "model": getattr(policy, "model", policy_fp["type"]),
        "num_questions": len(rows),
        "newly_evaluated": len(pending_items),
        "resumed_from_checkpoint": len(rows) - len(pending_items),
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


def _json_safe_value(val: Any, depth: int = 0) -> tuple[bool, Any]:
    if val is None or isinstance(val, (str, int, float, bool)):
        return True, val
    if depth >= 3:
        return False, None
    if isinstance(val, (list, tuple)):
        items = []
        for item in val:
            ok, conv = _json_safe_value(item, depth + 1)
            if not ok:
                return False, None
            items.append(conv)
        return True, items
    if isinstance(val, dict):
        mapped: dict[str, Any] = {}
        for k, item in sorted(val.items(), key=lambda kv: str(kv[0])):
            if not isinstance(k, str):
                return False, None
            ok, conv = _json_safe_value(item, depth + 1)
            if not ok:
                return False, None
            mapped[k] = conv
        return True, mapped
    return False, None


def _build_policy_fingerprint(policy: Any) -> dict[str, Any]:
    """Extract a JSON-safe identity fingerprint for OpenAICompatiblePolicy or custom test policies."""
    qualname = (
        getattr(policy, "__qualname__", None) or f"{type(policy).__module__}.{type(policy).__qualname__}"
    )
    fp: dict[str, Any] = {
        "type": str(qualname),
        "model": str(getattr(policy, "model", "")),
        "base_url": str(getattr(policy, "base_url", "")),
        "temperature": getattr(policy, "temperature", None),
    }
    if not isinstance(policy, OpenAICompatiblePolicy):
        skip = {
            "api_key",
            "prompt_tokens",
            "completion_tokens",
            "api_calls",
            "retries",
            "calls",
            "_lock",
            "_client",
            "_owns_client",
        }
        custom: dict[str, Any] = {}
        if hasattr(policy, "__dict__"):
            for k, v in sorted(vars(policy).items()):
                if k.startswith("__") or k in skip or k in fp:
                    continue
                ok, conv = _json_safe_value(v)
                if ok:
                    custom[k] = conv
        closure = getattr(policy, "__closure__", None)
        code = getattr(policy, "__code__", None)
        if closure and code:
            for name, cell in zip(code.co_freevars, closure, strict=False):
                try:
                    ok, conv = _json_safe_value(cell.cell_contents)
                except ValueError:
                    continue
                if ok:
                    custom[f"closure.{name}"] = conv
        if custom:
            fp["attrs"] = custom
    return manifest_fields(fp)
