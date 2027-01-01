"""Concurrent, resumable multi-mode evaluation harness for OpenAI-compatible endpoints."""

from __future__ import annotations

import dataclasses
import json
import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Literal

from prismsearch.config import EngineConfig, RewardConfig, resolve_path
from prismsearch.env.client import SearchEnvClient, build_env_client
from prismsearch.rlvr.protocol import (
    SYSTEM_PROMPT_DIRECT_COT,
    SYSTEM_PROMPT_SINGLE_TURN_RAG,
    format_search_obs,
    parse_agent_turn,
)
from prismsearch.rlvr.rewards import compute_verifiable_reward
from prismsearch.rlvr.rollout import (
    OpenAICompatiblePolicy,
    RolloutRecord,
    build_search_step_record,
    compact_steps_for_log,
    run_multi_turn_rollout,
)
from prismsearch.utils.logging import get_logger
from prismsearch.utils.repro import (
    append_jsonl_atomic,
    load_completed_qids,
    manifest_fields,
    seed_everything,
    verify_or_write_run_manifest,
)

logger = get_logger(__name__)

EvalMode = Literal["3act", "2act", "single-rag", "direct-cot"]

_MODE_LABELS: dict[str, str] = {
    "3act": "3act-prismsearch",
    "2act": "2act-baseline",
    "single-rag": "single-turn-rag",
    "direct-cot": "direct-cot",
}


def _run_direct_cot_or_single_rag(
    eval_mode: Literal["single-rag", "direct-cot"],
    env_client: SearchEnvClient,
    qa_item: dict[str, Any],
    policy_fn: Callable[[list[dict[str, str]], int, dict[str, Any]], str],
    engine_cfg: EngineConfig,
    query_encoder: Callable[[str], list[float]] | None = None,
) -> RolloutRecord:
    """Execute zero-retrieval Direct-CoT or Single-Turn Hybrid/BM25 RAG baseline."""
    rec = RolloutRecord(
        qid=str(qa_item["id"]),
        question=qa_item["question"],
        gold_answer=qa_item["answer"],
        gold_doc_ids=list(qa_item["gold_doc_ids"]),
    )
    observed: set[str] = set()
    search_qs: list[str] = []

    if eval_mode == "direct-cot":
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_DIRECT_COT},
            {"role": "user", "content": f"Question: {qa_item['question']}"},
        ]
    else:
        q = str(qa_item["question"])
        mode = "hybrid" if query_encoder is not None else "bm25"
        qvec = query_encoder(q) if query_encoder is not None else []
        sr = env_client.search(
            q,
            mode,
            "",
            engine_cfg.top_k,
            engine_cfg.summary_sents,
            engine_cfg.summary_words,
            engine_cfg.enable_summary,
            qvec,
        )
        obs_text = format_search_obs(sr)
        rec.obs_total_chars = len(obs_text)
        for h in sr.hits:
            observed.add(h.doc_id)
        search_qs.append(q)
        rec.steps.append(build_search_step_record(q, mode, "", sr, qvec))
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_SINGLE_TURN_RAG},
            {"role": "user", "content": f"Question: {q}\n{obs_text}"},
        ]

    assistant_text = policy_fn(messages, 0, qa_item)
    messages.append({"role": "assistant", "content": assistant_text})
    rec.messages = messages
    act = parse_agent_turn(assistant_text)
    if not act.format_valid or act.kind != "answer":
        rec.format_valid = False
    else:
        rec.pred_answer = act.answer
        rec.citations = act.citations

    rec.observed_doc_ids = sorted(observed)
    lambda_ev = 0.30 if eval_mode == "single-rag" else 0.0
    rec.reward = compute_verifiable_reward(
        pred_answer=rec.pred_answer,
        gold_answer=rec.gold_answer,
        cited_doc_ids=rec.citations,
        observed_doc_ids=observed,
        gold_doc_ids=rec.gold_doc_ids,
        search_queries=search_qs,
        obs_total_chars=rec.obs_total_chars,
        format_valid=rec.format_valid,
        turns=len(rec.steps),
        lambda_ev=lambda_ev,
        lambda_cost=0.0,
    )
    return rec


def run_api_pilot(
    engine_cfg: EngineConfig,
    qa_path: str = "data/processed/dev_qa.jsonl",
    out_dir: str = "runs/eval_3act",
    num_questions: int = 100,
    max_turns: int = 6,
    temperature: float = 0.2,
    two_action_baseline: bool = False,
    eval_mode: EvalMode | None = None,
    concurrency: int = 4,
    seed: int = 42,
    overwrite: bool = False,
    policy_override: Any | None = None,
    env_override: SearchEnvClient | None = None,
) -> dict[str, Any]:
    """Evaluate an OpenAI-compatible model concurrently with thread-safe JSONL checkpointing."""
    seed_everything(seed)
    workers = max(1, concurrency)
    eff_mode: EvalMode = eval_mode if eval_mode is not None else ("2act" if two_action_baseline else "3act")
    is_two_act = eff_mode == "2act"
    mode_name = _MODE_LABELS[eff_mode]

    out_root = resolve_path(out_dir)
    resolved_qa = resolve_path(qa_path)
    owns_policy = policy_override is None
    policy = policy_override or OpenAICompatiblePolicy(temperature=temperature)
    policy_fp = _build_policy_fingerprint(policy)
    run_fp: dict[str, Any] = {
        "mode": mode_name,
        "two_action_baseline": bool(is_two_act),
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
        mode_name,
        getattr(policy, "model", policy_fp["type"]),
        workers,
        len(done_qids),
        len(qa_list),
        len(pending_items),
    )

    query_encoder = None
    if (
        pending_items
        and eff_mode in ("3act", "single-rag")
        and engine_cfg.embeddings_npy
        and resolve_path(engine_cfg.embeddings_npy).is_file()
    ):
        from prismsearch.data.embeddings import DenseQueryEncoder

        query_encoder = DenseQueryEncoder(model_name=engine_cfg.embed_model).encode

    write_lock = threading.Lock()
    reward_cfg = RewardConfig(lambda_ev=0.30 if eff_mode == "3act" else 0.0)

    def _eval_one(item: dict[str, Any]) -> None:
        if eff_mode in ("direct-cot", "single-rag"):
            rec = _run_direct_cot_or_single_rag(
                eval_mode="direct-cot" if eff_mode == "direct-cot" else "single-rag",
                env_client=env_client,
                qa_item=item,
                policy_fn=policy,
                engine_cfg=engine_cfg,
                query_encoder=query_encoder,
            )
        else:
            rec = run_multi_turn_rollout(
                env_client=env_client,
                qa_item=item,
                policy_fn=policy,
                max_turns=max_turns,
                top_k=engine_cfg.top_k,
                summary_sents=engine_cfg.summary_sents,
                summary_words=engine_cfg.summary_words,
                enable_summary=engine_cfg.enable_summary,
                two_action_baseline=is_two_act,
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
        "citations_valid_rate": round(
            sum(1.0 for r in rows if r["reward"].get("citations_valid") is True) / n, 4
        ),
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
