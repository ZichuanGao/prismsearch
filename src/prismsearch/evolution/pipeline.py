"""Attribution-driven self-evolution pipeline (Pass@G -> unlock ablation -> masked RFT -> curriculum)."""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from collections.abc import Callable
from typing import Any

from prismsearch.config import SelfEvolutionConfig, resolve_path
from prismsearch.env.client import SearchEnvClient, build_env_client
from prismsearch.evolution.curriculum import (
    analyze_pass_at_g,
    export_active_curriculum,
    strip_diagnostic_hint_for_rft,
)
from prismsearch.rlvr.grpo import run_batched_group_rollouts
from prismsearch.rlvr.masking import build_masked_trajectory_tensors
from prismsearch.rlvr.modeling import (
    VLLMLoraSyncManager,
    load_causal_lm_and_tokenizer,
    run_remote_api_group_rollouts,
)
from prismsearch.rlvr.objectives import compute_token_logprobs
from prismsearch.rlvr.rewards import has_complete_citations
from prismsearch.rlvr.rollout import RolloutRecord, compact_steps_for_log
from prismsearch.utils.logging import get_logger
from prismsearch.utils.repro import (
    append_jsonl_atomic,
    load_completed_qids,
    seed_everything,
    verify_or_write_run_manifest,
)

logger = get_logger(__name__)

GENERIC_REFLECTION_HINT = (
    "Previous search attempts missed complete supporting evidence. "
    "Reformulate your search keywords into concise entity hops, inspect relevant hits, "
    "and cite each supporting document once."
)


def summarize_unlock_condition(
    condition_name: str,
    deadlocked_subset: list[dict[str, Any]],
    grouped_recs: list[list[RolloutRecord]],
) -> dict[str, Any]:
    """Aggregate grounded unlock rate, answer-only EM@K, CoT leaks, and per-cause breakdown."""
    total = len(deadlocked_subset)
    grounded_unlocked = 0
    answer_em_unlocked = 0
    cot_leaks_total = 0
    by_cause_total: Counter[str] = Counter()
    by_cause_unlocked: Counter[str] = Counter()

    for item, recs in zip(deadlocked_subset, grouped_recs, strict=True):
        cause = str(item.get("dominant_cause", "UNKNOWN"))
        by_cause_total[cause] += 1
        if any(r.reward is not None and r.reward.em >= 1.0 for r in recs):
            answer_em_unlocked += 1
        sample, leaks = select_rft_unlocked_sample(recs, cause)
        cot_leaks_total += leaks
        if sample is not None:
            grounded_unlocked += 1
            by_cause_unlocked[cause] += 1

    per_cause = {
        c: {
            "deadlocked": by_cause_total[c],
            "unlocked": by_cause_unlocked[c],
            "unlock_rate": round(by_cause_unlocked[c] / max(1, by_cause_total[c]), 4),
        }
        for c in sorted(by_cause_total)
    }
    return {
        "condition": condition_name,
        "evaluated_deadlocked": total,
        "grounded_unlocked": grounded_unlocked,
        "grounded_unlock_rate": round(grounded_unlocked / max(1, total), 4),
        "answer_only_unlocked": answer_em_unlocked,
        "answer_only_unlock_rate": round(answer_em_unlocked / max(1, total), 4),
        "cot_leak_rejected": cot_leaks_total,
        "by_cause": per_cause,
    }


def run_deadlock_unlock_ablation(
    deadlocked_items: list[dict[str, Any]],
    unlock_attempts: int,
    rollout_runner: Callable[[list[dict[str, Any]], list[str] | None], list[RolloutRecord]],
    max_deadlocked: int = 100,
) -> tuple[dict[str, Any], dict[str, list[RolloutRecord]]]:
    """Compare unhinted retry, generic reflection hint, and E1-E5 white-box attribution hint.

    Returns `(ablation_report, cached_whitebox_rollouts_by_qid)` so Stage 3 reuses white-box
    rollouts without paying duplicate generation cost.
    """
    subset = deadlocked_items[:max_deadlocked]
    if not subset:
        return {
            "evaluated_deadlocked": 0,
            "unlock_attempts": unlock_attempts,
            "conditions": {},
        }, {}

    qa_objs = [
        {
            "id": d["qid"],
            "question": d["question"],
            "answer": d["gold_answer"],
            "gold_doc_ids": d["gold_doc_ids"],
        }
        for d in subset
    ]
    expanded_qas = [qa for qa in qa_objs for _ in range(unlock_attempts)]

    def _group(flat: list[RolloutRecord]) -> list[list[RolloutRecord]]:
        return [flat[i * unlock_attempts : (i + 1) * unlock_attempts] for i in range(len(subset))]

    no_hint_flat = rollout_runner(expanded_qas, [""] * len(expanded_qas))
    generic_flat = rollout_runner(expanded_qas, [GENERIC_REFLECTION_HINT] * len(expanded_qas))
    whitebox_hints = [str(d.get("diagnostic_hint", "")) for d in subset for _ in range(unlock_attempts)]
    whitebox_flat = rollout_runner(expanded_qas, whitebox_hints)

    no_hint_grouped = _group(no_hint_flat)
    generic_grouped = _group(generic_flat)
    whitebox_grouped = _group(whitebox_flat)

    cached_wb = {str(d["qid"]): recs for d, recs in zip(subset, whitebox_grouped, strict=True)}
    cond_no = summarize_unlock_condition("no_hint_retry", subset, no_hint_grouped)
    cond_gen = summarize_unlock_condition("generic_reflection_hint", subset, generic_grouped)
    cond_wb = summarize_unlock_condition("whitebox_e1_e5_hint", subset, whitebox_grouped)

    report = {
        "evaluated_deadlocked": len(subset),
        "unlock_attempts": unlock_attempts,
        "conditions": {
            "no_hint_retry": cond_no,
            "generic_reflection_hint": cond_gen,
            "whitebox_e1_e5_hint": cond_wb,
        },
        "delta_whitebox_vs_no_hint": round(
            cond_wb["grounded_unlock_rate"] - cond_no["grounded_unlock_rate"], 4
        ),
        "delta_whitebox_vs_generic": round(
            cond_wb["grounded_unlock_rate"] - cond_gen["grounded_unlock_rate"], 4
        ),
    }
    return report, cached_wb


def run_self_evolution(cfg: SelfEvolutionConfig) -> None:
    """Run Pass@G diagnosis, controlled unlock ablation, self-unlock RFT SFT, and curriculum export."""
    import torch
    from peft import PeftModel

    seed_everything(cfg.seed)
    out_dir = resolve_path(cfg.output_dir)
    evo_fp = {
        "model": cfg.model,
        "base_lora": cfg.base_lora,
        "train_qa": str(resolve_path(cfg.train_qa)),
        "group_size": cfg.group_size,
        "max_turns": cfg.max_turns,
        "reward": cfg.reward.model_dump(),
        "engine": cfg.engine.model_dump(),
    }
    verify_or_write_run_manifest(
        out_dir,
        cfg.model_dump(),
        cfg.seed,
        fingerprint=evo_fp,
        checkpoint_files=("stage1_rollouts.jsonl",),
    )

    with resolve_path(cfg.train_qa).open("r", encoding="utf-8") as fh:
        qa_list = [json.loads(line) for line in fh][: cfg.max_samples]

    base_model, tokenizer = load_causal_lm_and_tokenizer(cfg.model, cfg.attn_implementation)
    base_lora_path = resolve_path(cfg.base_lora)
    model = PeftModel.from_pretrained(base_model, str(base_lora_path), is_trainable=True)

    lora_sync: VLLMLoraSyncManager | None = None
    active_rollout_model = cfg.model
    if cfg.rollout_api_base and cfg.rollout_lora_sync:
        lora_sync = VLLMLoraSyncManager(
            api_base=cfg.rollout_api_base,
            api_key=cfg.rollout_api_key,
            sync_root=out_dir / "_vllm_live_lora",
        )
        active_rollout_model = lora_sync.sync_from_dir(base_lora_path, "prism_evolve_base")

    def _dispatch_rollouts(
        env_client: SearchEnvClient,
        query_encoder: Any | None,
        items: list[dict[str, Any]],
        turns: int,
        temp: float,
        hints: list[str] | None = None,
    ) -> list[RolloutRecord]:
        if cfg.rollout_api_base:
            return run_remote_api_group_rollouts(
                env_client=env_client,
                api_base=cfg.rollout_api_base,
                api_key=cfg.rollout_api_key,
                model_name=active_rollout_model,
                qa_items=items,
                max_turns=turns,
                top_k=cfg.engine.top_k,
                summary_sents=cfg.engine.summary_sents,
                summary_words=cfg.engine.summary_words,
                enable_summary=cfg.engine.enable_summary,
                temperature=temp,
                max_new_tokens=cfg.max_new_tokens,
                two_action_baseline=False,
                diagnostic_hints=hints,
                query_encoder=query_encoder,
                reward_cfg=cfg.reward,
                concurrency=cfg.rollout_concurrency,
            )
        chunk = max(1, cfg.rollout_batch_prompts * cfg.group_size)
        out_recs: list[RolloutRecord] = []
        for s0 in range(0, len(items), chunk):
            sub_q = items[s0 : s0 + chunk]
            sub_h = hints[s0 : s0 + chunk] if hints is not None else None
            out_recs.extend(
                run_batched_group_rollouts(
                    env_client=env_client,
                    model=model,
                    tokenizer=tokenizer,
                    qa_items=sub_q,
                    max_turns=turns,
                    top_k=cfg.engine.top_k,
                    summary_sents=cfg.engine.summary_sents,
                    summary_words=cfg.engine.summary_words,
                    enable_summary=cfg.engine.enable_summary,
                    temperature=temp,
                    max_new_tokens=cfg.max_new_tokens,
                    two_action_baseline=False,
                    diagnostic_hints=sub_h,
                    query_encoder=query_encoder,
                    reward_cfg=cfg.reward,
                )
            )
        return out_recs

    try:
        with build_env_client(cfg.engine) as env_client:
            query_encoder = None
            if cfg.engine.embeddings_npy and resolve_path(cfg.engine.embeddings_npy).exists():
                from prismsearch.data.embeddings import DenseQueryEncoder

                query_encoder = DenseQueryEncoder(model_name=cfg.engine.embed_model)

            diag_ckpt = out_dir / "stage1_rollouts.jsonl"
            done_qids = load_completed_qids(diag_ckpt)
            pending_qas = [qa for qa in qa_list if str(qa["id"]) not in done_qids]
            logger.info(
                "Stage 1: Pass@%d diagnosis (%d/%d resumed, %d pending)",
                cfg.group_size,
                len(done_qids),
                len(qa_list),
                len(pending_qas),
            )

            batch_p = max(1, cfg.rollout_batch_prompts)
            for b_start in range(0, len(pending_qas), batch_p):
                q_chunk = pending_qas[b_start : b_start + batch_p]
                expanded = [qa for qa in q_chunk for _ in range(cfg.group_size)]
                flat_recs = _dispatch_rollouts(
                    env_client, query_encoder, expanded, turns=cfg.max_turns, temp=0.8
                )
                for q_i, qa in enumerate(q_chunk):
                    qid = str(qa["id"])
                    recs = flat_recs[q_i * cfg.group_size : (q_i + 1) * cfg.group_size]
                    append_jsonl_atomic(
                        diag_ckpt,
                        {
                            "qid": qid,
                            "records": [
                                {
                                    "qid": r.qid,
                                    "question": r.question,
                                    "gold_answer": r.gold_answer,
                                    "gold_doc_ids": r.gold_doc_ids,
                                    "pred_answer": r.pred_answer,
                                    "citations": r.citations,
                                    "observed_doc_ids": r.observed_doc_ids,
                                    "format_valid": r.format_valid,
                                    "steps": compact_steps_for_log(r.steps),
                                    "reward": dataclasses.asdict(r.reward) if r.reward else {},
                                    "explain": r.explain,
                                }
                                for r in recs
                            ],
                        },
                    )
                done_now = min(len(pending_qas), b_start + batch_p)
                if done_now % 20 == 0 or done_now == len(pending_qas):
                    logger.info("Stage 1 progress: %d/%d pending completed", done_now, len(pending_qas))

            grouped: dict[str, list[dict[str, Any]]] = {}
            with diag_ckpt.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        row = json.loads(line)
                        grouped[row["qid"]] = row["records"]

            analysis = analyze_pass_at_g(grouped)
            (out_dir / "pass_at_g_analysis.json").write_text(
                json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            logger.info(
                "Stage 2: mastered=%d frontier=%d deadlocked=%d needs_review=%d | causes=%s",
                analysis["mastered_count"],
                analysis["frontier_count"],
                analysis["deadlocked_count"],
                analysis["needs_review_count"],
                analysis["failure_root_causes"],
            )

            cached_wb_rollouts: dict[str, list[RolloutRecord]] = {}
            if cfg.run_unlock_ablation and analysis["deadlocked"]:
                ablation_report, cached_wb_rollouts = run_deadlock_unlock_ablation(
                    deadlocked_items=analysis["deadlocked"],
                    unlock_attempts=cfg.unlock_attempts,
                    rollout_runner=lambda items, hints: _dispatch_rollouts(
                        env_client,
                        query_encoder,
                        items,
                        turns=cfg.max_turns + 1,
                        temp=0.7,
                        hints=hints,
                    ),
                    max_deadlocked=cfg.ablation_max_deadlocked,
                )
                (out_dir / "unlock_ablation.json").write_text(
                    json.dumps(ablation_report, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                logger.info("Stage 2.5 unlock ablation: %s", ablation_report)

            rft_path = out_dir / "rft_unlocked_trajectories.jsonl"
            rft_path.unlink(missing_ok=True)
            unlocked_samples: list[tuple[list[int], list[int]]] = []
            cot_leak_rejected = 0

            remaining_deadlocked = [
                d for d in analysis["deadlocked"] if str(d["qid"]) not in cached_wb_rollouts
            ]
            for b_start in range(0, len(remaining_deadlocked), batch_p):
                d_chunk = remaining_deadlocked[b_start : b_start + batch_p]
                exp_qas = [
                    {
                        "id": d["qid"],
                        "question": d["question"],
                        "answer": d["gold_answer"],
                        "gold_doc_ids": d["gold_doc_ids"],
                    }
                    for d in d_chunk
                    for _ in range(cfg.unlock_attempts)
                ]
                exp_hints = [
                    str(d.get("diagnostic_hint", "")) for d in d_chunk for _ in range(cfg.unlock_attempts)
                ]
                flat_u = _dispatch_rollouts(
                    env_client,
                    query_encoder,
                    exp_qas,
                    turns=cfg.max_turns + 1,
                    temp=0.7,
                    hints=exp_hints,
                )
                for d_i, d in enumerate(d_chunk):
                    cached_wb_rollouts[str(d["qid"])] = flat_u[
                        d_i * cfg.unlock_attempts : (d_i + 1) * cfg.unlock_attempts
                    ]

            for d in analysis["deadlocked"]:
                recs = cached_wb_rollouts.get(str(d["qid"]), [])
                sample, leaks = select_rft_unlocked_sample(recs, d.get("dominant_cause", ""))
                cot_leak_rejected += leaks
                if sample is not None:
                    tokens = _rft_training_tokens(tokenizer, sample["messages"], cfg.max_seq_len)
                    if tokens is None:
                        logger.info("Skipping incomplete or over-budget RFT sample %s", sample["qid"])
                        continue
                    unlocked_samples.append(tokens)
                    append_jsonl_atomic(rft_path, sample)

            logger.info(
                "Stage 3: unlocked %d/%d deadlocked queries (rejected CoT leaks=%d)",
                len(unlocked_samples),
                len(analysis["deadlocked"]),
                cot_leak_rejected,
            )
    finally:
        if lora_sync is not None:
            lora_sync.close()

    if unlocked_samples:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.rft_lr, weight_decay=0.01)

        for ep in range(cfg.rft_epochs):
            tot_loss = 0.0
            opt.zero_grad()
            for idx, (ids, mask) in enumerate(unlocked_samples, 1):
                input_t = torch.tensor([ids], dtype=torch.long, device=model.device)
                mask_t = torch.tensor([mask[1:]], dtype=torch.float32, device=model.device)
                target_ids = input_t[:, 1:]
                logits = model(input_t).logits[:, :-1, :]
                nll = -compute_token_logprobs(logits, target_ids)
                loss = (nll * mask_t).sum() / (mask_t.sum() + 1e-6)
                (loss / 4.0).backward()
                tot_loss += loss.item()
                if idx % 4 == 0 or idx == len(unlocked_samples):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad()
            logger.info("Stage 4 [rft ep=%d] mean_nll=%.4f", ep, tot_loss / max(1, len(unlocked_samples)))

    rft_ckpt = out_dir / "rft_lora"
    model.save_pretrained(str(rft_ckpt))
    tokenizer.save_pretrained(str(rft_ckpt))
    curr_path = out_dir / "active_curriculum.jsonl"
    r2_n = export_active_curriculum(analysis, curr_path, mastered_keep_ratio=cfg.mastered_keep_ratio)
    logger.info(
        "Self-evolution finished: rft_lora=%s | curriculum=%s (%d queries)", rft_ckpt, curr_path, r2_n
    )


def _rft_training_tokens(
    tokenizer: Any, messages: list[dict[str, str]], max_seq_len: int
) -> tuple[list[int], list[int]] | None:
    """Preserve the verified final answer and citations instead of training on a prefix."""
    ids, mask = build_masked_trajectory_tensors(tokenizer, messages)
    if len(ids) > max_seq_len or not any(mask[1:]):
        return None
    return ids, mask


def select_rft_unlocked_sample(
    recs: list[RolloutRecord],
    dominant_cause: str,
) -> tuple[dict[str, Any] | None, int]:
    """Pick the highest-reward unlocked trajectory that has grounded citations and no CoT hint leak."""
    ordered = sorted(recs, key=lambda r: r.reward.total if r.reward else -1.0, reverse=True)
    cot_leak_rejected = 0
    for r in ordered:
        if (
            r.reward is not None
            and r.reward.em >= 1.0
            and r.format_valid
            and r.reward.citations_valid
            and has_complete_citations(r.citations, set(r.observed_doc_ids), r.gold_doc_ids)
        ):
            cleaned_msgs, is_clean, _ = strip_diagnostic_hint_for_rft(r.messages, strict_think_check=True)
            if not is_clean:
                cot_leak_rejected += 1
                continue
            if not r.has_search_provenance(cleaned_msgs):
                continue
            return (
                {
                    "qid": r.qid,
                    "cause": dominant_cause,
                    "reward": r.reward.total,
                    "messages": cleaned_msgs,
                },
                cot_leak_rejected,
            )
    return None, cot_leak_rejected
