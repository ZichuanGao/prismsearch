"""Attribution-driven self-evolution pipeline (Pass@G -> self-unlock -> masked RFT -> curriculum)."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

from prismsearch.config import SelfEvolutionConfig, resolve_path
from prismsearch.env.client import build_env_client
from prismsearch.evolution.curriculum import (
    analyze_pass_at_g,
    export_active_curriculum,
    strip_diagnostic_hint_for_rft,
)
from prismsearch.rlvr.grpo import run_batched_group_rollouts
from prismsearch.rlvr.masking import build_masked_trajectory_tensors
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


def run_self_evolution(cfg: SelfEvolutionConfig) -> None:
    """Run Pass@G diagnosis, self-unlock RFT SFT, and active curriculum export."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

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

    env_client = build_env_client(cfg.engine)
    query_encoder = None
    if cfg.engine.embeddings_npy and resolve_path(cfg.engine.embeddings_npy).exists():
        from prismsearch.data.embeddings import DenseQueryEncoder

        query_encoder = DenseQueryEncoder(model_name=cfg.engine.embed_model)

    with resolve_path(cfg.train_qa).open("r", encoding="utf-8") as fh:
        qa_list = [json.loads(line) for line in fh][: cfg.max_samples]

    tokenizer = AutoTokenizer.from_pretrained(cfg.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base_model, str(resolve_path(cfg.base_lora)), is_trainable=True)

    diag_ckpt = out_dir / "stage1_rollouts.jsonl"
    done_qids = load_completed_qids(diag_ckpt)
    logger.info("Stage 1: Pass@%d diagnosis (%d/%d resumed)", cfg.group_size, len(done_qids), len(qa_list))

    for idx, qa in enumerate(qa_list, 1):
        qid = str(qa["id"])
        if qid in done_qids:
            continue
        recs = run_batched_group_rollouts(
            env_client=env_client,
            model=model,
            tokenizer=tokenizer,
            qa_items=[qa] * cfg.group_size,
            max_turns=cfg.max_turns,
            top_k=cfg.engine.top_k,
            temperature=0.8,
            query_encoder=query_encoder,
            reward_cfg=cfg.reward,
        )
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
        if idx % 50 == 0 or idx == len(qa_list):
            logger.info("Stage 1 progress: %d/%d", idx, len(qa_list))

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

    rft_path = out_dir / "rft_unlocked_trajectories.jsonl"
    rft_path.unlink(missing_ok=True)
    unlocked_samples: list[tuple[list[int], list[int]]] = []
    cot_leak_rejected = 0
    for d in analysis["deadlocked"]:
        qa_obj = {
            "id": d["qid"],
            "question": d["question"],
            "answer": d["gold_answer"],
            "gold_doc_ids": d["gold_doc_ids"],
        }
        hint = d.get("diagnostic_hint", "")
        recs = run_batched_group_rollouts(
            env_client=env_client,
            model=model,
            tokenizer=tokenizer,
            qa_items=[qa_obj] * cfg.unlock_attempts,
            max_turns=cfg.max_turns + 1,
            top_k=cfg.engine.top_k,
            temperature=0.7,
            diagnostic_hints=[hint] * cfg.unlock_attempts,
            query_encoder=query_encoder,
            reward_cfg=cfg.reward,
        )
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
