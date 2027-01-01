"""Rejection-sampled Masked SFT baseline and cold-start adapter trainer (`warmup-sft`)."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from prismsearch.config import WarmupSFTConfig, resolve_path
from prismsearch.env.client import build_env_client
from prismsearch.evolution.pipeline import _rft_training_tokens, select_rft_unlocked_sample
from prismsearch.rlvr.grpo import run_batched_group_rollouts
from prismsearch.rlvr.modeling import load_causal_lm_and_tokenizer, run_remote_api_group_rollouts
from prismsearch.rlvr.objectives import compute_token_logprobs
from prismsearch.rlvr.rollout import RolloutRecord
from prismsearch.utils.logging import get_logger
from prismsearch.utils.repro import append_jsonl_atomic, seed_everything, verify_or_write_run_manifest

logger = get_logger(__name__)


def trajectory_diversity_bucket(steps: list[dict[str, Any]]) -> str:
    """Classify accepted multi-turn trajectories by tool-use richness for balanced SFT."""
    has_read = any(st.get("action") == "read" for st in steps)
    has_filter = any(bool(st.get("filter")) for st in steps)
    has_hybrid = any(st.get("mode") == "hybrid" for st in steps)
    if has_read and (has_filter or has_hybrid):
        return "read_plus_hybrid_or_filter"
    if has_read:
        return "read_multihop"
    if has_filter or has_hybrid:
        return "hybrid_or_filter"
    return "lexical_multihop"


def select_diverse_sft_samples(
    candidates: list[dict[str, Any]],
    target_count: int,
    use_guided_diversity: bool = True,
) -> list[dict[str, Any]]:
    """Select up to `target_count` grounded trajectories, prioritizing richer action diversity."""
    if len(candidates) <= target_count:
        return list(candidates)
    if not use_guided_diversity:
        return sorted(candidates, key=lambda s: float(s["reward"]), reverse=True)[:target_count]

    priority = {
        "read_plus_hybrid_or_filter": 0,
        "read_multihop": 1,
        "hybrid_or_filter": 2,
        "lexical_multihop": 3,
    }
    ranked = sorted(
        candidates,
        key=lambda s: (priority.get(str(s.get("bucket", "lexical_multihop")), 9), -float(s["reward"])),
    )
    return ranked[:target_count]


def run_warmup_sft(cfg: WarmupSFTConfig) -> dict[str, Any]:
    """Collect verified multi-turn trajectories and fine-tune a Masked SFT LoRA baseline."""
    import torch
    from peft import LoraConfig, get_peft_model

    seed_everything(cfg.seed)
    out_dir = resolve_path(cfg.output_dir)
    sft_fp = {
        "model": cfg.model,
        "train_qa": str(resolve_path(cfg.train_qa)),
        "candidate_queries": cfg.candidate_queries,
        "attempts_per_query": cfg.attempts_per_query,
        "target_trajectories": cfg.target_trajectories,
        "max_turns": cfg.max_turns,
        "lora_r": cfg.lora_r,
        "use_guided_diversity": cfg.use_guided_diversity,
        "engine": cfg.engine.model_dump(),
        "reward": cfg.reward.model_dump(),
    }
    verify_or_write_run_manifest(out_dir, cfg.model_dump(), cfg.seed, fingerprint=sft_fp, overwrite=True)

    with resolve_path(cfg.train_qa).open("r", encoding="utf-8") as fh:
        qa_pool = [json.loads(line) for line in fh][: cfg.candidate_queries]

    base_model, tokenizer = load_causal_lm_and_tokenizer(cfg.model, cfg.attn_implementation)
    accepted_path = out_dir / "accepted_trajectories.jsonl"
    accepted_path.unlink(missing_ok=True)

    accepted_candidates: list[dict[str, Any]] = []
    bucket_counts: Counter[str] = Counter()

    with build_env_client(cfg.engine) as env_client:
        query_encoder = None
        if cfg.engine.embeddings_npy and resolve_path(cfg.engine.embeddings_npy).exists():
            from prismsearch.data.embeddings import DenseQueryEncoder

            query_encoder = DenseQueryEncoder(model_name=cfg.engine.embed_model)

        batch_q = max(1, cfg.rollout_batch_prompts)
        for start in range(0, len(qa_pool), batch_q):
            q_chunk = qa_pool[start : start + batch_q]
            expanded = [q for q in q_chunk for _ in range(cfg.attempts_per_query)]
            if cfg.rollout_api_base:
                flat_recs: list[RolloutRecord] = run_remote_api_group_rollouts(
                    env_client=env_client,
                    api_base=cfg.rollout_api_base,
                    api_key=cfg.rollout_api_key,
                    model_name=cfg.model,
                    qa_items=expanded,
                    max_turns=cfg.max_turns,
                    top_k=cfg.engine.top_k,
                    summary_sents=cfg.engine.summary_sents,
                    summary_words=cfg.engine.summary_words,
                    enable_summary=cfg.engine.enable_summary,
                    temperature=cfg.temperature,
                    max_new_tokens=cfg.max_new_tokens,
                    two_action_baseline=False,
                    query_encoder=query_encoder,
                    reward_cfg=cfg.reward,
                    concurrency=cfg.rollout_concurrency,
                )
            else:
                flat_recs = run_batched_group_rollouts(
                    env_client=env_client,
                    model=base_model,
                    tokenizer=tokenizer,
                    qa_items=expanded,
                    max_turns=cfg.max_turns,
                    top_k=cfg.engine.top_k,
                    summary_sents=cfg.engine.summary_sents,
                    summary_words=cfg.engine.summary_words,
                    enable_summary=cfg.engine.enable_summary,
                    temperature=cfg.temperature,
                    max_new_tokens=cfg.max_new_tokens,
                    two_action_baseline=False,
                    query_encoder=query_encoder,
                    reward_cfg=cfg.reward,
                )

            for i in range(len(q_chunk)):
                g_recs = flat_recs[i * cfg.attempts_per_query : (i + 1) * cfg.attempts_per_query]
                sample, _ = select_rft_unlocked_sample(g_recs, "WARMUP_RFT")
                if sample is None:
                    continue
                best_rec = next(
                    (
                        r
                        for r in sorted(
                            g_recs, key=lambda x: x.reward.total if x.reward else -1.0, reverse=True
                        )
                        if r.reward and r.reward.citations_valid and r.reward.em >= 1.0
                    ),
                    g_recs[0],
                )
                b_name = trajectory_diversity_bucket(best_rec.steps)
                sample["bucket"] = b_name
                accepted_candidates.append(sample)

    selected = select_diverse_sft_samples(
        accepted_candidates,
        target_count=cfg.target_trajectories,
        use_guided_diversity=cfg.use_guided_diversity,
    )
    tokenized_samples: list[tuple[list[int], list[int]]] = []
    for s in selected:
        tokens = _rft_training_tokens(tokenizer, s["messages"], cfg.max_seq_len)
        if tokens is None:
            continue
        tokenized_samples.append(tokens)
        bucket_counts[str(s.get("bucket", "lexical_multihop"))] += 1
        append_jsonl_atomic(accepted_path, s)

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    epoch_losses: list[float] = []

    if tokenized_samples:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.sft_lr, weight_decay=0.01)
        accum = max(1, cfg.grad_accum_steps)

        for ep in range(cfg.sft_epochs):
            tot_loss = 0.0
            opt.zero_grad()
            for idx, (ids, mask) in enumerate(tokenized_samples, 1):
                input_t = torch.tensor([ids], dtype=torch.long, device=model.device)
                mask_t = torch.tensor([mask[1:]], dtype=torch.float32, device=model.device)
                target_ids = input_t[:, 1:]
                logits = model(input_t).logits[:, :-1, :]
                nll = -compute_token_logprobs(logits, target_ids)
                loss = (nll * mask_t).sum() / (mask_t.sum() + 1e-6)
                (loss / float(accum)).backward()
                tot_loss += float(loss.item())
                if idx % accum == 0 or idx == len(tokenized_samples):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad()
            mean_ep = round(tot_loss / max(1, len(tokenized_samples)), 4)
            epoch_losses.append(mean_ep)
            logger.info("Warmup Masked SFT [ep=%d/%d] mean_nll=%.4f", ep + 1, cfg.sft_epochs, mean_ep)

    sft_ckpt = out_dir / "sft_lora"
    model.save_pretrained(str(sft_ckpt))
    tokenizer.save_pretrained(str(sft_ckpt))
    summary = {
        "candidate_queries": len(qa_pool),
        "raw_grounded_queries": len(accepted_candidates),
        "trained_trajectories": len(tokenized_samples),
        "diversity_buckets": dict(bucket_counts),
        "epoch_mean_nll": epoch_losses,
        "sft_lora": str(sft_ckpt),
    }
    (out_dir / "warmup_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Warmup SFT finished: %s", summary)
    return summary
