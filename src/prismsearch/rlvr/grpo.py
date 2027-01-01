"""Multi-prompt batched LoRA-GRPO trainer with cross-prompt gradient accumulation and resume."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from prismsearch.config import GRPOTrainConfig, RewardConfig, resolve_path
from prismsearch.env.client import SearchEnvClient, build_env_client
from prismsearch.rlvr.masking import build_masked_trajectory_tensors
from prismsearch.rlvr.modeling import load_causal_lm_and_tokenizer, run_remote_api_group_rollouts
from prismsearch.rlvr.objectives import (
    TrainerState,
    compute_accum_group_scale,
    compute_grpo_token_loss_torch,
    compute_token_logprobs,
)
from prismsearch.rlvr.protocol import (
    OFFLINE_HINT_MARKER,
    SYSTEM_PROMPT_2ACT_BASELINE,
    SYSTEM_PROMPT_3ACT,
    format_read_obs,
    format_search_obs,
    parse_agent_turn,
    truncate_at_earliest_action_tag,
)
from prismsearch.rlvr.rollout import RolloutRecord, build_search_step_record, finalize_rollout_record
from prismsearch.utils.logging import get_logger
from prismsearch.utils.repro import append_jsonl_atomic, seed_everything, verify_or_write_run_manifest

logger = get_logger(__name__)


def run_batched_group_rollouts(
    env_client: SearchEnvClient,
    model: Any,
    tokenizer: Any,
    qa_items: list[dict[str, Any]],
    max_turns: int = 4,
    top_k: int = 5,
    summary_sents: int = 2,
    summary_words: int = 45,
    enable_summary: bool = True,
    temperature: float = 0.7,
    max_new_tokens: int = 640,
    two_action_baseline: bool = False,
    diagnostic_hints: list[str] | None = None,
    query_encoder: Any | None = None,
    reward_cfg: RewardConfig | None = None,
) -> list[RolloutRecord]:
    """Run lockstep batched multi-turn generation (supports B_prompts * G concurrent trajectories)."""
    import torch

    sys_prompt = SYSTEM_PROMPT_2ACT_BASELINE if two_action_baseline else SYSTEM_PROMPT_3ACT
    batch_size = len(qa_items)
    records: list[RolloutRecord] = []
    observed_list: list[set[str]] = []
    search_qs_list: list[list[str]] = []
    read_ids_list: list[list[str]] = []
    active_indices: list[int] = list(range(batch_size))
    finished_flags: list[bool] = [False] * batch_size

    for i, qa in enumerate(qa_items):
        user_msg = f"Question: {qa['question']}"
        hint = diagnostic_hints[i] if (diagnostic_hints and i < len(diagnostic_hints)) else ""
        if hint:
            user_msg += (
                f"{OFFLINE_HINT_MARKER} {hint} "
                "(Apply this search strategy naturally without mentioning any hint or diagnostic note in <think> or <answer>.)"
            )
        records.append(
            RolloutRecord(
                qid=str(qa["id"]),
                question=qa["question"],
                gold_answer=qa["answer"],
                gold_doc_ids=list(qa["gold_doc_ids"]),
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
            )
        )
        observed_list.append(set())
        search_qs_list.append([])
        read_ids_list.append([])

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    stop_tags = ["</search>", "</read>", "</answer>"]

    try:
        for _turn in range(max_turns):
            if not active_indices:
                break
            prompts = [
                tokenizer.apply_chat_template(records[i].messages, tokenize=False, add_generation_prompt=True)
                for i in active_indices
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            prompt_len = enc["input_ids"].shape[1]

            gen_kwargs: dict[str, Any] = {
                **enc,
                "max_new_tokens": max_new_tokens,
                "do_sample": temperature > 0.0,
                "pad_token_id": tokenizer.pad_token_id,
                "stop_strings": stop_tags,
                "tokenizer": tokenizer,
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.95

            with torch.no_grad():
                out = model.generate(**gen_kwargs)

            pending_searches: list[tuple[int, str, str, str]] = []
            pending_reads: list[tuple[int, str, str]] = []
            next_active: list[int] = []

            for b_pos, rec_idx in enumerate(active_indices):
                gen_text = tokenizer.decode(out[b_pos][prompt_len:], skip_special_tokens=True)
                gen_text = truncate_at_earliest_action_tag(gen_text)
                records[rec_idx].messages.append({"role": "assistant", "content": gen_text})

                act = parse_agent_turn(gen_text)
                if (
                    (not act.format_valid)
                    or act.kind == "invalid"
                    or (two_action_baseline and act.kind == "read")
                ):
                    records[rec_idx].format_valid = False
                    continue

                if act.kind == "answer":
                    records[rec_idx].pred_answer = act.answer
                    records[rec_idx].citations = act.citations
                    finished_flags[rec_idx] = True
                    continue

                if act.kind == "search":
                    mode = "bm25" if two_action_baseline else act.mode
                    flt = "" if two_action_baseline else act.filter_expr
                    search_qs_list[rec_idx].append(act.query)
                    pending_searches.append((rec_idx, act.query, mode, flt))
                    next_active.append(rec_idx)
                elif act.kind == "read":
                    read_ids_list[rec_idx].append(act.doc_id)
                    pending_reads.append((rec_idx, act.doc_id, act.query))
                    next_active.append(rec_idx)

            if pending_searches:
                q_list = [x[1] for x in pending_searches]
                m_list = [x[2] for x in pending_searches]
                f_list = [x[3] for x in pending_searches]
                qvecs: list[list[float]] = [[] for _ in pending_searches]
                if query_encoder is not None:
                    hyb_idx = [k for k, m in enumerate(m_list) if m == "hybrid"]
                    if hyb_idx:
                        enc_vecs = query_encoder.encode_batch([q_list[k] for k in hyb_idx])
                        for k, v in zip(hyb_idx, enc_vecs, strict=True):
                            qvecs[k] = v

                search_rsps = env_client.batch_search(
                    q_list, m_list, f_list, top_k, summary_sents, summary_words, enable_summary, 0, qvecs
                )
                for k, (rec_idx, q, mode, flt) in enumerate(pending_searches):
                    sr = search_rsps[k]
                    obs_text = format_search_obs(sr)
                    records[rec_idx].obs_total_chars += len(obs_text)
                    for h in sr.hits:
                        observed_list[rec_idx].add(h.doc_id)
                    records[rec_idx].steps.append(build_search_step_record(q, mode, flt, sr, qvecs[k]))
                    records[rec_idx].messages.append({"role": "user", "content": obs_text})

            for rec_idx, did, focus_q in pending_reads:
                rr = env_client.read_doc(did, focus_q, max_words=120)
                obs_text = format_read_obs(rr)
                records[rec_idx].obs_total_chars += len(obs_text)
                if rr.found:
                    observed_list[rec_idx].add(rr.doc_id)
                records[rec_idx].steps.append(
                    {
                        "action": "read",
                        "query": focus_q,
                        "mode": "read",
                        "filter": "",
                        "doc_id": did,
                        "latency_us": rr.latency_us,
                        "returned_doc_ids": [rr.doc_id] if rr.found else [],
                        "returned_snippets": [rr.content] if rr.found else [],
                    }
                )
                records[rec_idx].messages.append({"role": "user", "content": obs_text})

            active_indices = next_active
    finally:
        tokenizer.padding_side = orig_padding_side

    for i in range(batch_size):
        if not finished_flags[i]:
            records[i].format_valid = False
        finalize_rollout_record(
            env_client=env_client,
            rec=records[i],
            observed=observed_list[i],
            search_queries=search_qs_list[i],
            read_doc_ids=read_ids_list[i],
            top_k=top_k,
            two_action_baseline=two_action_baseline,
            reward_cfg=reward_cfg,
        )
    return records


def _evaluate_dev_subset(
    cfg: GRPOTrainConfig,
    env_client: SearchEnvClient,
    model: Any,
    tokenizer: Any,
    dev_qa: list[dict[str, Any]],
    query_encoder: Any | None,
) -> tuple[float, float]:
    if not dev_qa:
        return 0.0, 0.0
    recs: list[RolloutRecord] = []
    chunk = max(1, cfg.rollout_batch_prompts * cfg.group_size)
    for start in range(0, len(dev_qa), chunk):
        batch = dev_qa[start : start + chunk]
        recs.extend(
            run_batched_group_rollouts(
                env_client=env_client,
                model=model,
                tokenizer=tokenizer,
                qa_items=batch,
                max_turns=cfg.max_turns,
                top_k=cfg.engine.top_k,
                summary_sents=cfg.engine.summary_sents,
                summary_words=cfg.engine.summary_words,
                enable_summary=cfg.engine.enable_summary,
                temperature=0.0,
                max_new_tokens=cfg.max_new_tokens,
                two_action_baseline=cfg.two_action_baseline,
                query_encoder=query_encoder,
                reward_cfg=cfg.reward,
            )
        )
    n = max(1, len(recs))
    em = sum(r.reward.em for r in recs if r.reward) / n
    f1 = sum(r.reward.f1 for r in recs if r.reward) / n
    return round(em, 4), round(f1, 4)


def run_grpo_training(cfg: GRPOTrainConfig) -> None:
    """Train a LoRA policy with multi-prompt batched GRPO and cross-prompt gradient accumulation."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model

    seed_everything(cfg.seed)
    out_dir = resolve_path(cfg.output_dir)
    grpo_fp = {
        "model": cfg.model,
        "init_lora": cfg.init_lora,
        "train_qa": str(resolve_path(cfg.train_qa)),
        "two_action_baseline": cfg.two_action_baseline,
        "group_size": cfg.group_size,
        "max_turns": cfg.max_turns,
        "lora_r": cfg.lora_r,
        "reward": cfg.reward.model_dump(),
        "engine": cfg.engine.model_dump(),
    }
    verify_or_write_run_manifest(
        out_dir,
        cfg.model_dump(),
        cfg.seed,
        fingerprint=grpo_fp,
        checkpoint_files=("trainer_state.json", "train_metrics.jsonl"),
        overwrite=not cfg.resume,
    )

    state_file = out_dir / "trainer_state.json"
    state = (TrainerState.load(state_file) if cfg.resume else None) or TrainerState()

    with resolve_path(cfg.train_qa).open("r", encoding="utf-8") as fh:
        train_qa = [json.loads(line) for line in fh][: cfg.max_samples]
    dev_qa: list[dict[str, Any]] = []
    if cfg.eval_qa and resolve_path(cfg.eval_qa).exists():
        with resolve_path(cfg.eval_qa).open("r", encoding="utf-8") as fh:
            dev_qa = [json.loads(line) for line in fh][: cfg.eval_samples]

    base_model, tokenizer = load_causal_lm_and_tokenizer(cfg.model, cfg.attn_implementation)

    resume_lora = (
        state.last_ckpt_dir
        if (cfg.resume and state.last_ckpt_dir and Path(state.last_ckpt_dir).exists())
        else ""
    )
    if resume_lora:
        logger.info("Resuming LoRA adapter from checkpoint %s (step=%d)", resume_lora, state.total_steps)
        model = PeftModel.from_pretrained(base_model, resume_lora, is_trainable=True)
    elif cfg.init_lora and resolve_path(cfg.init_lora).exists():
        logger.info("Loading initial LoRA adapter from %s", cfg.init_lora)
        model = PeftModel.from_pretrained(base_model, str(resolve_path(cfg.init_lora)), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_r * 2,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_cfg)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    if resume_lora and (Path(resume_lora) / "optimizer.pt").exists():
        optimizer.load_state_dict(torch.load(Path(resume_lora) / "optimizer.pt", map_location="cpu"))

    def _save_ckpt(ckpt_path: Path, ep: int, next_idx: int) -> None:
        ckpt_path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ckpt_path))
        tokenizer.save_pretrained(str(ckpt_path))
        torch.save(optimizer.state_dict(), ckpt_path / "optimizer.pt")
        state.epoch = ep
        state.next_sample_idx = next_idx
        state.last_ckpt_dir = str(ckpt_path)
        state.save(state_file)

    metrics_path = out_dir / "train_metrics.jsonl"

    with build_env_client(cfg.engine) as env_client:
        query_encoder = None
        if cfg.engine.embeddings_npy and resolve_path(cfg.engine.embeddings_npy).exists():
            from prismsearch.data.embeddings import DenseQueryEncoder

            query_encoder = DenseQueryEncoder(model_name=cfg.engine.embed_model)

        logger.info(
            "Loaded %d queries | model=%s | B_rollout=%d * G=%d | accum_prompts=%d",
            len(train_qa),
            cfg.model,
            cfg.rollout_batch_prompts,
            cfg.group_size,
            cfg.grad_accum_prompts,
        )

        for epoch in range(state.epoch, cfg.epochs):
            cursor = state.next_sample_idx if epoch == state.epoch else 0
            # Buffer entries: (cached_trajs, total_group_tokens, group_stat_dict)
            accum_groups: list[tuple[list[Any], float, dict[str, float]]] = []
            t_accum_start = time.perf_counter()

            while cursor < len(train_qa):
                p_batch = train_qa[cursor : cursor + cfg.rollout_batch_prompts]
                cursor += len(p_batch)
                expanded_qa = [q for q in p_batch for _ in range(cfg.group_size)]

                if cfg.rollout_api_base:
                    flat_recs = run_remote_api_group_rollouts(
                        env_client=env_client,
                        api_base=cfg.rollout_api_base,
                        api_key=cfg.rollout_api_key,
                        model_name=cfg.model,
                        qa_items=expanded_qa,
                        max_turns=cfg.max_turns,
                        top_k=cfg.engine.top_k,
                        summary_sents=cfg.engine.summary_sents,
                        summary_words=cfg.engine.summary_words,
                        enable_summary=cfg.engine.enable_summary,
                        temperature=cfg.temperature,
                        max_new_tokens=cfg.max_new_tokens,
                        two_action_baseline=cfg.two_action_baseline,
                        query_encoder=query_encoder,
                        reward_cfg=cfg.reward,
                        concurrency=cfg.rollout_concurrency,
                    )
                else:
                    flat_recs = run_batched_group_rollouts(
                        env_client=env_client,
                        model=model,
                        tokenizer=tokenizer,
                        qa_items=expanded_qa,
                        max_turns=cfg.max_turns,
                        top_k=cfg.engine.top_k,
                        summary_sents=cfg.engine.summary_sents,
                        summary_words=cfg.engine.summary_words,
                        enable_summary=cfg.engine.enable_summary,
                        temperature=cfg.temperature,
                        max_new_tokens=cfg.max_new_tokens,
                        two_action_baseline=cfg.two_action_baseline,
                        query_encoder=query_encoder,
                        reward_cfg=cfg.reward,
                    )

                model.eval()
                if hasattr(model.config, "use_cache"):
                    model.config.use_cache = False

                for g_idx in range(len(p_batch)):
                    g_start = g_idx * cfg.group_size
                    group_recs = flat_recs[g_start : g_start + cfg.group_size]
                    rewards = torch.tensor(
                        [r.reward.total for r in group_recs if r.reward is not None], dtype=torch.float32
                    )
                    std = rewards.std()
                    if std.item() < 1e-6:
                        state.skipped_zero_var += 1
                        continue
                    advantages = (rewards - rewards.mean()) / (std + 1e-6)

                    cached_trajs: list[Any] = []
                    total_group_tokens = 0.0
                    for rec, adv in zip(group_recs, advantages, strict=True):
                        ids, mask = build_masked_trajectory_tensors(tokenizer, rec.messages)
                        if len(ids) > cfg.max_seq_len:
                            ids, mask = ids[: cfg.max_seq_len], mask[: cfg.max_seq_len]
                        n_asst = sum(mask[1:])
                        if n_asst == 0:
                            continue
                        input_t = torch.tensor([ids], dtype=torch.long, device=model.device)
                        mask_t = torch.tensor([mask[1:]], dtype=torch.float32, device=model.device)
                        target_ids = input_t[:, 1:]

                        with torch.no_grad():
                            old_logits = model(input_t).logits[:, :-1, :]
                            old_lp = compute_token_logprobs(old_logits, target_ids).detach()
                            del old_logits
                            with model.disable_adapter():
                                ref_logits = model(input_t).logits[:, :-1, :]
                                ref_lp = compute_token_logprobs(ref_logits, target_ids).detach()
                                del ref_logits

                        total_group_tokens += float(n_asst)
                        cached_trajs.append(
                            (input_t, target_ids, mask_t, old_lp, ref_lp, adv.to(model.device))
                        )

                    if not cached_trajs or total_group_tokens < 1.0:
                        continue

                    g_stat = {
                        "mean_reward": float(rewards.mean().item()),
                        "std_reward": float(std.item()),
                        "mean_em": sum(r.reward.em for r in group_recs if r.reward) / cfg.group_size,
                        "mean_f1": sum(r.reward.f1 for r in group_recs if r.reward) / cfg.group_size,
                        "mean_turns": sum(len(r.steps) for r in group_recs) / cfg.group_size,
                    }
                    accum_groups.append((cached_trajs, total_group_tokens, g_stat))

                is_epoch_end = cursor >= len(train_qa)
                if len(accum_groups) >= cfg.grad_accum_prompts or (is_epoch_end and accum_groups):
                    num_groups = len(accum_groups)
                    group_scale = compute_accum_group_scale(num_groups)
                    model.train()
                    last_loss = 0.0
                    for _ in range(cfg.ppo_epochs):
                        optimizer.zero_grad()
                        epoch_loss = 0.0
                        for cached_trajs, total_group_tokens, _ in accum_groups:
                            for input_t, target_ids, mask_t, old_lp, ref_lp, adv_t in cached_trajs:
                                logits = model(input_t).logits[:, :-1, :]
                                tok_lp = compute_token_logprobs(logits, target_ids)
                                del logits
                                loss = (
                                    compute_grpo_token_loss_torch(
                                        tok_lp=tok_lp,
                                        old_lp=old_lp,
                                        ref_lp=ref_lp,
                                        mask_t=mask_t,
                                        adv_t=adv_t,
                                        total_group_tokens=total_group_tokens,
                                        eps_low=cfg.eps_low,
                                        eps_high=cfg.eps_high,
                                        kl_beta=cfg.kl_beta,
                                    )
                                    * group_scale
                                )
                                loss.backward()
                                epoch_loss += float(loss.item())

                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        last_loss = epoch_loss

                    state.total_steps += 1
                    avg_r = sum(x[2]["mean_reward"] for x in accum_groups) / num_groups
                    avg_std = sum(x[2]["std_reward"] for x in accum_groups) / num_groups
                    avg_em = sum(x[2]["mean_em"] for x in accum_groups) / num_groups
                    avg_f1 = sum(x[2]["mean_f1"] for x in accum_groups) / num_groups
                    avg_turns = sum(x[2]["mean_turns"] for x in accum_groups) / num_groups
                    step_sec = time.perf_counter() - t_accum_start

                    log_row: dict[str, Any] = {
                        "epoch": epoch,
                        "step": state.total_steps,
                        "sample_cursor": cursor,
                        "valid_groups": num_groups,
                        "mean_reward": round(avg_r, 4),
                        "std_reward": round(avg_std, 4),
                        "mean_em": round(avg_em, 4),
                        "mean_f1": round(avg_f1, 4),
                        "mean_turns": round(avg_turns, 2),
                        "loss": round(last_loss, 5),
                        "skipped_zero_var": state.skipped_zero_var,
                        "step_sec": round(step_sec, 2),
                    }

                    if cfg.eval_every > 0 and dev_qa and state.total_steps % cfg.eval_every == 0:
                        dev_em, dev_f1 = _evaluate_dev_subset(
                            cfg, env_client, model, tokenizer, dev_qa, query_encoder
                        )
                        log_row["dev_em"] = dev_em
                        log_row["dev_f1"] = dev_f1
                        if dev_em > state.best_dev_em:
                            state.best_dev_em = dev_em
                            best_dir = out_dir / "best_lora"
                            model.save_pretrained(str(best_dir))
                            tokenizer.save_pretrained(str(best_dir))
                            logger.info("Updated best_lora (dev_em=%.3f, dev_f1=%.3f)", dev_em, dev_f1)

                    append_jsonl_atomic(metrics_path, log_row)
                    if state.total_steps % 5 == 0 or state.total_steps == 1:
                        logger.info(
                            "[ep=%d step=%d cursor=%d/%d] R=%.3f EM=%.3f F1=%.3f turns=%.2f loss=%.4f skip0=%d (%.1fs)",
                            epoch,
                            state.total_steps,
                            cursor,
                            len(train_qa),
                            avg_r,
                            avg_em,
                            avg_f1,
                            avg_turns,
                            last_loss,
                            state.skipped_zero_var,
                            step_sec,
                        )

                    if cfg.save_every > 0 and state.total_steps % cfg.save_every == 0:
                        _save_ckpt(out_dir / f"step_{state.total_steps}", epoch, cursor)

                    accum_groups = []
                    t_accum_start = time.perf_counter()

            _save_ckpt(out_dir / f"checkpoint_epoch_{epoch}", epoch + 1, 0)
            if not (out_dir / "best_lora").exists():
                best_dir = out_dir / "best_lora"
                model.save_pretrained(str(best_dir))
                tokenizer.save_pretrained(str(best_dir))
