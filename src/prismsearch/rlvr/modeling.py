"""Shared CausalLM loader with automatic FlashAttention-2 / SDPA probing and optional vLLM HTTP rollout."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from prismsearch.config import RewardConfig
from prismsearch.env.client import SearchEnvClient
from prismsearch.rlvr.rollout import OpenAICompatiblePolicy, RolloutRecord, run_multi_turn_rollout
from prismsearch.utils.logging import get_logger

logger = get_logger(__name__)


def resolve_attn_implementation(requested: str = "auto") -> str:
    """Select the fastest supported attention kernel for the current runtime."""
    if requested != "auto":
        return requested
    try:
        import importlib.util

        import torch

        if torch.cuda.is_available() and importlib.util.find_spec("flash_attn") is not None:
            return "flash_attention_2"
        if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
            return "sdpa"
    except Exception:
        pass
    return "eager"


def load_causal_lm_and_tokenizer(
    model_name_or_path: str,
    attn_implementation: str = "auto",
) -> tuple[Any, Any]:
    """Load tokenizer and bfloat16 CausalLM with fast attention fallback."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    attn_impl = resolve_attn_implementation(attn_implementation)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation=attn_impl,
            trust_remote_code=True,
        )
        logger.info("Loaded %s (dtype=bfloat16, attn=%s)", model_name_or_path, attn_impl)
    except Exception as exc:
        logger.warning("Attention backend '%s' unavailable (%s); falling back to default", attn_impl, exc)
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    return model, tokenizer


def run_remote_api_group_rollouts(
    env_client: SearchEnvClient,
    api_base: str,
    api_key: str,
    model_name: str,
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
    concurrency: int = 16,
) -> list[RolloutRecord]:
    """Dispatch concurrent multi-turn rollouts against a local vLLM/SGLang OpenAI server."""
    policy = OpenAICompatiblePolicy(
        model=model_name,
        api_key=api_key or "EMPTY",
        base_url=api_base,
        temperature=temperature,
        max_tokens=max_new_tokens,
    )
    q_enc_fn = (lambda q: query_encoder.encode_batch([q])[0]) if query_encoder is not None else None

    def _run_idx(idx: int) -> RolloutRecord:
        hint = diagnostic_hints[idx] if (diagnostic_hints and idx < len(diagnostic_hints)) else ""
        return run_multi_turn_rollout(
            env_client=env_client,
            qa_item=qa_items[idx],
            policy_fn=policy,
            max_turns=max_turns,
            top_k=top_k,
            summary_sents=summary_sents,
            summary_words=summary_words,
            enable_summary=enable_summary,
            two_action_baseline=two_action_baseline,
            diagnostic_hint=hint,
            query_encoder=q_enc_fn,
            reward_cfg=reward_cfg,
        )

    try:
        workers = max(1, min(concurrency, len(qa_items)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_run_idx, range(len(qa_items))))
    finally:
        policy.close()
