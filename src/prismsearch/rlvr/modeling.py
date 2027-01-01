"""Shared CausalLM loader, vLLM runtime LoRA hot-reload sync, and concurrent HTTP rollout."""

from __future__ import annotations

import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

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


class VLLMLoraSyncManager:
    """Synchronize in-training PEFT LoRA weights into a live vLLM server (`VLLM_ALLOW_RUNTIME_LORA_UPDATING=1`)."""

    def __init__(
        self,
        api_base: str,
        api_key: str,
        sync_root: Path,
        timeout_s: float = 60.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.sync_root = sync_root.resolve()
        self.sync_root.mkdir(parents=True, exist_ok=True)
        headers = {"Content-Type": "application/json"}
        if api_key and api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {api_key}"
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(base_url=self.api_base, headers=headers, timeout=timeout_s)
        self.active_lora_name: str = ""
        self.active_lora_dir: Path | None = None

    def sync_from_peft(self, peft_model: Any, step_tag: str) -> str:
        """Save current PEFT adapter to local disk and hot-load it into vLLM under a versioned name."""
        lora_name = f"prism_lora_{step_tag}"
        target_dir = (self.sync_root / lora_name).resolve()
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        peft_model.save_pretrained(str(target_dir))
        return self.sync_from_dir(target_dir, lora_name, cleanup_prev_dir=True)

    def sync_from_dir(self, adapter_dir: Path, lora_name: str, cleanup_prev_dir: bool = False) -> str:
        """Register an existing saved LoRA directory on vLLM and unload any superseded adapter."""
        resolved_dir = adapter_dir.resolve()
        prev_name = self.active_lora_name
        prev_dir = self.active_lora_dir

        if prev_name and prev_name != lora_name:
            self._unload(prev_name)
            if cleanup_prev_dir and prev_dir is not None and prev_dir.exists() and prev_dir != resolved_dir:
                shutil.rmtree(prev_dir, ignore_errors=True)

        rsp = self._client.post(
            "/load_lora_adapter",
            json={"lora_name": lora_name, "lora_path": str(resolved_dir)},
        )
        if rsp.status_code >= 400:
            raise RuntimeError(
                f"vLLM /load_lora_adapter failed (HTTP {rsp.status_code}: {rsp.text}). "
                "Start vLLM with `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` and `--enable-lora --max-lora-rank 32`."
            )
        self.active_lora_name = lora_name
        self.active_lora_dir = resolved_dir
        logger.info("Synced on-policy LoRA adapter '%s' -> vLLM (%s)", lora_name, self.api_base)
        return lora_name

    def _unload(self, lora_name: str) -> None:
        try:
            rsp = self._client.post("/unload_lora_adapter", json={"lora_name": lora_name})
            if rsp.status_code not in (200, 204, 404):
                logger.warning("vLLM /unload_lora_adapter('%s') returned %d", lora_name, rsp.status_code)
        except httpx.HTTPError as exc:
            logger.warning("vLLM /unload_lora_adapter('%s') error: %s", lora_name, exc)

    def close(self, cleanup_disk: bool = True) -> None:
        if self.active_lora_name:
            self._unload(self.active_lora_name)
            self.active_lora_name = ""
        if (
            cleanup_disk
            and self.active_lora_dir is not None
            and self.active_lora_dir.exists()
            and self.active_lora_dir.parent == self.sync_root
        ):
            shutil.rmtree(self.active_lora_dir, ignore_errors=True)
        self.active_lora_dir = None
        if self._owns_client:
            self._client.close()


def run_remote_api_group_rollouts(
    env_client: SearchEnvClient,
    api_base: str,
    api_key: str,
    model_name: str,
    qa_items: list[dict[str, Any]],
    max_turns: int = 6,
    top_k: int = 5,
    summary_sents: int = 2,
    summary_words: int = 45,
    enable_summary: bool = True,
    temperature: float = 0.7,
    max_new_tokens: int = 512,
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
