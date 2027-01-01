"""Pydantic v2 configuration schemas with strict key validation and YAML loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field

from prismsearch.utils.repro import get_project_root

TModel = TypeVar("TModel", bound=BaseModel)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class EngineConfig(_StrictModel):
    corpus_path: str = "data/processed/corpus.jsonl"
    snapshot_path: str = "data/processed/corpus.psidx"
    embeddings_npy: str = ""
    embed_model: str = "intfloat/multilingual-e5-small"
    vec_dim: int = Field(default=128, ge=8)
    ivf_nlist: int = Field(default=64, ge=1)
    title_weight: float = Field(default=2.0, gt=0.0, le=10.0, allow_inf_nan=False)
    phrase_boost: float = Field(default=0.35, ge=0.0, le=10.0, allow_inf_nan=False)
    hash_rrf_weight: float = Field(default=0.15, ge=0.0, le=10.0, allow_inf_nan=False)
    dense_rrf_weight: float = Field(default=0.85, ge=0.0, le=10.0, allow_inf_nan=False)
    build_vectors: bool = True
    top_k: int = Field(default=5, ge=1)
    summary_sents: int = Field(default=2, ge=1)
    summary_words: int = Field(default=45, ge=8)
    enable_summary: bool = True
    server_url: str = ""


class RewardConfig(_StrictModel):
    lambda_ev: float = Field(default=0.30, ge=0.0)
    lambda_cost: float = Field(default=0.20, ge=0.0)
    free_turns: int = Field(default=4, ge=0)
    obs_char_budget: int = Field(default=2400, ge=200)
    jaccard_dup_thresh: int | float = Field(default=0.85, ge=0.1, le=1.0)


class WarmupSFTConfig(_StrictModel):
    seed: int = 42
    model: str = "Qwen/Qwen2.5-3B-Instruct"
    attn_implementation: str = "auto"
    train_qa: str = "data/processed/train_qa.jsonl"
    output_dir: str = "checkpoints/warmup_sft"
    candidate_queries: int = Field(default=360, ge=8)
    attempts_per_query: int = Field(default=4, ge=1)
    rollout_batch_prompts: int = Field(default=4, ge=1)
    target_trajectories: int = Field(default=240, ge=8)
    max_turns: int = Field(default=6, ge=1)
    temperature: float = Field(default=0.7, gt=0.0)
    max_new_tokens: int = Field(default=512, ge=32)
    max_seq_len: int = Field(default=4096, ge=256)
    lora_r: int = Field(default=32, ge=4)
    sft_epochs: int = Field(default=2, ge=1)
    sft_lr: float = Field(default=2e-5, gt=0.0)
    grad_accum_steps: int = Field(default=4, ge=1)
    use_guided_diversity: bool = True
    rollout_api_base: str = ""
    rollout_api_key: str = "EMPTY"
    rollout_concurrency: int = Field(default=16, ge=1)
    engine: EngineConfig = Field(default_factory=EngineConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)


class GRPOTrainConfig(_StrictModel):
    seed: int = 42
    model: str = "Qwen/Qwen2.5-3B-Instruct"
    attn_implementation: str = "auto"
    init_lora: str = ""
    train_qa: str = "data/processed/train_qa.jsonl"
    eval_qa: str = "data/processed/dev_qa.jsonl"
    output_dir: str = "checkpoints/grpo_3act"
    group_size: int = Field(default=8, ge=2)
    rollout_batch_prompts: int = Field(default=2, ge=1)
    grad_accum_prompts: int = Field(default=8, ge=1)
    train_micro_batch_size: int = Field(default=4, ge=1)
    loss_norm: Literal["dapo_token", "dr_grpo"] = "dapo_token"
    max_turns: int = Field(default=6, ge=1)
    max_samples: int = Field(default=1600, ge=1)
    epochs: int = Field(default=1, ge=1)
    ppo_epochs: int = Field(default=2, ge=1)
    eps_low: float = Field(default=0.20, gt=0.0, lt=1.0)
    eps_high: float = Field(default=0.28, gt=0.0, lt=2.0)
    lora_r: int = Field(default=32, ge=4)
    lr: float = Field(default=1e-5, gt=0.0)
    kl_beta: float = Field(default=0.015, ge=0.0)
    temperature: float = Field(default=0.7, ge=0.0)
    max_new_tokens: int = Field(default=512, ge=32)
    max_seq_len: int = Field(default=4096, ge=256)
    save_every: int = Field(default=25, ge=0)
    eval_every: int = Field(default=25, ge=0)
    eval_samples: int = Field(default=50, ge=1)
    resume: bool = True
    two_action_baseline: bool = False
    rollout_api_base: str = ""
    rollout_api_key: str = "EMPTY"
    rollout_concurrency: int = Field(default=16, ge=1)
    rollout_lora_sync: bool = True
    engine: EngineConfig = Field(default_factory=EngineConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)


class SelfEvolutionConfig(_StrictModel):
    seed: int = 42
    model: str = "Qwen/Qwen2.5-3B-Instruct"
    attn_implementation: str = "auto"
    base_lora: str = "checkpoints/grpo_3act/best_lora"
    train_qa: str = "data/processed/train_qa.jsonl"
    output_dir: str = "checkpoints/self_evolution"
    max_samples: int = Field(default=800, ge=1)
    group_size: int = Field(default=8, ge=2)
    rollout_batch_prompts: int = Field(default=2, ge=1)
    unlock_attempts: int = Field(default=4, ge=1)
    max_turns: int = Field(default=6, ge=1)
    max_new_tokens: int = Field(default=512, ge=32)
    rft_epochs: int = Field(default=2, ge=1)
    rft_lr: float = Field(default=2e-5, gt=0.0)
    max_seq_len: int = Field(default=4096, ge=256)
    mastered_keep_ratio: float = Field(default=0.10, ge=0.0, le=1.0)
    run_unlock_ablation: bool = True
    ablation_max_deadlocked: int = Field(default=100, ge=1)
    rollout_api_base: str = ""
    rollout_api_key: str = "EMPTY"
    rollout_concurrency: int = Field(default=16, ge=1)
    rollout_lora_sync: bool = True
    engine: EngineConfig = Field(default_factory=EngineConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)


def resolve_path(raw_path: str, base_dir: Path | None = None) -> Path:
    """Resolve relative paths against the project root."""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return (base_dir or get_project_root()) / p


def load_yaml_config(
    yaml_path: str | Path,
    schema: type[TModel],
    overrides: dict[str, Any] | None = None,
) -> TModel:
    """Load and validate a YAML file against a strict Pydantic schema."""
    path = resolve_path(str(yaml_path))
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if overrides:
        for key, val in overrides.items():
            if val is not None:
                raw[key] = val
    return schema.model_validate(raw)
