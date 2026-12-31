"""Unit tests for YAML config schemas and strict key validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from prismsearch.config import (
    EngineConfig,
    GRPOTrainConfig,
    SelfEvolutionConfig,
    load_yaml_config,
    resolve_path,
)


def test_load_preset_configs() -> None:
    env_cfg = load_yaml_config("configs/env.yaml", EngineConfig)
    assert env_cfg.top_k == 5
    assert env_cfg.snapshot_path.endswith(".psidx")

    ours = load_yaml_config("configs/grpo_3act.yaml", GRPOTrainConfig)
    assert not ours.two_action_baseline
    assert ours.reward.lambda_ev == pytest.approx(0.30)

    base = load_yaml_config("configs/grpo_2act_baseline.yaml", GRPOTrainConfig)
    assert base.two_action_baseline
    assert base.reward.lambda_ev == pytest.approx(0.0)

    evo = load_yaml_config("configs/self_evolution.yaml", SelfEvolutionConfig)
    assert evo.unlock_attempts == 4


def test_rejects_unknown_config_key(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("top_k: 5\nunknown_field: 123\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_yaml_config(bad_yaml, EngineConfig)


def test_overrides_and_path_resolution() -> None:
    cfg = load_yaml_config("configs/grpo_3act.yaml", GRPOTrainConfig, overrides={"max_samples": 77})
    assert cfg.max_samples == 77
    assert resolve_path("configs/env.yaml").exists()
