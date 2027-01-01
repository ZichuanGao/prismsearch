"""Run manifests must never export credentials or raw custom-policy state."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from prismsearch.config import GRPOTrainConfig
from prismsearch.eval.pilot import _build_policy_fingerprint
from prismsearch.utils.repro import verify_or_write_run_manifest, write_run_manifest


def test_direct_manifest_filters_both_copies_without_mutating_training_config(tmp_path: Path) -> None:
    cfg = GRPOTrainConfig(
        rollout_api_key="PRIVATE_KEY_MARKER",
        rollout_api_base="https://user:PRIVATE_PASSWORD@host/deploy/PRIVATE_PATH?sig=PRIVATE_QUERY",
    ).model_dump()
    identity = {
        "engine": {"server_url": "https://other/PRIVATE_ENGINE"},
        "nested": [{"X-API-Key": "PRIVATE_HEADER", "Authorization": "Bearer PRIVATE_AUTH"}],
    }
    raw = write_run_manifest(tmp_path, cfg, 42, fingerprint=identity).read_text()
    assert "PRIVATE_" not in raw
    data = json.loads(raw)
    assert "rollout_api_key" not in data["config"]
    assert data["config"]["max_new_tokens"] == cfg["max_new_tokens"]
    assert data["fingerprint"]["nested"] == [{}]
    assert cfg["rollout_api_key"] == "PRIVATE_KEY_MARKER"
    assert "PRIVATE_PATH" in cfg["rollout_api_base"]
    assert "PRIVATE_AUTH" in str(identity)


def test_resume_sanitizes_legacy_manifest_and_compares_public_settings(tmp_path: Path) -> None:
    legacy = {"model": "m", "rollout_api_key": "PRIVATE_OLD", "policy": {"attrs": {"_x": "PRIVATE_X"}}}
    path = tmp_path / "run_manifest.json"
    path.write_text(json.dumps({"config": legacy, "fingerprint": legacy}))
    (tmp_path / "records.jsonl").touch()

    def resume(model: str, key: str) -> None:
        config = {**legacy, "model": model, "rollout_api_key": key}
        verify_or_write_run_manifest(tmp_path, config, 42, checkpoint_files=("records.jsonl",))

    resume("m", "PRIVATE_NEW")
    resume("m", "PRIVATE_ROTATED")
    assert "PRIVATE_" not in path.read_text()
    with pytest.raises(ValueError, match="incompatible run"):
        resume("changed", "PRIVATE_NEW")


def test_custom_policy_identity_omits_credentials_and_preserves_behavior(tmp_path: Path) -> None:
    class Policy:
        base_url = "https://user:PRIVATE_PW@host/path?token=PRIVATE_QUERY"

        def __init__(self, answer: str, token: str) -> None:
            self._token = token
            self._state = {"answer": answer, "extra": ["PRIVATE_VALUE"]}

    def closure(answer: str) -> Any:
        state = "PRIVATE_CLOSURE"
        return lambda: (answer, state)

    fp = _build_policy_fingerprint(Policy("PRIVATE_A", "PRIVATE_TOKEN"))
    assert fp == _build_policy_fingerprint(Policy("PRIVATE_A", "PRIVATE_ROTATED"))
    assert fp != _build_policy_fingerprint(Policy("PRIVATE_B", "PRIVATE_TOKEN"))
    captured = _build_policy_fingerprint(closure("PRIVATE_A"))
    assert captured != _build_policy_fingerprint(closure("PRIVATE_B"))
    config = {"policy": fp, "other": captured}
    assert "PRIVATE_" not in json.dumps(config)
    path = verify_or_write_run_manifest(tmp_path, config, 42, fingerprint=config)
    assert "PRIVATE_" not in path.read_text()
    assert json.loads(path.read_text())["fingerprint"] == config
