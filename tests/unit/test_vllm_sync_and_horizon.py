"""Unit tests for vLLM runtime LoRA hot-reload sync and penultimate-turn soft notice."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import Mock

import httpx

from prismsearch.env.client import InProcessClient
from prismsearch.rlvr.modeling import VLLMLoraSyncManager
from prismsearch.rlvr.protocol import FINAL_TURN_NOTICE, append_final_turn_notice
from prismsearch.rlvr.rollout import run_multi_turn_rollout


def test_penultimate_turn_injects_soft_notice_without_inflating_char_budget(
    mini_env_client: InProcessClient,
) -> None:
    qa = {
        "id": "q_horizon",
        "question": "What office did the star of Kiss and Tell hold?",
        "answer": "Chief of Protocol",
        "gold_doc_ids": ["D001", "D002"],
    }
    seen_prompts: list[str] = []

    def policy(msgs: list[dict[str, str]], turn: int, _qa: dict[str, Any]) -> str:
        seen_prompts.append(msgs[-1]["content"])
        if turn == 0:
            return "<think>Hop 1.</think><search>Kiss and Tell 1945</search>"
        if turn == 1:
            return "<think>Hop 2.</think><search>Shirley Temple diplomat</search>"
        return '<think>Synthesize.</think><answer cite="D001,D002">Chief of Protocol</answer>'

    rec_short = run_multi_turn_rollout(mini_env_client, qa, policy, max_turns=3)
    seen_long: list[str] = []

    def policy_long(msgs: list[dict[str, str]], turn: int, _qa: dict[str, Any]) -> str:
        seen_long.append(msgs[-1]["content"])
        return policy(msgs, turn, _qa)

    rec_long = run_multi_turn_rollout(mini_env_client, qa, policy_long, max_turns=6)
    assert FINAL_TURN_NOTICE not in seen_prompts[1]
    assert FINAL_TURN_NOTICE in seen_prompts[2]
    assert FINAL_TURN_NOTICE not in seen_long[2]
    # System notice itself must not penalize the agent's observation character budget
    assert rec_short.obs_total_chars == rec_long.obs_total_chars
    assert rec_short.has_search_provenance(rec_short.messages)


def test_vllm_lora_sync_loads_unloads_and_cleans_superseded_adapters(tmp_path: Path) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        calls.append((request.url.path, json.loads(request.content.decode("utf-8"))))
        return httpx.Response(200, json={"status": "ok"})

    client = httpx.Client(base_url="http://vllm.local/v1", transport=httpx.MockTransport(handler))
    mgr = VLLMLoraSyncManager("http://vllm.local/v1", "EMPTY", tmp_path / "live_lora", http_client=client)

    fake_peft = Mock()
    fake_peft.save_pretrained.side_effect = lambda d: (Path(d) / "adapter_model.safetensors").write_bytes(
        b"ok"
    )

    name_0 = mgr.sync_from_peft(fake_peft, "step_0")
    dir_0 = tmp_path / "live_lora" / name_0
    assert name_0 == "prism_lora_step_0" and dir_0.exists()

    name_1 = mgr.sync_from_peft(fake_peft, "step_1")
    dir_1 = tmp_path / "live_lora" / name_1
    assert name_1 == "prism_lora_step_1" and dir_1.exists()
    assert not dir_0.exists()

    mgr.close()
    client.close()
    assert not dir_1.exists()
    assert [c[0] for c in calls] == [
        "/v1/load_lora_adapter",
        "/v1/unload_lora_adapter",
        "/v1/load_lora_adapter",
        "/v1/unload_lora_adapter",
    ]
    assert append_final_turn_notice("<tool_response>\n<obs>x</obs>\n</tool_response>", 0, 1).endswith(
        "</tool_response>"
    )
