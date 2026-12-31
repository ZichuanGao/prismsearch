"""Unit tests for concurrent API evaluation, HTTP 429 retry backoff, token accounting, and resume."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import httpx

from prismsearch.config import EngineConfig
from prismsearch.env.client import InProcessClient
from prismsearch.eval.pilot import run_api_pilot
from prismsearch.rlvr.rollout import OpenAICompatiblePolicy


def test_concurrent_pilot_retry_accounting_and_resume(
    tmp_path: Path,
    mini_env_client: InProcessClient,
) -> None:
    qa_path = tmp_path / "mini_qa.jsonl"
    out_dir = tmp_path / "eval_out"
    items = [
        {
            "id": f"Q{i}",
            "question": f"What diplomatic post did Shirley Temple hold (case {i})?",
            "answer": "Chief of Protocol",
            "gold_doc_ids": ["D002"],
        }
        for i in range(6)
    ]
    qa_path.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")

    lock = threading.Lock()
    seen_first_attempt: set[str] = set()

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = body["messages"]
        user_q = msgs[1]["content"]
        with lock:
            is_first = user_q not in seen_first_attempt
            seen_first_attempt.add(user_q)

        # Simulate transient rate limiting on first attempt for half the items.
        if is_first and ("case 1" in user_q or "case 3" in user_q or "case 5" in user_q):
            return httpx.Response(
                429,
                headers={"Retry-After": "0.005"},
                json={"error": "rate limit"},
            )

        if len(msgs) <= 2:
            content = (
                '<think>Search diplomatic career.</think><search mode="bm25">Shirley Temple diplomat</search>'
            )
        else:
            content = '<think>Found Chief of Protocol in D002.</think><answer cite="D002">Chief of Protocol</answer>'

        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 15},
            },
        )

    mock_http = httpx.Client(base_url="http://mock.local/v1", transport=httpx.MockTransport(_handler))
    policy = OpenAICompatiblePolicy(
        model="mock-search-agent",
        api_key="test-key",
        base_backoff_s=0.005,
        http_client=mock_http,
    )
    cfg = EngineConfig()
    summary = run_api_pilot(
        engine_cfg=cfg,
        qa_path=str(qa_path),
        out_dir=str(out_dir),
        num_questions=6,
        max_turns=4,
        concurrency=4,
        policy_override=policy,
        env_override=mini_env_client,
    )
    mock_http.close()

    assert summary["num_questions"] == 6
    assert summary["em"] == 1.0
    assert summary["token_usage"]["retries"] == 3
    assert summary["token_usage"]["api_calls"] == 12
    assert summary["token_usage"]["prompt_tokens"] == 480
    assert summary["token_usage"]["completion_tokens"] == 180
    assert summary["token_usage"]["total_tokens"] == 660

    # Re-running against the same output directory must skip all completed qids with zero API calls.
    def _fail_handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("Completed items should not trigger new API calls on resume")

    fail_http = httpx.Client(base_url="http://mock.local/v1", transport=httpx.MockTransport(_fail_handler))
    resume_policy = OpenAICompatiblePolicy(
        model="mock-search-agent",
        api_key="test-key",
        http_client=fail_http,
    )
    resumed = run_api_pilot(
        engine_cfg=cfg,
        qa_path=str(qa_path),
        out_dir=str(out_dir),
        num_questions=6,
        max_turns=4,
        concurrency=4,
        policy_override=resume_policy,
        env_override=mini_env_client,
    )
    fail_http.close()
    assert resumed["num_questions"] == 6
    assert resumed["em"] == 1.0
    assert resumed["token_usage"]["api_calls"] == 0
