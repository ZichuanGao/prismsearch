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


def test_shared_out_dir_blocks_cross_mode_or_cross_policy_contamination_unless_overwritten(
    tmp_path: Path,
    mini_env_client: InProcessClient,
) -> None:
    import pytest

    from prismsearch.cli import _build_parser

    qa_path = tmp_path / "qa.jsonl"
    shared_out = tmp_path / "shared_eval"
    qa_path.write_text(
        json.dumps(
            {
                "id": "Q0",
                "question": "What diplomatic post did Shirley Temple hold?",
                "answer": "Chief of Protocol",
                "gold_doc_ids": ["D002"],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    class _FakeLocalPolicy:
        def __init__(self, model: str, answer: str) -> None:
            self.model = model
            self.answer = answer
            self.calls = 0

        def __call__(self, _msgs: list[dict[str, str]], _turn: int, _qa: dict[str, object]) -> str:
            self.calls += 1
            return f"<think>Respond.</think><answer>{self.answer}</answer>"

        def usage_snapshot(self) -> dict[str, int]:
            return {
                "api_calls": self.calls,
                "retries": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }

        def close(self) -> None:
            pass

    perfect_3act = _FakeLocalPolicy("policy-a", "Chief of Protocol")
    failing_2act = _FakeLocalPolicy("policy-b", "wrong answer")
    same_name_failing = _FakeLocalPolicy("policy-a", "wrong answer")

    first = run_api_pilot(
        engine_cfg=EngineConfig(),
        qa_path=str(qa_path),
        out_dir=str(shared_out),
        num_questions=1,
        two_action_baseline=False,
        policy_override=perfect_3act,
        env_override=mini_env_client,
    )
    assert first["em"] == 1.0 and perfect_3act.calls == 1
    assert first["newly_evaluated"] == 1 and first["resumed_from_checkpoint"] == 0

    # Different mode (2-act vs 3-act) on the same directory must fail fast instead of attributing 1.0 EM
    with pytest.raises(ValueError, match="incompatible run"):
        run_api_pilot(
            engine_cfg=EngineConfig(),
            qa_path=str(qa_path),
            out_dir=str(shared_out),
            num_questions=1,
            two_action_baseline=True,
            policy_override=failing_2act,
            env_override=mini_env_client,
        )
    assert failing_2act.calls == 0

    # Even in the same mode with the same model name, a custom fake policy with different behavior must not silently reuse results
    with pytest.raises(ValueError, match="incompatible run"):
        run_api_pilot(
            engine_cfg=EngineConfig(),
            qa_path=str(qa_path),
            out_dir=str(shared_out),
            num_questions=1,
            two_action_baseline=False,
            policy_override=same_name_failing,
            env_override=mini_env_client,
        )

    # Passing overwrite=True cleanly discards stale records and evaluates the second policy for real
    overwritten = run_api_pilot(
        engine_cfg=EngineConfig(),
        qa_path=str(qa_path),
        out_dir=str(shared_out),
        num_questions=1,
        two_action_baseline=True,
        overwrite=True,
        policy_override=failing_2act,
        env_override=mini_env_client,
    )
    assert failing_2act.calls == 1
    assert overwritten["mode"] == "2act-baseline"
    assert overwritten["em"] == 0.0

    # CLI defaults separate 3-action and 2-action output directories when --out-dir is omitted
    parser = _build_parser()
    assert parser.parse_args(["eval"]).out_dir is None
    assert parser.parse_args(["eval", "--baseline-2act"]).baseline_2act is True

    # Closure-based plain function policies sharing out_dir are also distinguished cleanly
    def _make_closure_policy(ans: str):  # type: ignore[no-untyped-def]
        def _pol(_msgs: list[dict[str, str]], _turn: int, _qa: dict[str, object]) -> str:
            return f"<think>Closure.</think><answer>{ans}</answer>"

        return _pol

    closure_out = tmp_path / "closure_eval"
    res_c1 = run_api_pilot(
        engine_cfg=EngineConfig(),
        qa_path=str(qa_path),
        out_dir=str(closure_out),
        num_questions=1,
        policy_override=_make_closure_policy("Chief of Protocol"),
        env_override=mini_env_client,
    )
    assert res_c1["em"] == 1.0
    with pytest.raises(ValueError, match="incompatible run"):
        run_api_pilot(
            engine_cfg=EngineConfig(),
            qa_path=str(qa_path),
            out_dir=str(closure_out),
            num_questions=1,
            policy_override=_make_closure_policy("wrong"),
            env_override=mini_env_client,
        )
