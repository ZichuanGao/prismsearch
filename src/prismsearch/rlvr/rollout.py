"""Multi-turn rollout execution and resilient OpenAI-compatible policy client."""

from __future__ import annotations

import os
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from prismsearch.config import RewardConfig
from prismsearch.env.client import SearchEnvClient, SearchResponseDTO
from prismsearch.rlvr.protocol import (
    SYSTEM_PROMPT_2ACT_BASELINE,
    SYSTEM_PROMPT_3ACT,
    append_final_turn_notice,
    can_execute_action,
    format_read_obs,
    format_rollout_question,
    format_search_obs,
    parse_agent_turn,
    search_hit_prefix,
    truncate_at_earliest_action_tag,
)
from prismsearch.rlvr.rewards import RewardBreakdown, compute_verifiable_reward

RETRYABLE_HTTP_STATUS = {408, 409, 429, 500, 502, 503, 504}


@dataclass
class RolloutRecord:
    qid: str
    question: str
    gold_answer: str
    gold_doc_ids: list[str]
    pred_answer: str = ""
    citations: list[str] = field(default_factory=list)
    observed_doc_ids: list[str] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    messages: list[dict[str, str]] = field(default_factory=list)
    obs_total_chars: int = 0
    format_valid: bool = True
    reward: RewardBreakdown | None = None
    explain: dict[str, Any] | None = None

    def has_search_provenance(self, messages: list[dict[str, str]]) -> bool:
        """Recheck reads and final citations after hint removal, including records from older rollouts."""
        search_ids: set[str] = set()
        step_iter = iter(self.steps)
        for i, msg in enumerate(messages):
            if msg["role"] != "assistant":
                continue
            act = parse_agent_turn(msg["content"])
            if not can_execute_action(act, search_ids):
                return False
            if act.kind == "answer":
                return (
                    i == len(messages) - 1
                    and next(step_iter, None) is None
                    and act.answer == self.pred_answer
                    and act.citations == self.citations
                    and set(act.citations) <= search_ids
                )
            step = next(step_iter, None)
            if not step or step.get("action") != act.kind or step.get("query") != act.query:
                return False
            if act.kind == "read":
                if step.get("doc_id") != act.doc_id:
                    return False
            else:
                # Require both a structured hit and its visible result line in the cleaned conversation.
                if i + 1 >= len(messages) or messages[i + 1]["role"] != "user":
                    return False
                obs = messages[i + 1]["content"]
                for rank, did in enumerate(step.get("returned_doc_ids", []), 1):
                    if "\n" + search_hit_prefix(rank, did) in obs:
                        search_ids.add(did)
        return False


class OpenAICompatiblePolicy:
    """Thread-safe OpenAI-compatible client with 429/5xx backoff retries and token usage tracking."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 512,
        timeout_s: float = 60.0,
        max_retries: int = 4,
        base_backoff_s: float = 0.5,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.model = model or os.environ.get("MODEL_NAME", "deepseek-chat")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com/v1")).rstrip(
            "/"
        )
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max(1, max_retries)
        self.base_backoff_s = base_backoff_s
        if not self.api_key and http_client is None:
            raise ValueError("OPENAI_API_KEY environment variable is required")

        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            timeout=timeout_s,
        )
        self._lock = threading.Lock()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.api_calls = 0
        self.retries = 0

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def usage_snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "api_calls": self.api_calls,
                "retries": self.retries,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens,
            }

    def _sleep_backoff(self, attempt: int, retry_after_hdr: str | None = None) -> None:
        with self._lock:
            self.retries += 1
        if retry_after_hdr is not None:
            try:
                wait = max(0.0, min(30.0, float(retry_after_hdr)))
                time.sleep(wait)
                return
            except ValueError:
                pass
        jitter = random.uniform(0.8, 1.2)
        time.sleep(min(20.0, self.base_backoff_s * (2**attempt) * jitter))

    def __call__(self, messages: list[dict[str, str]], turn_idx: int, qa_meta: dict[str, Any]) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stop": ["</search>", "</read>", "</answer>"],
        }
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.post("/chat/completions", json=payload)
                if resp.status_code in RETRYABLE_HTTP_STATUS and attempt + 1 < self.max_retries:
                    self._sleep_backoff(attempt, resp.headers.get("Retry-After"))
                    continue
                resp.raise_for_status()
                body = resp.json()
                usage = body.get("usage") or {}
                with self._lock:
                    self.api_calls += 1
                    self.prompt_tokens += int(usage.get("prompt_tokens", 0))
                    self.completion_tokens += int(usage.get("completion_tokens", 0))
                text = str(body["choices"][0]["message"]["content"])
                for tag in ("search", "read", "answer"):
                    if f"<{tag}" in text and f"</{tag}>" not in text:
                        text += f"</{tag}>"
                return truncate_at_earliest_action_tag(text)
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_err = exc
                if (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code not in RETRYABLE_HTTP_STATUS
                ):
                    raise
                if attempt + 1 < self.max_retries:
                    self._sleep_backoff(attempt)
                    continue
                break
        raise RuntimeError(f"Chat completion failed after {self.max_retries} attempts") from last_err


def finalize_rollout_record(
    env_client: SearchEnvClient,
    rec: RolloutRecord,
    observed: set[str],
    search_queries: list[str],
    read_doc_ids: list[str],
    top_k: int = 5,
    two_action_baseline: bool = False,
    reward_cfg: RewardConfig | None = None,
) -> RolloutRecord:
    """Keep answer EM independent from the evidence required for three-action success."""
    rcfg = reward_cfg or RewardConfig()
    rec.observed_doc_ids = sorted(observed)
    rec.reward = compute_verifiable_reward(
        pred_answer=rec.pred_answer,
        gold_answer=rec.gold_answer,
        cited_doc_ids=rec.citations,
        observed_doc_ids=observed,
        gold_doc_ids=rec.gold_doc_ids,
        search_queries=search_queries,
        read_doc_ids=read_doc_ids,
        obs_total_chars=rec.obs_total_chars,
        format_valid=rec.format_valid,
        turns=len(rec.steps),
        lambda_ev=0.0 if two_action_baseline else rcfg.lambda_ev,
        lambda_cost=rcfg.lambda_cost,
        free_turns=rcfg.free_turns,
        obs_char_budget=rcfg.obs_char_budget,
        jaccard_dup_thresh=rcfg.jaccard_dup_thresh,
    )

    if rec.reward.em < 1.0 or (not two_action_baseline and not rec.reward.citations_valid):
        er = env_client.explain_trajectory(rec.steps, rec.gold_doc_ids, rec.gold_answer, top_k=top_k)
        rec.explain = {
            "root_cause": er.root_cause,
            "diagnostic_hint": er.diagnostic_hint,
            "doc_traces": er.doc_traces,
        }
        # A correct answer with poor citations is not a reasoning error. Retain data issues.
        if rec.reward.em == 1.0 and rec.gold_doc_ids and er.root_cause != "NOT_IN_CORPUS":
            rec.explain["root_cause"] = "UNGROUNDED_CITATIONS"
            rec.explain["diagnostic_hint"] = (
                "Search for evidence for each hop. Cite each supporting document once, "
                "using only IDs returned in this conversation."
            )
    return rec


def run_multi_turn_rollout(
    env_client: SearchEnvClient,
    qa_item: dict[str, Any],
    policy_fn: Callable[[list[dict[str, str]], int, dict[str, Any]], str],
    max_turns: int = 5,
    top_k: int = 5,
    summary_sents: int = 2,
    summary_words: int = 45,
    enable_summary: bool = True,
    two_action_baseline: bool = False,
    diagnostic_hint: str = "",
    query_encoder: Callable[[str], list[float]] | None = None,
    reward_cfg: RewardConfig | None = None,
) -> RolloutRecord:
    """Run one multi-turn trajectory against a SearchEnvClient."""
    sys_prompt = SYSTEM_PROMPT_2ACT_BASELINE if two_action_baseline else SYSTEM_PROMPT_3ACT
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": format_rollout_question(qa_item["question"], diagnostic_hint)},
    ]
    rec = RolloutRecord(
        qid=str(qa_item["id"]),
        question=qa_item["question"],
        gold_answer=qa_item["answer"],
        gold_doc_ids=list(qa_item["gold_doc_ids"]),
    )
    observed: set[str] = set()
    search_queries: list[str] = []
    read_doc_ids: list[str] = []
    finished = False

    for turn in range(max_turns):
        assistant_text = policy_fn(messages, turn, qa_item)
        messages.append({"role": "assistant", "content": assistant_text})
        act = parse_agent_turn(assistant_text)

        if not can_execute_action(act, observed, two_action_baseline):
            rec.format_valid = False
            break

        if act.kind == "answer":
            rec.pred_answer = act.answer
            rec.citations = act.citations
            finished = True
            break

        if act.kind == "search":
            mode = "bm25" if two_action_baseline else act.mode
            flt = "" if two_action_baseline else act.filter_expr
            search_queries.append(act.query)
            qvec = query_encoder(act.query) if (query_encoder is not None and mode == "hybrid") else []
            sr = env_client.search(
                act.query, mode, flt, top_k, summary_sents, summary_words, enable_summary, qvec
            )
            obs_text = format_search_obs(sr)
            rec.obs_total_chars += len(obs_text)
            for h in sr.hits:
                observed.add(h.doc_id)
            rec.steps.append(build_search_step_record(act.query, mode, flt, sr, qvec))
            messages.append({"role": "user", "content": append_final_turn_notice(obs_text, turn, max_turns)})

        elif act.kind == "read":
            read_doc_ids.append(act.doc_id)
            rr = env_client.read_doc(act.doc_id, act.query, max_words=120)
            obs_text = format_read_obs(rr)
            rec.obs_total_chars += len(obs_text)
            rec.steps.append(
                {
                    "action": "read",
                    "query": act.query,
                    "mode": "read",
                    "filter": "",
                    "doc_id": act.doc_id,
                    "latency_us": rr.latency_us,
                    "returned_doc_ids": [rr.doc_id] if rr.found else [],
                    "returned_snippets": [rr.content] if rr.found else [],
                }
            )
            messages.append({"role": "user", "content": append_final_turn_notice(obs_text, turn, max_turns)})

    if not finished:
        rec.format_valid = False
    rec.messages = messages
    return finalize_rollout_record(
        env_client=env_client,
        rec=rec,
        observed=observed,
        search_queries=search_queries,
        read_doc_ids=read_doc_ids,
        top_k=top_k,
        two_action_baseline=two_action_baseline,
        reward_cfg=reward_cfg,
    )


def build_search_step_record(
    query: str,
    mode: str,
    filter_expr: str,
    rsp: SearchResponseDTO,
    query_vec: list[float],
) -> dict[str, Any]:
    """Build a trajectory search step preserving query plan and per-hit ranking diagnostics."""
    return {
        "action": "search",
        "query": query,
        "mode": mode,
        "filter": filter_expr,
        "doc_id": "",
        "latency_us": rsp.latency_us,
        "route_used": rsp.route_used,
        "candidates_scored": rsp.candidates_scored,
        "query_features": dict(rsp.query_features),
        "returned_doc_ids": [h.doc_id for h in rsp.hits],
        "returned_snippets": [h.snippet for h in rsp.hits],
        "returned_scores": [h.score for h in rsp.hits],
        "returned_rank_features": [dict(h.rank_features) for h in rsp.hits],
        "query_vec": query_vec,
    }


def compact_steps_for_log(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Serialize trajectory steps for JSONL checkpoints without embedding raw float vectors."""
    out: list[dict[str, Any]] = []
    for st in steps:
        row = {k: v for k, v in st.items() if k != "query_vec"}
        qvec = st.get("query_vec")
        if isinstance(qvec, list) and qvec:
            row["query_vec_dim"] = len(qvec)
        out.append(row)
    return out
