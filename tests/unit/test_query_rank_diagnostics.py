"""Query analysis diagnostics, algebraic score decomposition, and rollout step logging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from prismsearch.config import EngineConfig
from prismsearch.env.client import HttpClient, InProcessClient
from prismsearch.env.server import create_app
from prismsearch.eval.pilot import run_api_pilot
from prismsearch.rlvr.protocol import format_search_obs
from prismsearch.rlvr.rollout import OpenAICompatiblePolicy, compact_steps_for_log, run_multi_turn_rollout


def test_query_features_and_score_decomposition_in_bm25_and_hybrid(
    mini_env_client: InProcessClient,
) -> None:
    query = '"Shirley Temple" diplomat'
    bm25 = mini_env_client.search(query, mode="bm25", filter_expr="year>=1970;type=person", top_k=3)
    qf = bm25.query_features
    assert qf["terms"] == ["shirley", "temple", "diplomat"]
    assert len(qf["term_weights"]) == 3
    assert sum(qf["term_weights"]) == pytest.approx(1.0, abs=1e-5)
    assert qf["phrase"] == "shirley temple"
    assert qf["phrase_quoted"] is True
    assert qf["filter_active"] is True
    assert qf["filter_min_year"] == 1970
    assert qf["filter_max_year"] is None
    assert qf["filter_category"] == "person"
    assert qf["candidate_window"] >= 3
    assert qf["lexical_candidates"] == qf["fused_candidates"] == len(bm25.hits)
    assert qf["vector_candidates"] == 0

    for hit in bm25.hits:
        rf = hit.rank_features
        assert rf["rrf_lexical"] == 0.0 and rf["rrf_vector"] == 0.0
        assert rf["base_score"] == pytest.approx(rf["lexical_score"], rel=1e-5)
        assert rf["final_score"] == pytest.approx(rf["base_score"] * rf["rerank_multiplier"], rel=1e-5)
        assert hit.score == pytest.approx(rf["final_score"], rel=1e-6)

    hybrid = mini_env_client.search("Shirley Temple", mode="hybrid", top_k=3)
    assert hybrid.query_features["phrase_quoted"] is False
    assert hybrid.query_features["vector_candidates"] > 0
    for hit in hybrid.hits:
        rf = hit.rank_features
        assert rf["rrf_lexical"] > 0.0
        assert rf["base_score"] == pytest.approx(rf["rrf_lexical"] + rf["rrf_vector"], rel=1e-5)
        assert rf["final_score"] == pytest.approx(rf["base_score"] * rf["rerank_multiplier"], rel=1e-5)
        assert rf["title_matched_terms"] >= 0.0


def test_http_query_features_parity_and_legacy_omission(mini_env_client: InProcessClient) -> None:
    app = create_app(preloaded_client=mini_env_client)
    query = '"Shirley Temple" Chief of Protocol'
    with TestClient(app) as raw_client, HttpClient("http://testserver", http_client=raw_client) as remote:
        legacy = raw_client.post("/search", json={"query": query}).json()
        assert "query_features" not in legacy

        local = mini_env_client.search(query, mode="hybrid", filter_expr="year<=2000")
        single = remote.search(query, mode="hybrid", filter_expr="year<=2000")
        batch = remote.batch_search([query], modes=["hybrid"], filters=["year<=2000"])[0]

        assert single.query_features == batch.query_features == local.query_features
        assert single.hits == batch.hits == local.hits
        assert "query_features" not in format_search_obs(single)
        assert "rerank_multiplier" not in format_search_obs(single)


def test_rollout_and_pilot_persist_step_query_and_rank_features(
    tmp_path: Path,
    mini_env_client: InProcessClient,
) -> None:
    qa = {
        "id": "diag_1",
        "question": "What diplomatic post did Shirley Temple hold?",
        "answer": "Chief of Protocol",
        "gold_doc_ids": ["D002"],
    }

    def _scripted(_msgs: list[dict[str, str]], turn: int, _qa: dict[str, Any]) -> str:
        if turn == 0:
            return '<think>Search.</think><search mode="hybrid">"Shirley Temple" Protocol</search>'
        return '<think>Done.</think><answer cite="D002">Chief of Protocol</answer>'

    rec = run_multi_turn_rollout(mini_env_client, qa, _scripted, max_turns=3)
    assert len(rec.steps) == 1
    st = rec.steps[0]
    assert st["query_features"]["phrase"] == "shirley temple"
    assert st["query_features"]["phrase_quoted"] is True
    assert st["candidates_scored"] >= len(st["returned_doc_ids"])
    assert len(st["returned_scores"]) == len(st["returned_doc_ids"])
    assert len(st["returned_rank_features"]) == len(st["returned_doc_ids"])
    assert "rerank_multiplier" in st["returned_rank_features"][0]

    # Passing enriched step dicts directly to explain_trajectory (both local and HTTP) must work
    app = create_app(preloaded_client=mini_env_client)
    with TestClient(app) as raw_client, HttpClient("http://testserver", http_client=raw_client) as remote:
        assert remote.explain_trajectory(rec.steps, ["D002"], "Chief of Protocol") == (
            mini_env_client.explain_trajectory(rec.steps, ["D002"], "Chief of Protocol")
        )

    # Compact log serializer strips bulky raw query_vec arrays while noting vector dimension
    st_with_vec = {**st, "query_vec": [0.25, -0.5, 0.75]}
    compacted = compact_steps_for_log([st_with_vec])[0]
    assert "query_vec" not in compacted
    assert compacted["query_vec_dim"] == 3

    # Verify pilot evaluation persists enriched steps into records.jsonl
    qa_file = tmp_path / "qa.jsonl"
    qa_file.write_text(json.dumps(qa) + "\n", encoding="utf-8")
    out_dir = tmp_path / "pilot_out"

    def _mock_api(request: httpx.Request) -> httpx.Response:
        msgs = json.loads(request.content.decode("utf-8"))["messages"]
        text = _scripted(msgs, 0 if len(msgs) <= 2 else 1, qa)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            },
        )

    mock_http = httpx.Client(base_url="http://mock.local/v1", transport=httpx.MockTransport(_mock_api))
    policy = OpenAICompatiblePolicy(model="mock", api_key="k", http_client=mock_http)
    run_api_pilot(
        engine_cfg=EngineConfig(),
        qa_path=str(qa_file),
        out_dir=str(out_dir),
        num_questions=1,
        policy_override=policy,
        env_override=mini_env_client,
    )
    mock_http.close()

    saved = json.loads((out_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert len(saved["steps"]) == 1
    assert saved["steps"][0]["query_features"]["phrase"] == "shirley temple"
    assert "rerank_multiplier" in saved["steps"][0]["returned_rank_features"][0]
