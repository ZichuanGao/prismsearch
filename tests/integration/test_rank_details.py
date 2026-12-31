"""Ranking diagnostics are available to clients without changing the agent observation."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from prismsearch.config import EngineConfig
from prismsearch.env.client import HttpClient, InProcessClient
from prismsearch.env.server import create_app
from prismsearch.rlvr.protocol import format_search_obs


def test_rank_details_http_parity(mini_env_client: InProcessClient) -> None:
    app = create_app(preloaded_client=mini_env_client)
    query = "Shirley Temple"
    with TestClient(app) as client, HttpClient("http://testserver", http_client=client) as remote:
        # Existing consumers that construct their DTO with **hit must keep working.
        legacy = client.post("/search", json={"query": query}).json()
        assert "rank_features" not in legacy["hits"][0]
        old_batch = client.post("/batch_search", json={"queries": [query]}).json()
        assert "rank_features" not in old_batch["results"][0]["hits"][0]
        local = mini_env_client.search(query, mode="hybrid")
        single = remote.search(query, mode="hybrid")
        batch = remote.batch_search([query], modes=["hybrid"])
        assert single.hits == batch[0].hits == local.hits
        features = local.hits[0].rank_features
        required = {"lexical_rank", "vector_rank", "title_coverage", "phrase_match", "base_score"}
        assert required <= features.keys()
        assert features["final_score"] == local.hits[0].score
        assert format_search_obs(single) == format_search_obs(local)
        assert "lexical_rank" not in format_search_obs(single)

        steps = [{"action": "search", "mode": "bm25", "query": query, "filter": "year>=2024"}]
        trace = remote.explain_trajectory(steps, ["D002"], "actress")
        assert trace == mini_env_client.explain_trajectory(steps, ["D002"], "actress")
        assert trace.doc_traces[0]["deep_unfiltered_rank"] > 0
        assert trace.doc_traces[0]["deep_filtered_rank"] == -1


def test_legacy_search_response() -> None:
    hit = {"doc_id": "D1", "title": "Title", "snippet": "Text", "score": 1.0}
    response = HttpClient._parse_search({"hits": [hit]})
    assert response.hits[0].rank_features == {}


def test_rank_settings_survive_snapshot_rebuild(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        '{"doc_id":"D1","title":"Shirley Temple","text":"American actress"}\n', encoding="utf-8"
    )
    snapshot = tmp_path / "index.psidx"
    cfg = EngineConfig(
        corpus_path=str(corpus), snapshot_path=str(snapshot), build_vectors=False, phrase_boost=2.0
    )
    expected = InProcessClient.from_config(cfg).search("Shirley Temple")
    snapshot.write_bytes(b"invalid snapshot")
    actual = InProcessClient.from_config(cfg).search("Shirley Temple")
    assert actual.hits == expected.hits
    cfg.phrase_boost = 0.0
    assert InProcessClient.from_config(cfg).search("Shirley Temple").hits[0].score < actual.hits[0].score


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("title_weight", 0.0),
        ("phrase_boost", -1.0),
        ("hash_rrf_weight", float("nan")),
        ("dense_rrf_weight", float("inf")),
        ("title_weight", 10.1),
    ],
)
def test_invalid_rank_settings(name: str, value: float) -> None:
    with pytest.raises(ValidationError):
        EngineConfig.model_validate({name: value})
