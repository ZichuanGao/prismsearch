"""Concurrency guarantees for read-only trajectory replay."""

from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from prismsearch.engine import _core
from prismsearch.env.client import ExplainResultDTO, InProcessClient, SearchHitDTO


def test_explain_releases_gil(mini_env_client: InProcessClient) -> None:
    step = _core.TrajectoryStep()
    step.action, step.mode, step.query = "search", "hybrid", "Shirley Temple"
    step.filter = "year>=2024"
    steps = [step] * 256
    replay = mini_env_client.engine.explain_trajectory
    start = threading.Event()
    progressed = threading.Event()

    def probe() -> None:
        start.wait()
        progressed.set()

    worker = threading.Thread(target=probe)
    worker.start()
    previous = sys.getswitchinterval()
    try:
        # Suppress ordinary bytecode handoffs. Only native replay should let
        # the waiting thread run. Repeat to tolerate a delayed OS wake-up.
        sys.setswitchinterval(5.0)
        start.set()
        for _ in range(16):
            result = replay(steps, ["D002"], "actress")
            if progressed.is_set():
                break
        else:
            raise AssertionError("Python worker could not run during native replay")
    finally:
        sys.setswitchinterval(previous)
        start.set()
        worker.join()

    assert result.root_cause == "E2_FILTER_CUT"
    assert result.doc_traces[0].best_unfiltered_rank == 1


def test_concurrent_replay_matches_serial_results(mini_env_client: InProcessClient) -> None:
    def replay(
        query: str, mode: str, doc_id: str, answer: str
    ) -> tuple[list[SearchHitDTO], ExplainResultDTO]:
        hits = mini_env_client.search(query, mode=mode).hits
        step = {
            "action": "search",
            "query": query,
            "mode": mode,
            "returned_doc_ids": [hit.doc_id for hit in hits],
            "returned_snippets": [hit.snippet for hit in hits],
        }
        return hits, mini_env_client.explain_trajectory([step], [doc_id], answer)

    cases = [
        ("Shirley Temple", "hybrid", "D002", "actress"),
        ("上海世博中心", "bm25", "ZH0003", "浦东新区"),
    ]
    expected = [replay(*case) for case in cases]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(replay, *case) for case in cases * 8]
        assert [future.result() for future in futures] == expected * 8
