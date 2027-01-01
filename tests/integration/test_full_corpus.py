"""Full-corpus integration test covering snapshot cold load, ZH OOD, and self-evolution."""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from prismsearch.config import EngineConfig, load_yaml_config, resolve_path
from prismsearch.env.client import InProcessClient
from prismsearch.evolution.curriculum import (
    analyze_pass_at_g,
    export_active_curriculum,
    strip_diagnostic_hint_for_rft,
)
from prismsearch.rlvr.rollout import run_multi_turn_rollout


@pytest.mark.slow
def test_snapshot_zh_ood_and_self_evolution(tmp_path: Path) -> None:
    cfg = load_yaml_config("configs/env.yaml", EngineConfig)
    if not resolve_path(cfg.corpus_path).exists():
        pytest.skip("Full corpus not present")

    # Never reuse or overwrite the working engine snapshot.
    cfg.snapshot_path = str(tmp_path / "corpus.psidx")
    with resolve_path(cfg.corpus_path).open("rb") as stream:
        expected_docs = sum(1 for line in stream if line.strip())
    assert expected_docs > 0
    InProcessClient.from_config(cfg, auto_save_snapshot=True)
    assert resolve_path(cfg.snapshot_path).exists()

    t0 = time.perf_counter()
    client = InProcessClient.from_config(cfg)
    cold_sec = time.perf_counter() - t0
    assert client.stats()["doc_count"] == expected_docs
    assert cold_sec < 3.0, f"Snapshot cold load exceeded threshold: {cold_sec:.2f}s"

    zh_qa = [
        json.loads(line)
        for line in resolve_path("data/processed/zh_ood_qa.jsonl").open("r", encoding="utf-8")
    ]
    zh_scripts: dict[str, list[str]] = {
        "zh_01": [
            '<think>查2024上海宣言场馆。</think><search mode="bm25" filter="year>=2024">人工智能全球治理上海宣言 世博中心</search>',
            '<think>查上海世博中心行政区。</think><search mode="bm25">上海世博中心 行政区</search>',
            '<think>确认浦东新区。</think><answer cite="ZH0001,ZH0003">浦东新区</answer>',
        ],
        "zh_02": [
            '<think>查DeepSeek-R1公司总部。</think><search mode="bm25" filter="year>=2025">DeepSeek-R1 GRPO 总部</search>',
            '<think>查2023杭州亚运会主体育场。</think><search mode="bm25" filter="year>=2023">杭州亚运会 主体育场</search>',
            '<think>按场馆名称检索。</think><search mode="bm25">杭州奥体中心体育场</search>',
            '<think>精读ZH0008。</think><read doc_id="ZH0008">俗称 大莲花</read>',
            '<think>俗称大莲花。</think><answer cite="ZH0005,ZH0007,ZH0008">大莲花</answer>',
        ],
        "zh_03": [
            '<think>查2025政府工作报告。</think><search mode="bm25" filter="year>=2025">政府工作报告 具身智能</search>',
            '<think>查2024具身智能世博中心。</think><search mode="bm25" filter="year>=2024">具身智能 世博中心</search>',
            '<think>上海。</think><answer cite="ZH0002,ZH0001">上海</answer>',
        ],
        "zh_04": [
            '<think>查2023杭州亚运会主体育场。</think><search mode="bm25" filter="year>=2023">2023年杭州亚运会 主体育场</search>',
            '<think>查设计座位数。</think><search mode="bm25" filter="year>=2019">杭州奥体中心体育场 设计座位数</search>',
            '<think>80800。</think><answer cite="ZH0007,ZH0008">80800</answer>',
        ],
    }
    by_id = {item["id"]: item for item in zh_qa}
    assert len(by_id) == len(zh_qa)
    assert zh_scripts.keys() <= by_id.keys()
    # Check every QA reference. Only the four scripted cases have predefined actions.
    for item in zh_qa:
        for doc_id in item["gold_doc_ids"]:
            assert client.read_doc(doc_id).found
    for qid, sc in zh_scripts.items():
        item = by_id[qid]

        def _zh_pol(
            _m: list[dict[str, str]],
            t: int,
            _qa: dict[str, Any],
            s: list[str] = sc,
        ) -> str:
            return s[min(t, len(s) - 1)]

        rec = run_multi_turn_rollout(client, item, _zh_pol, max_turns=5)
        assert rec.reward is not None and rec.reward.em == 1.0 and rec.reward.r_ev == 1.0

    dev_qa = [
        json.loads(line) for line in resolve_path("data/processed/dev_qa.jsonl").open("r", encoding="utf-8")
    ][:50]
    doc_titles: dict[str, str] = {}
    for item in dev_qa:
        for gid, title in zip(item["gold_doc_ids"], item.get("gold_titles", []), strict=False):
            doc_titles[gid] = title

    grouped: dict[str, list[dict[str, Any]]] = {}
    for qi, item in enumerate(dev_qa):
        qid = item["id"]
        gids = item["gold_doc_ids"]
        titles = [doc_titles.get(g, item["question"][:20]) for g in gids]
        grouped[qid] = []
        bucket = qi % 10
        for g_idx in range(8):
            ok = (g_idx < 7) if bucket < 2 else ((g_idx < (1 + qi % 4)) if bucket < 7 else False)

            def _make_pol(
                succeed: bool,
                ts: list[str],
                gs: list[str],
                ans: str,
            ) -> Callable[[list[dict[str, str]], int, dict[str, Any]], str]:
                def _pol(_m: list[dict[str, str]], turn: int, _qa: dict[str, Any]) -> str:
                    if succeed:
                        if turn < min(2, len(ts)):
                            return f'<think>Hop {turn + 1}.</think><search mode="bm25">{ts[turn]}</search>'
                        return f'<think>Answer.</think><answer cite="{",".join(gs)}">{ans}</answer>'
                    if turn == 0:
                        return '<think>Bad query.</think><search mode="bm25">unrelated_xyzzy_miss</search>'
                    return '<think>Guess.</think><answer cite="">wrong</answer>'

                return _pol

            rec = run_multi_turn_rollout(
                client, item, _make_pol(ok, titles, gids, item["answer"]), max_turns=4
            )
            grouped[qid].append(
                {
                    "qid": rec.qid,
                    "question": rec.question,
                    "gold_answer": rec.gold_answer,
                    "gold_doc_ids": rec.gold_doc_ids,
                    "reward": dataclasses.asdict(rec.reward) if rec.reward else {},
                    "explain": rec.explain,
                }
            )

    analysis = analyze_pass_at_g(grouped)
    assert (
        analysis["mastered_count"] > 0 and analysis["frontier_count"] > 0 and analysis["deadlocked_count"] > 0
    )

    for d_entry in analysis["deadlocked"]:
        orig = next(x for x in dev_qa if x["id"] == d_entry["qid"])
        ts = [doc_titles.get(g, "") for g in orig["gold_doc_ids"]]
        gs = orig["gold_doc_ids"]

        def _unlock(
            _m: list[dict[str, str]],
            turn: int,
            _qa: dict[str, Any],
            tlist: list[str] = ts,
            glist: list[str] = gs,
            ans: str = str(orig["answer"]),
        ) -> str:
            if turn < min(2, len(tlist)):
                return (
                    f'<think>Search entity hop {turn + 1}.</think><search mode="bm25">{tlist[turn]}</search>'
                )
            return f'<think>Verified.</think><answer cite="{",".join(glist)}">{ans}</answer>'

        u_rec = run_multi_turn_rollout(
            client, orig, _unlock, max_turns=4, diagnostic_hint=d_entry["diagnostic_hint"]
        )
        cleaned, is_clean, _ = strip_diagnostic_hint_for_rft(u_rec.messages, strict_think_check=True)
        assert is_clean and all("Offline Diagnostic Hint" not in m["content"] for m in cleaned)

    r2_n = export_active_curriculum(analysis, tmp_path / "curriculum.jsonl")
    assert 0 < r2_n < len(dev_qa)
