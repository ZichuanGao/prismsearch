"""Stratified 2/3/4-hop sampling for MuSiQue OOD dataset construction."""

from __future__ import annotations

from collections import Counter
from typing import Any

from prismsearch.data.hotpotqa import musique_hop_bucket, select_stratified_musique_rows


def _make_musique_row(
    prefix: str, idx: int, *, answerable: bool = True, n_support: int = 2
) -> dict[str, Any]:
    paras = [
        {
            "title": f"Entity_{prefix}_{idx}_{p}",
            "paragraph_text": f"Supporting fact {p} for {prefix} item {idx}.",
            "is_supporting": p < n_support,
        }
        for p in range(max(3, n_support + 1))
    ]
    return {
        "id": f"{prefix}__item_{idx}",
        "question": f"Who connects chain {prefix} number {idx}?",
        "answer": f"Answer_{idx}",
        "answerable": answerable,
        "paragraphs": paras,
    }


def test_stratified_musique_sampling_covers_all_hop_strata_even_when_sorted() -> None:
    # Mimic raw musique_ans_v1.0_dev.jsonl where all 2-hop items appear first
    raw_sorted = (
        [_make_musique_row("2hop", i) for i in range(100)]
        + [_make_musique_row("3hop1", i) for i in range(60)]
        + [_make_musique_row("4hop2", i) for i in range(40)]
        + [_make_musique_row("2hop", 999, answerable=False)]
        + [_make_musique_row("3hop1", 998, n_support=1)]
    )
    train_overlap = {"who connects chain 2hop number 0?"}

    sampled_a = select_stratified_musique_rows(raw_sorted, train_overlap, target_size=40, seed=42)
    sampled_b = select_stratified_musique_rows(raw_sorted, train_overlap, target_size=40, seed=42)

    assert len(sampled_a) == 40
    # Deterministic across runs
    assert [r["id"] for r in sampled_a] == [r["id"] for r in sampled_b]
    # Overlap, unanswerable, and <2 supporting-doc items must be excluded
    ids = {r["id"] for r in sampled_a}
    assert "2hop__item_0" not in ids
    assert "2hop__item_999" not in ids
    assert "3hop1__item_998" not in ids

    counts = Counter(musique_hop_bucket(r["id"]) for r in sampled_a)
    # Proportional to 99 : 60 : 40 -> ~20 : 12 : 8
    assert counts["2hop"] == 20
    assert counts["3hop"] == 12
    assert counts["4hop"] == 8

    # Prefix slices used by `prismsearch eval --num-questions K` must also cover multiple hop strata.
    prefix_counts = Counter(musique_hop_bucket(r["id"]) for r in sampled_a[:15])
    assert len(prefix_counts) >= 2 and prefix_counts["2hop"] < 15
