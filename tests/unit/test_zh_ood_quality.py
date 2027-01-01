"""Quality invariants for Chinese temporal/category OOD multi-hop dataset."""

from __future__ import annotations

from typing import Any

from prismsearch.data.zh_ood import build_zh_ood_dataset


def _matches_filter_hint(doc: dict[str, Any], flt: str) -> bool:
    if not flt:
        return True
    for part in flt.split(";"):
        clause = part.strip()
        if not clause:
            continue
        if clause.startswith("year>="):
            if int(doc["year"]) < int(clause[6:]):
                return False
        elif clause.startswith("year<="):
            if int(doc["year"]) > int(clause[6:]):
                return False
        elif clause.startswith("year="):
            if int(doc["year"]) != int(clause[5:]):
                return False
        elif clause.startswith("type=") and str(doc["category"]) != clause[5:]:
            return False
    return True


def test_zh_ood_filter_hints_and_causal_multihop_chains() -> None:
    docs, qas = build_zh_ood_dataset()
    doc_by_id = {d["doc_id"]: d for d in docs}
    assert len(docs) >= 280
    assert len(qas) == 76

    for qa in qas:
        gids = qa["gold_doc_ids"]
        assert len(gids) >= 2
        for gid in gids:
            assert gid in doc_by_id
        hop1 = doc_by_id[gids[0]]
        last_hop = doc_by_id[gids[-1]]
        assert _matches_filter_hint(hop1, qa.get("filter_hint", "")), (
            f"{qa['id']} filter_hint={qa.get('filter_hint')} incompatible with hop1={hop1['doc_id']}"
        )
        assert qa["answer"] in last_hop["text"], f"{qa['id']} answer missing from terminal gold doc"
        if int(qa["id"].split("_")[1]) >= 5:
            assert qa["answer"] not in hop1["text"], f"{qa['id']} has 1-hop shortcut in hop1"
