"""Unicode entity folding across tokenization, phrase ranking, snippets, and attribution."""

from __future__ import annotations

import struct
import unicodedata
import zlib
from pathlib import Path

import pytest

from prismsearch.engine import _core
from prismsearch.env.client import InProcessClient


@pytest.mark.parametrize(
    ("doc_title", "doc_text", "query"),
    [
        ("Pokémon", "Pokémon debuted on the Game Boy in 1996.", "Pokemon"),
        ("Pokemon", "Pokemon debuted on the Game Boy in 1996.", unicodedata.normalize("NFD", "Pokémon")),
        ("Antonín Dvořák", "Czech composer of the New World Symphony.", "antonin dvorak"),
        ("Zürich & São Paulo", "Direct flights connect Zürich with São Paulo.", "zurich sao paulo"),
        ("Łódź & Straße", "Historic textiles in Łódź along Piotrkowska Straße.", "lodz strasse"),
        ("Běijīng Opera", "Traditional theatre from Běijīng.", "beijing opera"),
        ("ＧＰＴ－４与Ｃ＋＋", "支持全角标识Ｃ＃和ＧＰＴ－４引擎。", "GPT-4 C++ C#"),
    ],
)
def test_latin_diacritics_nfd_and_fullwidth_match_both_ways(
    doc_title: str, doc_text: str, query: str
) -> None:
    engine = _core.SearchEngine()
    engine.add_document("target", doc_title, doc_text)
    engine.add_document("distractor", "General Archive", "Unrelated historical notes.")
    engine.build_index(True)

    bm25 = engine.search(query, mode="bm25", top_k=2)
    assert bm25.hits and bm25.hits[0].doc_id == "target"
    hybrid = engine.search(query, mode="hybrid", top_k=2)
    assert hybrid.hits and hybrid.hits[0].doc_id == "target"


def test_cjk_punctuation_and_corner_quotes_in_phrase_reranking() -> None:
    engine = _core.SearchEngine(phrase_boost=1.0)
    engine.add_document("exact", "复仇者联盟：终局之战", "漫威电影宇宙作品。")
    engine.add_document("scattered", "影视盘点", "复仇者联盟系列迎来了终局之战。")
    engine.add_document("dot", "卡尔·萨根", "美国天文学家与科普作家。")
    engine.build_index(False)

    rsp = engine.search("「复仇者联盟 终局之战」导演", top_k=2)
    assert rsp.hits[0].doc_id == "exact"
    assert rsp.hits[0].rank_features["exact_title"] == 1.0

    dot_rsp = engine.search("卡尔 萨根", top_k=2)
    assert dot_rsp.hits[0].doc_id == "dot"
    assert dot_rsp.hits[0].rank_features["exact_title"] == 1.0


def test_cjk_extension_ideographs_and_focus_window_on_accented_entities() -> None:
    # Include CJK Extension A (U+3400+) and Extension B (4-byte U+20000+) plus accented Latin
    long_mixed = "背景介绍" * 25 + "作曲家Antonín Dvořák在𠀀㻑音乐厅首演" + "后续报道" * 25
    engine = _core.SearchEngine()
    engine.add_document("D1", "音乐史", long_mixed)
    engine.build_index(False)

    rsp = engine.search("dvorak 𠀀㻑", summary_words=10)
    assert rsp.hits and rsp.hits[0].doc_id == "D1"
    assert "Antonín Dvořák" in rsp.hits[0].snippet
    assert "𠀀㻑" in rsp.hits[0].snippet


def test_explain_attribution_verifies_accented_and_punctuated_spans() -> None:
    engine = _core.SearchEngine()
    engine.add_document("D1", "卡尔·萨根", "代表作《暗淡蓝点》，探讨人类在宇宙中的位置。")
    engine.add_document("D2", "Symphony No. 9", "Composed by Antonín Dvořák in 1893.")
    engine.build_index(False)
    client = InProcessClient(engine)

    steps = [
        {
            "action": "search",
            "query": "New World Symphony",
            "returned_doc_ids": ["D2"],
            "returned_snippets": ["Composed by Antonín Dvořák in 1893."],
        }
    ]
    res = client.explain_trajectory(steps, ["D2"], "Antonin Dvorak")
    assert res.root_cause == "E5_REASON_HALLUCINATION"
    assert res.doc_traces[0]["answer_in_snippet"] is True

    zh_steps = [
        {
            "action": "read",
            "doc_id": "D1",
            "returned_doc_ids": ["D1"],
            "returned_snippets": ["代表作《暗淡蓝点》"],
        }
    ]
    zh_res = client.explain_trajectory(zh_steps, ["D1"], "《暗淡蓝点》")
    assert zh_res.root_cause == "E5_REASON_HALLUCINATION"
    assert zh_res.doc_traces[0]["answer_in_snippet"] is True


def test_legacy_unfolded_v3_snapshot_auto_migrates_unicode_postings(tmp_path: Path) -> None:

    engine = _core.SearchEngine()
    engine.add_document("D1", "Pokémon", "Antonín Dvořák")
    engine.build_index(False)
    snap = tmp_path / "legacy_v3.psidx"
    engine.save_index(str(snap))

    # Flip flag bit 0x04 off (simulating a pre-Unicode PRISM003 snapshot) and recompute CRC32
    raw = bytearray(snap.read_bytes())
    # Layout: magic(8) + ver(4) + vec_dim(8) + ivf_nlist(8) + ivf_nlist_eff(8) + avgdl(8) = offset 44 for flags(1)
    assert raw[:8] == b"PRISM003"
    assert raw[44] & 4
    raw[44] &= ~4
    new_crc = zlib.crc32(bytes(raw[12:-4])) & 0xFFFFFFFF
    raw[-4:] = struct.pack("<I", new_crc)
    snap.write_bytes(bytes(raw))

    reloaded = _core.SearchEngine()
    reloaded.load_index(str(snap))
    hits = reloaded.search("pokemon dvorak").hits
    assert hits and hits[0].doc_id == "D1"


def test_focus_window_never_starts_on_detached_nfd_combining_mark() -> None:
    nfd_prefix = unicodedata.normalize("NFD", "Café") * 12
    text = nfd_prefix + "核心词Orbit9命中" + "后续内容" * 12
    engine = _core.SearchEngine()
    engine.add_document("D1", "测试", text)
    engine.build_index(False)

    snippet = engine.search("orbit9", summary_words=6).hits[0].snippet
    assert "Orbit9" in snippet
    assert not unicodedata.combining(snippet[0])
