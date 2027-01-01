"""Multi-benchmark corpus builder: HotpotQA (with 15% filter slice), 2WikiMultiHopQA OOD, MuSiQue OOD, and ZH OOD."""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from prismsearch.data.zh_ood import build_zh_ood_dataset
from prismsearch.utils.logging import get_logger
from prismsearch.utils.repro import get_project_root

logger = get_logger(__name__)
YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20[0-2]\d)\b")

ZH_OOD_DOCS, ZH_OOD_QA = build_zh_ood_dataset()


def infer_year(text: str) -> int:
    m = YEAR_RE.search(text)
    return int(m.group(1)) if m else 0


def infer_category(title: str, text: str) -> str:
    low = f"{title} {text[:180]}".lower()
    if any(k in low for k in ("film", "movie", "directed by", "screenplay", "box office")):
        return "film"
    if any(k in low for k in ("album", "band", "singer", "song", "musician", "composer")):
        return "music"
    if any(k in low for k in ("born", "politician", "actor", "actress", "writer", "footballer", "player")):
        return "person"
    if any(k in low for k in ("city", "county", "village", "river", "mountain", "located in", "capital of")):
        return "place"
    if any(k in low for k in ("company", "corporation", "university", "founded in", "organization")):
        return "org"
    return "general"


def normalize_title(title: str) -> str:
    return re.sub(r"\s+", " ", title.strip())


def _text_sig(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.md5(norm.encode("utf-8")).hexdigest()[:12]


def _augment_filter_disambiguation(
    qa_items: list[dict[str, Any]],
    doc_by_id: dict[str, dict[str, Any]],
    target_ratio: float = 0.15,
) -> int:
    """Enrich ~15% of eligible training/dev questions with Hop-1 year+category scope hints."""
    if target_ratio <= 0.0 or not qa_items:
        return 0
    target_count = int(round(len(qa_items) * target_ratio))
    augmented = 0
    stride = max(1, int(round(1.0 / target_ratio)))

    for idx, item in enumerate(qa_items):
        if augmented >= target_count:
            break
        if idx % stride != 0 and augmented + (len(qa_items) - idx) > target_count:
            continue
        hop1_id = item["gold_doc_ids"][0]
        doc = doc_by_id.get(hop1_id)
        if not doc:
            continue
        yr = int(doc.get("year", 0))
        cat = str(doc.get("category", "general"))
        if yr < 1850 or cat == "general":
            continue
        item["question"] = f"Focusing on the {yr} {cat} record, {item['question']}"
        item["filter_hint"] = f"year>={yr};type={cat}"
        augmented += 1
    return augmented


def musique_hop_bucket(row_id: str) -> str:
    """Group MuSiQue IDs (e.g. '2hop__...', '3hop1__...', '4hop2__...') into coarse hop strata."""
    prefix = row_id.split("__", 1)[0] if "__" in row_id else ""
    for hop in ("2hop", "3hop", "4hop"):
        if prefix.startswith(hop):
            return hop
    return "other"


def select_stratified_musique_rows(
    raw_rows: list[dict[str, Any]],
    train_q_norm: set[str],
    target_size: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample MuSiQue rows proportionally across 2-hop, 3-hop, and 4-hop strata."""
    if target_size <= 0:
        return []

    bucket_order = ("2hop", "3hop", "4hop", "other")
    buckets: dict[str, list[dict[str, Any]]] = {b: [] for b in bucket_order}

    for row in raw_rows:
        if not row.get("answerable", True):
            continue
        q_str = str(row.get("question", "")).strip()
        if not q_str or re.sub(r"\s+", " ", q_str.lower()) in train_q_norm:
            continue
        sup_titles = {
            normalize_title(str(p.get("title", "")))
            for p in row.get("paragraphs", [])
            if p.get("is_supporting")
            and normalize_title(str(p.get("title", "")))
            and str(p.get("paragraph_text", "")).strip()
        }
        if len(sup_titles) < 2:
            continue
        b = musique_hop_bucket(str(row.get("id", "")))
        buckets[b].append(row)

    rng = random.Random(seed)
    for b in bucket_order:
        rng.shuffle(buckets[b])

    active = [b for b in bucket_order if buckets[b]]
    total_avail = sum(len(buckets[b]) for b in active)
    if total_avail == 0:
        return []
    if total_avail <= target_size:
        return [row for b in active for row in buckets[b]]

    exact = {b: target_size * len(buckets[b]) / total_avail for b in active}
    if target_size < len(active):
        ranked = sorted(active, key=lambda b: (-exact[b], b))
        chosen_buckets = set(ranked[:target_size])
        return [buckets[b][0] for b in active if b in chosen_buckets]

    quotas = {b: max(1, min(len(buckets[b]), int(exact[b]))) for b in active}
    while sum(quotas.values()) > target_size:
        over = sorted(
            (b for b in active if quotas[b] > 1),
            key=lambda b: (exact[b] - quotas[b], b),
        )
        quotas[over[0]] -= 1

    while sum(quotas.values()) < target_size:
        under = sorted(
            (b for b in active if quotas[b] < len(buckets[b])),
            key=lambda b: (-(exact[b] - quotas[b]), b),
        )
        quotas[under[0]] += 1

    selected: list[dict[str, Any]] = []
    for b in active:
        selected.extend(buckets[b][: quotas[b]])
    # Interleave strata deterministically so any prefix slice [:num_questions] stays stratified.
    rng.shuffle(selected)
    return selected


def prepare_hotpotqa_dataset(
    raw_dir: Path | None = None,
    out_dir: Path | None = None,
    max_train: int = 12000,
    dev_size: int = 1000,
    test_size: int = 1000,
    ood_2wiki_size: int = 500,
    ood_musique_size: int = 500,
    filter_aug_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, int]:
    """Build unified deduplicated passage corpus and zero-overlap train/dev/test/OOD splits."""
    root = get_project_root()
    raw = raw_dir or (root / "data/raw")
    out = out_dir or (root / "data/processed")
    out.mkdir(parents=True, exist_ok=True)

    val_tbl = pq.read_table(raw / "validation-00000-of-00001.parquet").to_pylist()
    train_tbl = pq.read_table(raw / "train-00000-of-00002.parquet").to_pylist()
    logger.info("Loaded HotpotQA rows: train=%d, validation=%d", len(train_tbl), len(val_tbl))

    title_to_doc: dict[str, dict[str, Any]] = {}
    doc_by_id: dict[str, dict[str, Any]] = {}
    title_sig_to_id: dict[tuple[str, str], str] = {}

    def _register_hotpot_doc(nt: str, text: str) -> str:
        if nt not in title_to_doc:
            did = f"D{len(doc_by_id) + 1:06d}"
            rec = {
                "doc_id": did,
                "title": nt,
                "text": text,
                "year": infer_year(text),
                "category": infer_category(nt, text),
            }
            title_to_doc[nt] = rec
            doc_by_id[did] = rec
            title_sig_to_id[(nt, _text_sig(text))] = did
        return str(title_to_doc[nt]["doc_id"])

    def _register_ood_doc(nt: str, text: str, prefix: str, counter: list[int]) -> str:
        sig = _text_sig(text)
        if (nt, sig) in title_sig_to_id:
            return title_sig_to_id[(nt, sig)]
        existing = title_to_doc.get(nt)
        if existing is not None and text[:120].lower() in existing["text"].lower():
            title_sig_to_id[(nt, sig)] = str(existing["doc_id"])
            return str(existing["doc_id"])
        counter[0] += 1
        did = f"{prefix}{counter[0]:06d}"
        rec = {
            "doc_id": did,
            "title": nt,
            "text": text,
            "year": infer_year(text),
            "category": infer_category(nt, text),
        }
        if nt not in title_to_doc:
            title_to_doc[nt] = rec
        doc_by_id[did] = rec
        title_sig_to_id[(nt, sig)] = did
        return did

    def ingest_hotpot(rows: list[dict[str, Any]], max_rows: int | None = None) -> list[dict[str, Any]]:
        qa_items: list[dict[str, Any]] = []
        limit = len(rows) if max_rows is None else min(len(rows), max_rows)
        for row in rows[:limit]:
            ctx = row["context"]
            local_ids: dict[str, str] = {}
            for t, sents in zip(ctx["title"], ctx["sentences"], strict=False):
                nt = normalize_title(t)
                text = " ".join(s.strip() for s in sents if s and s.strip())
                if not nt or not text:
                    continue
                local_ids[nt] = _register_hotpot_doc(nt, text)

            sf = row["supporting_facts"]
            gold_titles = list(dict.fromkeys(normalize_title(t) for t in sf["title"]))
            gold_doc_ids = [local_ids[t] for t in gold_titles if t in local_ids]
            if len(gold_doc_ids) < 2:
                continue
            qa_items.append(
                {
                    "id": str(row["id"]),
                    "question": row["question"].strip(),
                    "answer": row["answer"].strip(),
                    "type": row.get("type", "bridge"),
                    "level": row.get("level", "medium"),
                    "gold_doc_ids": gold_doc_ids,
                    "gold_titles": gold_titles,
                }
            )
        return qa_items

    val_qa = ingest_hotpot(val_tbl)
    train_qa = ingest_hotpot(train_tbl, max_rows=max_train + 500)[:max_train]
    dev_qa = val_qa[:dev_size]
    test_qa = val_qa[dev_size : dev_size + test_size]

    held_out_q_norm = {re.sub(r"\s+", " ", x["question"].strip().lower()) for x in (dev_qa + test_qa)}
    train_qa = [
        x for x in train_qa if re.sub(r"\s+", " ", x["question"].strip().lower()) not in held_out_q_norm
    ]

    # 2WikiMultiHopQA Held-Out OOD split (never enters train_qa)
    ood_2wiki_qa: list[dict[str, Any]] = []
    two_wiki_path = raw / "2wikimultihopqa_dev.parquet"
    if two_wiki_path.exists() and ood_2wiki_size > 0:
        w_rows = pq.read_table(two_wiki_path).to_pylist()
        w_cnt = [0]
        train_q_norm = {re.sub(r"\s+", " ", x["question"].strip().lower()) for x in train_qa}
        for row in w_rows:
            if len(ood_2wiki_qa) >= ood_2wiki_size:
                break
            q_str = str(row["question"]).strip()
            if re.sub(r"\s+", " ", q_str.lower()) in train_q_norm:
                continue
            ctx_list = json.loads(row["context"]) if isinstance(row["context"], str) else row["context"]
            sf_list = (
                json.loads(row["supporting_facts"])
                if isinstance(row["supporting_facts"], str)
                else row["supporting_facts"]
            )
            local_ids: dict[str, str] = {}
            for entry in ctx_list:
                nt = normalize_title(str(entry[0]))
                sents = entry[1]
                text = " ".join(str(s).strip() for s in sents if s and str(s).strip())
                if not nt or not text:
                    continue
                local_ids[nt] = _register_ood_doc(nt, text, "W", w_cnt)
            gold_titles = list(dict.fromkeys(normalize_title(str(x[0])) for x in sf_list))
            gold_doc_ids = [local_ids[t] for t in gold_titles if t in local_ids]
            if len(gold_doc_ids) < 2:
                continue
            ood_2wiki_qa.append(
                {
                    "id": f"2wiki_{row['_id']}",
                    "question": q_str,
                    "answer": str(row["answer"]).strip(),
                    "type": str(row.get("type", "compositional")),
                    "level": "hard",
                    "gold_doc_ids": gold_doc_ids,
                    "gold_titles": gold_titles,
                }
            )

    # MuSiQue-Ans 2-4 hop Held-Out OOD split (stratified across 2hop/3hop/4hop; never enters train_qa)
    ood_musique_qa: list[dict[str, Any]] = []
    musique_path = raw / "musique_ans_v1.0_dev.jsonl"
    if musique_path.exists() and ood_musique_size > 0:
        m_cnt = [0]
        train_q_norm = {re.sub(r"\s+", " ", x["question"].strip().lower()) for x in train_qa}
        with musique_path.open("r", encoding="utf-8") as fh:
            raw_musique = [json.loads(line) for line in fh if line.strip()]
        sampled_musique = select_stratified_musique_rows(
            raw_musique, train_q_norm, ood_musique_size, seed=seed
        )
        for row in sampled_musique:
            q_str = str(row["question"]).strip()
            gold_doc_ids = []
            gold_titles = []
            for para in row.get("paragraphs", []):
                nt = normalize_title(str(para.get("title", "")))
                text = str(para.get("paragraph_text", "")).strip()
                if not nt or not text:
                    continue
                did = _register_ood_doc(nt, text, "M", m_cnt)
                if para.get("is_supporting") and did not in gold_doc_ids:
                    gold_doc_ids.append(did)
                    gold_titles.append(nt)
            if len(gold_doc_ids) < 2:
                continue
            hop_tag = str(row["id"]).split("__")[0] if "__" in str(row["id"]) else "multihop"
            ood_musique_qa.append(
                {
                    "id": f"musique_{row['id']}",
                    "question": q_str,
                    "answer": str(row["answer"]).strip(),
                    "type": hop_tag,
                    "level": "hard",
                    "gold_doc_ids": gold_doc_ids,
                    "gold_titles": gold_titles,
                }
            )

    train_aug = _augment_filter_disambiguation(train_qa, doc_by_id, target_ratio=filter_aug_ratio)
    dev_aug = _augment_filter_disambiguation(dev_qa, doc_by_id, target_ratio=filter_aug_ratio)

    all_docs = list(doc_by_id.values()) + ZH_OOD_DOCS
    all_doc_ids = {d["doc_id"] for d in all_docs}
    for split_name, split_items in (
        ("train_qa", train_qa),
        ("dev_qa", dev_qa),
        ("test_qa", test_qa),
        ("ood_2wiki_qa", ood_2wiki_qa),
        ("ood_musique_qa", ood_musique_qa),
        ("zh_ood_qa", ZH_OOD_QA),
    ):
        for item in split_items:
            missing = [g for g in item["gold_doc_ids"] if g not in all_doc_ids]
            if missing:
                raise RuntimeError(f"Split {split_name} item {item['id']} missing gold docs: {missing}")

    def _dump(path: Path, items: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    _dump(out / "corpus.jsonl", all_docs)
    _dump(out / "train_qa.jsonl", train_qa)
    _dump(out / "dev_qa.jsonl", dev_qa)
    _dump(out / "test_qa.jsonl", test_qa)
    _dump(out / "ood_2wiki_qa.jsonl", ood_2wiki_qa)
    _dump(out / "ood_musique_qa.jsonl", ood_musique_qa)
    _dump(out / "zh_ood_qa.jsonl", ZH_OOD_QA)

    summary = {
        "corpus_docs": len(all_docs),
        "train_qa": len(train_qa),
        "train_filter_augmented": train_aug,
        "dev_qa": len(dev_qa),
        "dev_filter_augmented": dev_aug,
        "test_qa": len(test_qa),
        "ood_2wiki_qa": len(ood_2wiki_qa),
        "ood_musique_qa": len(ood_musique_qa),
        "zh_ood_qa": len(ZH_OOD_QA),
    }
    logger.info("Prepared multi-benchmark corpus and QA splits: %s", summary)
    return summary
