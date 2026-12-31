"""Deduplicated HotpotQA corpus builder with temporal/category metadata and Chinese OOD split."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from prismsearch.utils.logging import get_logger
from prismsearch.utils.repro import get_project_root

logger = get_logger(__name__)
YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20[0-2]\d)\b")

ZH_OOD_DOCS: list[dict[str, Any]] = [
    {
        "doc_id": "ZH0001",
        "title": "2024年世界人工智能大会",
        "text": "2024年7月，世界人工智能大会在上海世博中心举办。会议发布了《人工智能全球治理上海宣言》，重点讨论了具身智能与大模型开源生态。主办城市为上海。",
        "year": 2024,
        "category": "event",
    },
    {
        "doc_id": "ZH0002",
        "title": "2025年国务院政府工作报告",
        "text": "2025年3月5日，国务院政府工作报告首次将具身智能和6G纳入未来产业培育清单，提出持续推进人工智能加行动并支持大模型广泛应用。",
        "year": 2025,
        "category": "policy",
    },
    {
        "doc_id": "ZH0003",
        "title": "上海世博中心",
        "text": "上海世博中心位于上海市浦东新区世博大道1500号，于2009年竣工，曾作为2010年上海世博会核心场馆。所在行政区为浦东新区。",
        "year": 2009,
        "category": "place",
    },
    {
        "doc_id": "ZH0004",
        "title": "浦东新区张江科学城",
        "text": "张江科学城坐落于上海市浦东新区中部，聚集了超过200家人工智能重点企业，其中包括多家大模型与人形机器人研发机构。",
        "year": 2023,
        "category": "place",
    },
    {
        "doc_id": "ZH0005",
        "title": "DeepSeek-R1技术报告",
        "text": "2025年1月，深度求索发布了推理大模型DeepSeek-R1，采用基于可验证奖励的纯强化学习算法GRPO显著提升了数学与代码推理能力，总部位于杭州。",
        "year": 2025,
        "category": "tech",
    },
    {
        "doc_id": "ZH0006",
        "title": "杭州市高新区滨江",
        "text": "杭州高新区滨江成立于1990年，是浙江省数字经济核心区，聚集了云计算、大模型与搜索引擎基础设施研发团队。",
        "year": 1990,
        "category": "place",
    },
    {
        "doc_id": "ZH0007",
        "title": "2023年杭州亚运会",
        "text": "第19届亚洲运动会于2023年9月23日至10月8日在浙江杭州举行，主体育场为杭州奥体中心体育场（大莲花）。",
        "year": 2023,
        "category": "event",
    },
    {
        "doc_id": "ZH0008",
        "title": "杭州奥体中心体育场",
        "text": "杭州奥体中心体育场俗称大莲花，位于杭州市滨江区与萧山区交界的钱塘江南岸，总建筑面积约21.6万平方米，设计座位数80800个。",
        "year": 2019,
        "category": "place",
    },
]

ZH_OOD_QA: list[dict[str, Any]] = [
    {
        "id": "zh_01",
        "question": "2024年发布人工智能全球治理上海宣言的大会举办场馆位于上海哪个行政区？",
        "answer": "浦东新区",
        "type": "bridge",
        "level": "hard",
        "gold_doc_ids": ["ZH0001", "ZH0003"],
        "filter_hint": "year>=2024",
    },
    {
        "id": "zh_02",
        "question": "2025年1月采用GRPO算法发布DeepSeek-R1的公司总部所在城市，其2023年亚运会主体育场俗称什么？",
        "answer": "大莲花",
        "type": "bridge",
        "level": "hard",
        "gold_doc_ids": ["ZH0005", "ZH0007", "ZH0008"],
        "filter_hint": "year>=2023",
    },
    {
        "id": "zh_03",
        "question": "2025年政府工作报告首次纳入未来产业清单的具身智能，曾在2024年哪座城市的世博中心被重点讨论？",
        "answer": "上海",
        "type": "bridge",
        "level": "medium",
        "gold_doc_ids": ["ZH0002", "ZH0001"],
        "filter_hint": "year>=2024",
    },
    {
        "id": "zh_04",
        "question": "2023年杭州亚运会主体育场的设计座位数是多少？",
        "answer": "80800",
        "type": "bridge",
        "level": "medium",
        "gold_doc_ids": ["ZH0007", "ZH0008"],
        "filter_hint": "year>=2019",
    },
]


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


def prepare_hotpotqa_dataset(
    raw_dir: Path | None = None,
    out_dir: Path | None = None,
    max_train: int = 12000,
    dev_size: int = 1000,
    test_size: int = 1000,
) -> dict[str, int]:
    root = get_project_root()
    raw = raw_dir or (root / "data/raw")
    out = out_dir or (root / "data/processed")
    out.mkdir(parents=True, exist_ok=True)

    val_tbl = pq.read_table(raw / "validation-00000-of-00001.parquet").to_pylist()
    train_tbl = pq.read_table(raw / "train-00000-of-00002.parquet").to_pylist()
    logger.info("Loaded HotpotQA rows: train=%d, validation=%d", len(train_tbl), len(val_tbl))

    title_to_doc: dict[str, dict[str, Any]] = {}

    def ingest(rows: list[dict[str, Any]], max_rows: int | None = None) -> list[dict[str, Any]]:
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
                if nt not in title_to_doc:
                    did = f"D{len(title_to_doc) + 1:06d}"
                    title_to_doc[nt] = {
                        "doc_id": did,
                        "title": nt,
                        "text": text,
                        "year": infer_year(text),
                        "category": infer_category(nt, text),
                    }
                local_ids[nt] = title_to_doc[nt]["doc_id"]

            sf = row["supporting_facts"]
            gold_titles = list(dict.fromkeys(normalize_title(t) for t in sf["title"]))
            gold_doc_ids = [local_ids[t] for t in gold_titles if t in local_ids]
            if len(gold_doc_ids) < 2:
                continue
            qa_items.append(
                {
                    "id": row["id"],
                    "question": row["question"].strip(),
                    "answer": row["answer"].strip(),
                    "type": row.get("type", "bridge"),
                    "level": row.get("level", "medium"),
                    "gold_doc_ids": gold_doc_ids,
                    "gold_titles": gold_titles,
                }
            )
        return qa_items

    val_qa = ingest(val_tbl)
    train_qa = ingest(train_tbl, max_rows=max_train + 500)[:max_train]
    dev_qa = val_qa[:dev_size]
    test_qa = val_qa[dev_size : dev_size + test_size]

    def _dump(path: Path, items: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    all_docs = list(title_to_doc.values()) + ZH_OOD_DOCS
    _dump(out / "corpus.jsonl", all_docs)
    _dump(out / "train_qa.jsonl", train_qa)
    _dump(out / "dev_qa.jsonl", dev_qa)
    _dump(out / "test_qa.jsonl", test_qa)
    _dump(out / "zh_ood_qa.jsonl", ZH_OOD_QA)

    summary = {
        "corpus_docs": len(all_docs),
        "train_qa": len(train_qa),
        "dev_qa": len(dev_qa),
        "test_qa": len(test_qa),
        "zh_ood_qa": len(ZH_OOD_QA),
    }
    logger.info("Prepared corpus and QA splits: %s", summary)
    return summary
