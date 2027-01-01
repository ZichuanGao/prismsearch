"""Deterministic gated verifiable composite reward for multi-hop search trajectories."""

from __future__ import annotations

import re
import string
from collections import Counter
from dataclasses import dataclass

CJK_PUNCT = set("。，、；：？！《》“”‘’（）【】—…·「」『』〈〉〔〕～￥")
ALL_PUNCT = set(string.punctuation) | CJK_PUNCT


def normalize_answer(text: str) -> str:
    """Lowercase, strip ASCII/CJK punctuation, drop English articles, and collapse spaces."""
    low = text.lower()
    stripped = "".join(ch for ch in low if ch not in ALL_PUNCT)
    no_articles = re.sub(r"\b(a|an|the)\b", " ", stripped)
    return " ".join(no_articles.split())


def _tokenize_for_sim(text: str) -> set[str]:
    norm = normalize_answer(text)
    if not norm:
        return set()
    return set(norm.split()) if (" " in norm or norm.isascii()) else set(norm)


def compute_em_f1(pred: str, gold: str) -> tuple[float, float]:
    """Compute exact match and token (or CJK character) F1."""
    np_ = normalize_answer(pred)
    ng_ = normalize_answer(gold)
    if not np_ and not ng_:
        return 1.0, 1.0
    if not np_ or not ng_:
        return 0.0, 0.0
    em = 1.0 if np_ == ng_ else 0.0
    ptoks = np_.split() if (" " in np_ or np_.isascii()) else list(np_)
    gtoks = ng_.split() if (" " in ng_ or ng_.isascii()) else list(ng_)
    common = Counter(ptoks) & Counter(gtoks)
    num_same = sum(common.values())
    if num_same == 0:
        return em, 0.0
    prec = num_same / len(ptoks)
    rec = num_same / len(gtoks)
    return em, 2.0 * prec * rec / (prec + rec)


def has_complete_citations(cited_ids: list[str], observed_ids: set[str], gold_ids: list[str]) -> bool:
    """Strict document-level evidence for self-evolution, independent of reward weights."""
    gold = set(gold_ids)
    return (
        bool(gold)
        and all(g.strip() for g in gold)
        and len(cited_ids) == len(gold)
        and {c.strip() for c in cited_ids} == gold
        and gold <= observed_ids
    )


def compute_citation_f1(cited_ids: list[str], observed_ids: set[str], gold_ids: list[str]) -> float:
    """Score citations grounded in <obs>; fabricated unseen or duplicate citations reduce precision."""
    gold_set = set(gold_ids)
    raw_cites = [c.strip() for c in cited_ids if c and c.strip()]
    if not gold_set or not raw_cites:
        return 0.0
    cited_set = set(raw_cites)
    grounded_hits = cited_set & observed_ids & gold_set
    if not grounded_hits:
        return 0.0
    hit = len(grounded_hits)
    prec = hit / len(raw_cites)
    rec = hit / len(gold_set)
    return 2.0 * prec * rec / (prec + rec)


def count_redundant_actions(
    search_queries: list[str],
    read_doc_ids: list[str] | None = None,
    jaccard_thresh: float = 0.85,
) -> int:
    """Count exact/near-duplicate searches (Jaccard >= thresh) and duplicate reads."""
    dup_cnt = 0
    seen_q_norms: set[str] = set()
    seen_q_toks: list[set[str]] = []
    for q in search_queries:
        nq = normalize_answer(q)
        if not nq:
            continue
        toks = _tokenize_for_sim(q)
        is_dup = nq in seen_q_norms
        if not is_dup and len(toks) >= 2:
            for prev in seen_q_toks:
                if len(prev) >= 2:
                    union = len(toks | prev)
                    if union > 0 and (len(toks & prev) / union) >= jaccard_thresh:
                        is_dup = True
                        break
        if is_dup:
            dup_cnt += 1
        else:
            seen_q_norms.add(nq)
            seen_q_toks.append(toks)

    if read_doc_ids:
        seen_reads: set[str] = set()
        for did in read_doc_ids:
            d = did.strip()
            if not d:
                continue
            if d in seen_reads:
                dup_cnt += 1
            else:
                seen_reads.add(d)
    return dup_cnt


@dataclass
class RewardBreakdown:
    total: float
    r_fmt: float
    r_ans: float
    em: float
    f1: float
    r_ev: float
    c_budget: float
    duplicate_queries: int
    turns: int
    unobserved_citations: int = 0
    citations_valid: bool = False


def compute_verifiable_reward(
    pred_answer: str,
    gold_answer: str,
    cited_doc_ids: list[str],
    observed_doc_ids: set[str],
    gold_doc_ids: list[str],
    search_queries: list[str],
    obs_total_chars: int,
    format_valid: bool,
    turns: int,
    read_doc_ids: list[str] | None = None,
    lambda_ev: float = 0.30,
    lambda_cost: float = 0.20,
    free_turns: int = 3,
    obs_char_budget: int = 2400,
    jaccard_dup_thresh: float = 0.85,
) -> RewardBreakdown:
    """Compute gated composite verifiable reward with smooth citation gating."""
    em, f1 = compute_em_f1(pred_answer, gold_answer)
    r_ans = 0.6 * em + 0.4 * f1
    raw_cites = [c.strip() for c in cited_doc_ids if c and c.strip()]
    unobserved_cites = len(set(raw_cites) - observed_doc_ids)

    if not format_valid:
        return RewardBreakdown(
            total=round(-0.5 + 0.2 * r_ans, 5),
            r_fmt=-0.5,
            r_ans=round(r_ans, 5),
            em=em,
            f1=round(f1, 5),
            r_ev=0.0,
            c_budget=0.0,
            duplicate_queries=0,
            turns=turns,
            unobserved_citations=unobserved_cites,
        )

    r_fmt = 0.1
    cite_f1 = compute_citation_f1(cited_doc_ids, observed_doc_ids, gold_doc_ids) if lambda_ev > 0.0 else 0.0
    r_ev = cite_f1 * (0.25 + 0.75 * r_ans)

    dup_cnt = count_redundant_actions(search_queries, read_doc_ids, jaccard_thresh=jaccard_dup_thresh)
    turn_pen = max(0, turns - free_turns) * 0.25
    dup_pen = dup_cnt * 0.35
    tok_pen = max(0.0, (obs_total_chars - obs_char_budget) / float(obs_char_budget)) * 0.30
    unobs_pen = (unobserved_cites * 0.25) if lambda_ev > 0.0 else 0.0
    c_budget = min(1.0, turn_pen + dup_pen + tok_pen + unobs_pen)

    total = r_fmt + r_ans + lambda_ev * r_ev - lambda_cost * c_budget
    return RewardBreakdown(
        total=round(total, 5),
        r_fmt=r_fmt,
        r_ans=round(r_ans, 5),
        em=em,
        f1=round(f1, 5),
        r_ev=round(r_ev, 5),
        c_budget=round(c_budget, 5),
        duplicate_queries=dup_cnt,
        turns=turns,
        unobserved_citations=unobserved_cites,
        citations_valid=has_complete_citations(cited_doc_ids, observed_doc_ids, gold_doc_ids),
    )
