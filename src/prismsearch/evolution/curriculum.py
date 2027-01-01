"""Pass@G difficulty stratification, anti-leakage filtering, and curriculum export."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from prismsearch.rlvr.protocol import OFFLINE_HINT_MARKER

COT_LEAK_RE = re.compile(
    r"(\bdiagnostic\s+hint\b|\boffline\s+hint\b|\boffline\s+diagnostic\b|"
    r"\baccording\s+to\s+the\s+hint\b|\bbased\s+on\s+the\s+hint\b|\bthe\s+hint\s+says\b|"
    r"\bhint\s+suggests\b|\bfollow\s+the\s+hint\b|\bhint\b|"
    r"诊断提示|离线提示|根据提示|按照提示|提示说|提示建议)",
    re.IGNORECASE,
)


def _diagnosis(record: dict[str, Any]) -> tuple[str, str]:
    explain = record.get("explain")
    if not isinstance(explain, dict):
        return "", ""
    cause = explain.get("root_cause")
    hint = explain.get("diagnostic_hint")
    return (cause.strip() if isinstance(cause, str) else "", hint.strip() if isinstance(hint, str) else "")


def _most_frequent(counts: Counter[str], default: str = "") -> str:
    """Break frequency ties lexicographically, independent of rollout order."""
    return min(counts, key=lambda value: (-counts[value], value), default=default)


def analyze_pass_at_g(
    grouped_rollouts: dict[str, list[dict[str, Any]]],
    em_threshold: float = 0.8,
) -> dict[str, Any]:
    """Stratify by Pass@G, keeping data-review cases out of retry and curriculum queues."""
    mastered, frontier, deadlocked = [], [], []
    needs_review = []
    cause_counter: Counter[str] = Counter()
    total_failed = 0

    for qid, recs in grouped_rollouts.items():
        if not recs:
            continue
        recs = [_check_saved_trace(r) for r in recs]
        group_size = len(recs)
        correct = [r for r in recs if r["reward"]["em"] >= em_threshold]
        # EM alone includes guesses. The evidence flag is set only for valid actions.
        passed = sum(1 for r in correct if r["reward"].get("citations_valid") is True)
        pass_rate = passed / group_size
        entry: dict[str, Any] = {
            "qid": qid,
            "question": recs[0]["question"],
            "gold_answer": recs[0]["gold_answer"],
            "gold_doc_ids": recs[0]["gold_doc_ids"],
            "answer_pass_rate": round(len(correct) / group_size, 4),
            "pass_rate": round(pass_rate, 4),
            "passed": passed,
            "G": group_size,
        }
        review_reason = _review_reason(recs, passed)
        if not review_reason and any("citations_valid" not in r["reward"] for r in correct):
            # Legacy checkpoints lack raw citations. Never promote or retry on unverifiable wins.
            review_reason = "UNVERIFIED_CITATIONS"
        if review_reason:
            entry["review_reason"] = review_reason
            needs_review.append(entry)
        elif pass_rate >= 0.875:
            mastered.append(entry)
        elif pass_rate > 0.0:
            frontier.append(entry)
        else:
            diagnoses = [_diagnosis(r) for r in recs]
            causes = Counter(cause for cause, _ in diagnoses if cause)
            dominant = _most_frequent(causes, default="UNKNOWN")
            hints = Counter(hint for cause, hint in diagnoses if cause == dominant and hint)
            entry["dominant_cause"] = dominant
            entry["diagnostic_hint"] = _most_frequent(hints)
            deadlocked.append(entry)

        for r in recs:
            cause, _ = _diagnosis(r)
            if cause and (r["reward"]["em"] < em_threshold or not r["reward"].get("citations_valid")):
                cause_counter[cause] += 1
                total_failed += 1

    cause_dist = {
        k: {"count": v, "pct": round(100.0 * v / max(1, total_failed), 2)}
        for k, v in sorted(cause_counter.items())
    }
    return {
        "total_queries": len(grouped_rollouts),
        "mastered_count": len(mastered),
        "frontier_count": len(frontier),
        "deadlocked_count": len(deadlocked),
        "needs_review_count": len(needs_review),
        "total_failed_rollouts": total_failed,
        "failure_root_causes": cause_dist,
        "mastered": mastered,
        "frontier": frontier,
        "deadlocked": deadlocked,
        "needs_review": needs_review,
    }


def _check_saved_trace(record: dict[str, Any]) -> dict[str, Any]:
    """Correct explicit signs of missing or unverifiable evidence in older checkpoints."""
    explanation = record.get("explain")
    if not isinstance(explanation, dict):
        return record
    traces = explanation.get("doc_traces") or []
    if any(t.get("in_corpus") is False or t.get("doc_stage_cause") == "NOT_IN_CORPUS" for t in traces):
        cause = "NOT_IN_CORPUS"
    elif explanation.get("root_cause") == "E5_REASON_HALLUCINATION" and any(
        t.get("answer_in_snippet") is False and t.get("doc_stage_cause") == "E5_REASON_HALLUCINATION"
        for t in traces
    ):
        cause = "INSUFFICIENT_EVIDENCE"
    else:
        return record
    return {**record, "explain": {**explanation, "root_cause": cause, "diagnostic_hint": ""}}


def _review_reason(records: list[dict[str, Any]], passed: int) -> str:
    causes = Counter(cause for r in records if (cause := _diagnosis(r)[0]))
    # A missing document affects the entire question, even if a guess was correct.
    if causes["NOT_IN_CORPUS"]:
        return "NOT_IN_CORPUS"
    if not records[0].get("gold_doc_ids"):
        return "INSUFFICIENT_EVIDENCE"
    # Review when uncertainty leads or ties for the most frequent diagnosis.
    if not passed and causes and causes["INSUFFICIENT_EVIDENCE"] == max(causes.values()):
        return "INSUFFICIENT_EVIDENCE"
    return ""


def strip_diagnostic_hint_for_rft(
    messages: list[dict[str, str]],
    strict_think_check: bool = True,
) -> tuple[list[dict[str, str]], bool, str]:
    """Remove offline diagnostic hints from prompts and reject CoT hint mentions."""
    cleaned: list[dict[str, str]] = []
    for msg in messages:
        content = msg["content"]
        if msg["role"] == "user" and OFFLINE_HINT_MARKER in content:
            content = content.split(OFFLINE_HINT_MARKER, 1)[0]
        if strict_think_check and msg["role"] == "assistant":
            match = COT_LEAK_RE.search(content)
            if match:
                return [], False, f"CoT hint reference detected: '{match.group(0)}'"
        cleaned.append({"role": msg["role"], "content": content})
    return cleaned, True, ""


def export_active_curriculum(
    analysis: dict[str, Any],
    out_curriculum_path: str | Path,
    mastered_keep_ratio: float = 0.10,
) -> int:
    """Export active frontier curriculum normalized to the train_qa.jsonl schema."""
    selected: list[dict[str, Any]] = []
    selected.extend(analysis["frontier"])
    selected.extend(analysis["deadlocked"])
    keep_m = max(1, int(len(analysis["mastered"]) * mastered_keep_ratio)) if analysis["mastered"] else 0
    selected.extend(analysis["mastered"][:keep_m])

    out_path = Path(out_curriculum_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for item in selected:
            row = {
                "id": item["qid"],
                "question": item["question"],
                "answer": item["gold_answer"],
                "gold_doc_ids": item["gold_doc_ids"],
                "source_pass_rate": item["pass_rate"],
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(selected)
