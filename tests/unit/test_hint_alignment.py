"""A deadlocked group's diagnostic hint must match its dominant cause."""

from __future__ import annotations

from typing import Any

from prismsearch.evolution.curriculum import analyze_pass_at_g


def _failure(cause: str, hint: str) -> dict[str, Any]:
    return {
        "question": "Which place?",
        "gold_answer": "Paris",
        "gold_doc_ids": ["D1"],
        "reward": {"em": 0.0},
        "explain": {"root_cause": cause, "diagnostic_hint": hint},
    }


def test_majority_cause_and_its_most_frequent_hint_win_in_any_order() -> None:
    records = [
        _failure("E2_FILTER_CUT", "Relax filter."),
        _failure("E4_COMPRESS_LOSS", "Check D2."),
        *[_failure("E4_COMPRESS_LOSS", "Read D1.") for _ in range(6)],
    ]
    for group in (records, records[::-1]):
        analysis = analyze_pass_at_g({"q": group})
        entry = analysis["deadlocked"][0]
        assert entry["dominant_cause"] == "E4_COMPRESS_LOSS"
        assert entry["diagnostic_hint"] == "Read D1."
        assert analysis["failure_root_causes"]["E4_COMPRESS_LOSS"]["count"] == 7


def test_ties_are_stable_for_both_cause_and_hint() -> None:
    records = [
        _failure("E4_COMPRESS_LOSS", "Read D1."),
        _failure("E4_COMPRESS_LOSS", "Read D2."),
        _failure("E2_FILTER_CUT", "Relax year."),
        _failure("E2_FILTER_CUT", "Relax category."),
    ]
    for group in (records, records[::-1]):
        entry = analyze_pass_at_g({"q": group})["deadlocked"][0]
        assert entry["dominant_cause"] == "E2_FILTER_CUT"
        assert entry["diagnostic_hint"] == "Relax category."


def test_no_fallback_to_another_causes_hint() -> None:
    first = _failure("E4_COMPRESS_LOSS", "")
    del first["explain"]["diagnostic_hint"]
    records = [first, _failure("E4_COMPRESS_LOSS", "   "), _failure("E2_FILTER_CUT", "Relax filter.")]
    entry = analyze_pass_at_g({"q": records})["deadlocked"][0]
    assert entry["dominant_cause"] == "E4_COMPRESS_LOSS"
    assert entry["diagnostic_hint"] == ""


def test_missing_attribution_does_not_invent_a_query_miss() -> None:
    first = _failure("", "")
    del first["explain"]
    second = _failure("", "Orphan hint.")
    del second["explain"]["root_cause"]
    analysis = analyze_pass_at_g({"q": [first, second, _failure("  ", "No cause.")]})
    entry = analysis["deadlocked"][0]
    assert (entry["dominant_cause"], entry["diagnostic_hint"]) == ("UNKNOWN", "")
    assert analysis["failure_root_causes"] == {}
    assert analysis["total_failed_rollouts"] == 0
