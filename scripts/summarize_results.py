"""Aggregate PrismSearch evaluation runs and self-evolution ablations into Markdown tables."""

from __future__ import annotations

import json
from pathlib import Path

SPLITS = ("test_qa", "ood_2wiki_qa", "ood_musique_qa", "zh_ood_qa")


def main() -> None:
    runs_dir = Path("runs")
    print("\n## 1. Main Multi-Benchmark Evaluation (ID + 3 OOD Splits)\n")
    print(
        "| Experiment | HotpotQA EM/F1 | 2Wiki OOD EM/F1 | MuSiQue OOD EM/F1 | ZH-Filter OOD EM/F1 | Avg EM | CiteValid (Hotpot) |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    if runs_dir.exists():
        for exp_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir() and p.name != "logs"):
            cells: list[str] = []
            ems: list[float] = []
            hotpot_cv = "—"
            for sp in SPLITS:
                sf = exp_dir / sp / "summary.json"
                if sf.exists():
                    d = json.loads(sf.read_text(encoding="utf-8"))
                    em = float(d.get("em", 0.0)) * 100.0
                    f1 = float(d.get("f1", 0.0)) * 100.0
                    ems.append(em)
                    cells.append(f"{em:.1f} / {f1:.1f}")
                    if sp == "test_qa" and "citations_valid_rate" in d:
                        hotpot_cv = f"{float(d['citations_valid_rate']) * 100.0:.1f}%"
                else:
                    cells.append("—")
            if ems:
                avg_em = f"{sum(ems) / len(ems):.1f}"
                print(f"| `{exp_dir.name}` | {' | '.join(cells)} | **{avg_em}** | {hotpot_cv} |")

    abl_file = Path("checkpoints/self_evolution/unlock_ablation.json")
    if abl_file.exists():
        abl = json.loads(abl_file.read_text(encoding="utf-8"))
        print("\n## 2. Controlled Deadlock (`Pass@8 = 0`) Self-Unlock Ablation\n")
        print(
            "| Unlock Condition | Deadlocked N | Grounded Unlock@4 | Answer-Only EM@4 | CoT Leaks Rejected |"
        )
        print("| :--- | :---: | :---: | :---: | :---: |")
        for key in ("no_hint_retry", "generic_reflection_hint", "whitebox_e1_e5_hint"):
            c = abl.get("conditions", {}).get(key)
            if c:
                print(
                    f"| `{key}` | {c['evaluated_deadlocked']} | "
                    f"**{c['grounded_unlock_rate'] * 100.0:.1f}%** ({c['grounded_unlocked']}) | "
                    f"{c['answer_only_unlock_rate'] * 100.0:.1f}% | {c['cot_leak_rejected']} |"
                )

    pass_file = Path("checkpoints/self_evolution/pass_at_g_analysis.json")
    if pass_file.exists():
        pa = json.loads(pass_file.read_text(encoding="utf-8"))
        print("\n## 3. Stage-1 Failure Attribution Breakdown (`E1`–`E5`)\n")
        print(
            f"- Mastered: `{pa['mastered_count']}` | Frontier: `{pa['frontier_count']}` | "
            f"Deadlocked: `{pa['deadlocked_count']}` | Needs Review: `{pa['needs_review_count']}`"
        )
        for cause, info in pa.get("failure_root_causes", {}).items():
            print(f"  - `{cause}`: {info['count']} ({info['pct']}%)")


if __name__ == "__main__":
    main()
