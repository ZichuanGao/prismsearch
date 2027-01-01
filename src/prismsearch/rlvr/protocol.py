"""XML action protocol for 3-action PrismSearch, 2-action baseline, and RAG baselines.

Observation blocks are wrapped inside <tool_response>...</tool_response> so Qwen3 and ChatML
multi-step tool templates preserve assistant <think>...</think> reasoning across search hops.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

SYSTEM_PROMPT_3ACT = """You are a multi-hop research agent backed by PrismSearch.
Think step-by-step inside <think>...</think> and invoke one action immediately after:

1. Search compressed snippets:
   <search mode="bm25">keywords</search>   (use mode="bm25" for exact entities/dates; mode="hybrid" for paraphrases/concepts; optional filter="year>=2020;type=film")
2. Read a specific returned document with focused context:
   <read doc_id="D000001">focus keywords</read>
3. Finish with a concise final answer (entity or short phrase only) and cite observed supporting doc_ids:
   <answer cite="D000001,D000002">concise answer</answer>

Example:
<think>Identify the bridge entity from the question.</think><search mode="bm25">Moonlight Sonata composer</search>
... (after observing <obs> containing E001 and E002) ...
<think>E001 identifies Ludwig van Beethoven; E002 states he was born in Bonn, Germany.</think><answer cite="E001,E002">Germany</answer>

Rules:
- Keep <think> focused and under 120 words per turn, then emit exactly one action tag.
- Retrieve supporting evidence before answering rather than guessing from memory.
- Only read a doc_id returned by a previous search in this conversation.
- Keep <answer> concise and cite only doc_ids observed in <obs> blocks."""

SYSTEM_PROMPT_2ACT_BASELINE = """You are a search-augmented reasoning assistant.
Think inside <think>...</think> and invoke one action immediately after:
1. <search>keywords</search>
2. <answer>concise answer</answer>

Example:
<think>Look up the composer of Moonlight Sonata.</think><search>Moonlight Sonata composer</search>
...
<think>Beethoven was born in Bonn, Germany.</think><answer>Germany</answer>

Rules:
- Keep <think> focused and under 120 words per turn, then emit one action tag and keep <answer> concise."""

SYSTEM_PROMPT_DIRECT_COT = """You are a question-answering assistant.
Reason briefly inside <think>...</think> and provide your final concise answer (entity or short phrase only) inside <answer>...</answer> without calling search tools."""

SYSTEM_PROMPT_SINGLE_TURN_RAG = """You are a retrieval-augmented question-answering assistant.
Given the retrieved <obs> passages, reason briefly inside <think>...</think> and output your concise final answer with supporting citations inside <answer cite="DOC_ID">concise answer</answer>."""

OFFLINE_HINT_MARKER = "\n[Offline Diagnostic Hint for Training Unlock]:"


def format_rollout_question(question: str, hint: str) -> str:
    """Keep document IDs from old E4 checkpoint hints out of a new conversation."""
    prompt = f"Question: {question}"
    if not hint:
        return prompt
    if "<read doc_id=" in hint:
        hint = "Search first, then read a relevant returned document using focused keywords."
    return (
        f"{prompt}{OFFLINE_HINT_MARKER} {hint} "
        "(Apply this search strategy naturally without mentioning any hint or diagnostic note in <think> or <answer>.)"
    )


THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_ATTR_SPAN = r'(?:[^>"\']|"[^"]*"|\'[^\']*\')*'
SEARCH_RE = re.compile(rf"<search(?P<attrs>{_ATTR_SPAN})>(?P<query>.*?)</search>", re.DOTALL)
READ_RE = re.compile(rf"<read(?P<attrs>{_ATTR_SPAN})>(?P<focus>.*?)</read>", re.DOTALL)
ANSWER_RE = re.compile(rf"<answer(?P<attrs>{_ATTR_SPAN})>(?P<ans>.*?)</answer>", re.DOTALL)
ATTR_RE = re.compile(r"""(\w+)\s*=\s*(?:"([^"]*)"|'([^']*)')""")


def _parse_attrs(attr_str: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v_dq, v_sq in ATTR_RE.findall(attr_str):
        val = v_dq if (v_dq != "" or f'{k}=""' in attr_str) else v_sq
        out[k.strip().lower()] = val.strip()
    return out


def truncate_at_earliest_action_tag(text: str) -> str:
    """Truncate generated output at the earliest closing action tag."""
    best_end: int | None = None
    for tag in ("</search>", "</read>", "</answer>"):
        pos = text.find(tag)
        if pos != -1:
            end = pos + len(tag)
            if best_end is None or end < best_end:
                best_end = end
    return text[:best_end] if best_end is not None else text


@dataclass
class ParsedAction:
    kind: str
    think: str = ""
    query: str = ""
    mode: str = "bm25"
    filter_expr: str = ""
    doc_id: str = ""
    answer: str = ""
    citations: list[str] = field(default_factory=list)
    format_valid: bool = True
    error: str = ""


def parse_agent_turn(text: str) -> ParsedAction:
    """Parse and validate a single assistant turn."""
    think_matches = list(THINK_RE.finditer(text))
    think_m = think_matches[0] if think_matches else None
    think = think_m.group(1).strip() if think_m else ""

    searches = list(SEARCH_RE.finditer(text))
    reads = list(READ_RE.finditer(text))
    answers = list(ANSWER_RE.finditer(text))

    total_actions = len(searches) + len(reads) + len(answers)
    if total_actions != 1:
        return ParsedAction(
            kind="invalid",
            think=think,
            format_valid=False,
            error=f"Expected exactly 1 action tag, found {total_actions}",
        )

    act_m = answers[0] if answers else (searches[0] if searches else reads[0])
    order_ok = bool(think_m is not None and think_m.end() <= act_m.start())
    trailing_ok = text[act_m.end() :].strip() == ""

    def _err(empty_msg: str) -> str:
        if not order_ok:
            return "Think must precede action"
        if not trailing_ok:
            return "Trailing text after action tag"
        return empty_msg

    if answers:
        attrs = _parse_attrs(act_m.group("attrs"))
        cite_str = attrs.get("cite", "").strip()
        cites = [c.strip() for c in cite_str.split(",") if c.strip()] if cite_str else []
        ans = act_m.group("ans").strip()
        valid = bool(order_ok and trailing_ok and ans)
        return ParsedAction(
            kind="answer",
            think=think,
            answer=ans,
            citations=cites,
            format_valid=valid,
            error="" if valid else _err("Empty <answer>"),
        )

    if searches:
        attrs = _parse_attrs(act_m.group("attrs"))
        mode = attrs.get("mode", "bm25").strip().lower()
        if mode not in ("bm25", "hybrid"):
            mode = "bm25"
        flt = attrs.get("filter", "").strip()
        query = act_m.group("query").strip()
        valid = bool(order_ok and trailing_ok and query)
        return ParsedAction(
            kind="search",
            think=think,
            query=query,
            mode=mode,
            filter_expr=flt,
            format_valid=valid,
            error="" if valid else _err("Empty <search>"),
        )

    attrs = _parse_attrs(act_m.group("attrs"))
    doc_id = attrs.get("doc_id", "").strip()
    focus = act_m.group("focus").strip()
    valid = bool(order_ok and trailing_ok and doc_id)
    return ParsedAction(
        kind="read",
        think=think,
        doc_id=doc_id,
        query=focus,
        format_valid=valid,
        error="" if valid else _err("Missing doc_id in <read>"),
    )


def can_execute_action(act: ParsedAction, search_ids: set[str], two_action_baseline: bool = False) -> bool:
    """Only the current trajectory's earlier search hits authorize a read."""
    if not act.format_valid or act.kind == "invalid":
        return False
    return act.kind != "read" or (not two_action_baseline and act.doc_id in search_ids)


def _hit_prefix(rank: int, doc_id: str) -> str:
    return f"[{rank}] {doc_id} | "


def reads_have_search_provenance(messages: list[dict[str, str]], steps: list[dict[str, Any]]) -> bool:
    """Recheck read actions after hint removal, including records from older rollouts."""
    search_ids: set[str] = set()
    step_iter = iter(steps)
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        act = parse_agent_turn(msg["content"])
        if not can_execute_action(act, search_ids):
            return False
        if act.kind == "answer":
            return i == len(messages) - 1 and next(step_iter, None) is None
        step = next(step_iter, None)
        if not step or step.get("action") != act.kind:
            return False
        if act.kind == "read":
            if step.get("doc_id") != act.doc_id:
                return False
        else:
            # Require both a structured hit and its visible result line in the cleaned conversation.
            if i + 1 >= len(messages) or messages[i + 1]["role"] != "user":
                return False
            obs = messages[i + 1]["content"]
            for rank, did in enumerate(step.get("returned_doc_ids", []), 1):
                if "\n" + _hit_prefix(rank, did) in obs:
                    search_ids.add(did)
    return False


def format_search_obs(search_rsp: Any) -> str:
    """Format a SearchResponseDTO into a <tool_response>-wrapped <obs> block."""
    if not search_rsp.hits:
        inner = (
            "<obs>No documents matched your query. Try broadening keywords, relaxing filter, "
            'or mode="hybrid".</obs>'
        )
        return f"<tool_response>\n{inner}\n</tool_response>"
    parts = [f'<obs route="{search_rsp.route_used}">']
    for i, h in enumerate(search_rsp.hits, 1):
        meta = f"year={h.year}" if h.year else ""
        if h.category:
            meta = f"{meta},{h.category}" if meta else h.category
        meta_str = f" ({meta})" if meta else ""
        parts.append(f"{_hit_prefix(i, h.doc_id)}{h.title}{meta_str}: {h.snippet}")
    parts.append("</obs>")
    inner = "\n".join(parts)
    return f"<tool_response>\n{inner}\n</tool_response>"


def format_read_obs(read_rsp: Any) -> str:
    """Format a ReadResponseDTO into a <tool_response>-wrapped <obs> block."""
    if not read_rsp.found:
        inner = f"<obs>Document {read_rsp.doc_id} not found.</obs>"
        return f"<tool_response>\n{inner}\n</tool_response>"
    inner = f'<obs doc_id="{read_rsp.doc_id}">\nTitle: {read_rsp.title}\n{read_rsp.content}\n</obs>'
    return f"<tool_response>\n{inner}\n</tool_response>"
