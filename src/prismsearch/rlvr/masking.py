"""Observation token masking for ChatML and Qwen3 thinking multi-turn trajectories."""

from __future__ import annotations

from typing import Any

_CHATML_ASST_HDR = "<|im_start|>assistant\n"
_CHATML_TURN_END = "<|im_end|>"


def _locate_chatml_assistant_spans(full_text: str) -> list[tuple[int, int]]:
    """Locate (body_start, end_with_marker) spans directly inside a rendered ChatML string.

    Remains exact even on templates like Qwen3 where Jinja loop.last normalizes whitespace
    or collapses empty <think></think> blocks on earlier turns.
    """
    spans: list[tuple[int, int]] = []
    cursor = 0
    while True:
        hdr_pos = full_text.find(_CHATML_ASST_HDR, cursor)
        if hdr_pos == -1:
            break
        body_start = hdr_pos + len(_CHATML_ASST_HDR)
        end_pos = full_text.find(_CHATML_TURN_END, body_start)
        if end_pos == -1:
            spans.append((body_start, len(full_text)))
            break
        span_end = end_pos + len(_CHATML_TURN_END)
        if span_end < len(full_text) and full_text[span_end] == "\n":
            span_end += 1
        spans.append((body_start, span_end))
        cursor = span_end
    return spans


def build_masked_trajectory_tensors(
    tokenizer: Any,
    messages: list[dict[str, str]],
) -> tuple[list[int], list[int]]:
    """Build (input_ids, loss_mask) on a single unified chat rendering.

    Sets loss_mask=1 only on assistant response tokens and turn-end markers,
    and loss_mask=0 on system prompts, user turns, role headers, and <obs> blocks.
    """
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    expected_asst_turns = sum(1 for m in messages if m["role"] == "assistant")

    asst_char_spans: list[tuple[int, int]] = []
    prefix_consistent = True
    for idx, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        prefix_start = tokenizer.apply_chat_template(
            messages[:idx], tokenize=False, add_generation_prompt=True
        )
        prefix_end = tokenizer.apply_chat_template(
            messages[: idx + 1], tokenize=False, add_generation_prompt=False
        )
        if not (full_text.startswith(prefix_end) and prefix_end.startswith(prefix_start)):
            prefix_consistent = False
            break
        asst_char_spans.append((len(prefix_start), len(prefix_end)))

    if not prefix_consistent:
        asst_char_spans = _locate_chatml_assistant_spans(full_text)
        if len(asst_char_spans) != expected_asst_turns:
            raise ValueError(
                f"Unable to align assistant spans: expected {expected_asst_turns}, found {len(asst_char_spans)}"
            )

    if getattr(tokenizer, "is_fast", False):
        enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
        input_ids: list[int] = enc["input_ids"]
        offsets: list[tuple[int, int]] = enc["offset_mapping"]
        loss_mask = [0] * len(input_ids)
        for tidx, (c0, c1) in enumerate(offsets):
            if c0 == c1:
                continue
            for s0, s1 in asst_char_spans:
                if c0 >= s0 and c1 <= s1:
                    loss_mask[tidx] = 1
                    break
        return input_ids, loss_mask

    input_ids = tokenizer.encode(full_text, add_special_tokens=False)
    loss_mask = [0] * len(input_ids)
    for s0, s1 in asst_char_spans:
        tok_start = len(tokenizer.encode(full_text[:s0], add_special_tokens=False))
        tok_end = len(tokenizer.encode(full_text[:s1], add_special_tokens=False))
        for tidx in range(tok_start, min(tok_end, len(loss_mask))):
            loss_mask[tidx] = 1
    return input_ids, loss_mask
