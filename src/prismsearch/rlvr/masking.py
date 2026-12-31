"""Cumulative-prefix observation token masking for multi-turn chat trajectories."""

from __future__ import annotations

from typing import Any


def build_masked_trajectory_tensors(
    tokenizer: Any,
    messages: list[dict[str, str]],
) -> tuple[list[int], list[int]]:
    """Build (input_ids, loss_mask) on a single unified chat rendering.

    Sets loss_mask=1 only on assistant response tokens and turn-end markers,
    and loss_mask=0 on system prompts, user turns, role headers, and <obs> blocks.
    """
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

    asst_char_spans: list[tuple[int, int]] = []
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
            raise ValueError(f"Non-prefix-consistent chat template at turn {idx}")
        asst_char_spans.append((len(prefix_start), len(prefix_end)))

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
