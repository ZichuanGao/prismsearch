"""Unit tests for cumulative-prefix observation token masking."""

from __future__ import annotations

from typing import Any

from prismsearch.rlvr.masking import build_masked_trajectory_tensors


def test_chatml_observation_masking_alignment(mock_qwen_tokenizer: Any) -> None:
    convo = [
        {"role": "system", "content": "SYS_PROMPT"},
        {"role": "user", "content": "Question: Who directed X?"},
        {"role": "assistant", "content": '<think>s1</think><search mode="bm25">X</search>'},
        {"role": "user", "content": "<obs>[1] D1 | X: directed by Y.</obs>"},
        {"role": "assistant", "content": '<think>r1</think><read doc_id="D1">director</read>'},
        {"role": "user", "content": '<obs doc_id="D1">Full text directed by Y.</obs>'},
        {"role": "assistant", "content": '<think>a1</think><answer cite="D1">Y</answer>'},
    ]
    ids, mask = build_masked_trajectory_tensors(mock_qwen_tokenizer, convo)
    full_decoded = mock_qwen_tokenizer.decode(ids)
    masked_asst = mock_qwen_tokenizer.decode([i for i, m in zip(ids, mask, strict=True) if m == 1])

    assert "You are Qwen" not in full_decoded
    assert "<obs>" not in masked_asst
    assert "<|im_start|>assistant" not in masked_asst
    assert masked_asst == (
        '<think>s1</think><search mode="bm25">X</search><|im_end|>\n'
        '<think>r1</think><read doc_id="D1">director</read><|im_end|>\n'
        '<think>a1</think><answer cite="D1">Y</answer><|im_end|>\n'
    )
