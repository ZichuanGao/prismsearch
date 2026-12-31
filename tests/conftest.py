"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from prismsearch.engine import _core
from prismsearch.env.client import InProcessClient


class MockQwenChatTokenizer:
    """Mimics Qwen ChatML behavior by prepending a default system turn when msgs[0] != system."""

    is_fast = False

    def apply_chat_template(
        self,
        msgs: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        out = ""
        if not msgs or msgs[0]["role"] != "system":
            out += "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud.<|im_end|>\n"
        for m in msgs:
            out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n"
        return out

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(ids).decode("utf-8")


@pytest.fixture()
def mock_qwen_tokenizer() -> MockQwenChatTokenizer:
    return MockQwenChatTokenizer()


@pytest.fixture()
def mini_env_client() -> InProcessClient:
    engine = _core.SearchEngine(vec_dim=64, ivf_nlist=4)
    engine.add_document(
        "D001",
        "Kiss and Tell (1945 film)",
        "Kiss and Tell is a 1945 American comedy film starring Shirley Temple as Corliss Archer.",
        1945,
        "film",
    )
    engine.add_document(
        "D002",
        "Shirley Temple",
        "Shirley Temple was an American actress and diplomat who served as Chief of Protocol of the United States.",
        1976,
        "person",
    )
    engine.add_document(
        "ZH0001",
        "2024年世界人工智能大会",
        "2024年7月，世界人工智能大会在上海世博中心举办。会议发布了《人工智能全球治理上海宣言》，主办城市为上海。",
        2024,
        "event",
    )
    engine.add_document(
        "ZH0003",
        "上海世博中心",
        "上海世博中心位于上海市浦东新区世博大道1500号，所在行政区为浦东新区。",
        2009,
        "place",
    )
    engine.build_index(True)
    return InProcessClient(engine)
