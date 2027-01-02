"""Bilingual dense embedding generation and thread-safe online query encoding."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from prismsearch.utils.logging import get_logger

logger = get_logger(__name__)


class DenseQueryEncoder:
    """Thread-safe online query encoder matching precomputed corpus embeddings."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small", device: str = "auto") -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.is_e5 = "e5" in model_name.lower()
        self.model = SentenceTransformer(model_name, device=device)
        self._lock = threading.Lock()

    def encode(self, query: str) -> list[float]:
        text = f"query: {query}" if self.is_e5 else query
        with self._lock:
            vec = self.model.encode(
                text,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return vec.astype(np.float32).tolist()

    def encode_batch(self, queries: list[str], batch_size: int = 128) -> list[list[float]]:
        if not queries:
            return []
        texts = [f"query: {q}" if self.is_e5 else q for q in queries]
        with self._lock:
            vecs = self.model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return [v.astype(np.float32).tolist() for v in vecs]


def embed_corpus_to_npy(
    corpus_path: str | Path,
    out_npy: str | Path,
    model_name: str = "intfloat/multilingual-e5-small",
    batch_size: int = 256,
    max_docs: int = 0,
) -> Path:
    """Encode corpus JSONL passages to an L2-normalized float16 .npy matrix."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_e5 = "e5" in model_name.lower()
    logger.info("Loading embedding model %s on %s", model_name, device)
    model = SentenceTransformer(model_name, device=device)
    if device == "cuda":
        model.half()

    texts: list[str] = []
    with Path(corpus_path).open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if max_docs > 0 and i >= max_docs:
                break
            doc = json.loads(line)
            raw = f"{doc['title']}. {doc['text']}"
            texts.append(f"passage: {raw}" if is_e5 else raw)

    logger.info("Encoding %d passages (batch_size=%d)", len(texts), batch_size)
    t0 = time.perf_counter()
    embs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    dt = time.perf_counter() - t0
    out_path = Path(out_npy)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    embs_f16 = embs.astype(np.float16)
    np.save(str(out_path), embs_f16)
    Path(f"{out_path}.meta.json").write_text(
        json.dumps(
            {
                "model": model_name,
                "num_docs": int(embs_f16.shape[0]),
                "dim": int(embs_f16.shape[1]),
                "dtype": "float16",
                "elapsed_sec": round(dt, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info(
        "Saved %s (%.2f MB) in %.1fs -> %s", embs_f16.shape, out_path.stat().st_size / 1048576.0, dt, out_path
    )
    return out_path
