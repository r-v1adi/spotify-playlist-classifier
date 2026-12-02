"""Deterministic stand-in for the sentence-transformers model (no download, no torch)."""

from __future__ import annotations

import hashlib
import re
import unicodedata

import numpy as np

DIM = 256


def _words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return [w for w in re.findall(r"[a-z0-9]+", text) if len(w) > 2]


class FakeEncoder:
    """Bag of hashed words: texts sharing words get similar vectors."""

    model_name = "fake-encoder"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def encode(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in _words(text):
                out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
            # Small shared component so no vector is all zeros.
            out[row, 0] += 0.1
        return out / np.linalg.norm(out, axis=1, keepdims=True)
