"""The interface for anything that turns text into vectors."""

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    dimension: int
    max_tokens: int

    def encode(self, texts: list[str]) -> np.ndarray:
        """One unit-length float32 vector per text."""

    def count_tokens(self, text: str) -> int: ...
