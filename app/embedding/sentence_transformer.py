"""Local embeddings with SentenceTransformers. No text leaves this machine."""

import numpy as np
from sentence_transformers import SentenceTransformer


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        self.name = model_name
        try:  # use the downloaded copy if there is one, so that restarts work offline
            self._model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
        except OSError:
            self._model = SentenceTransformer(model_name, device="cpu")
        self.max_tokens = self._model.max_seq_length
        self.dimension = self.encode(["dimension check"]).shape[1]

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype="float32")

    def count_tokens(self, text: str) -> int:
        return len(self._model.tokenizer.encode(text, truncation=False, verbose=False))
