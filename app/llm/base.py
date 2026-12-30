"""The interface for the language model."""

from typing import Protocol


class LLMError(Exception):
    """The model is not set up, not reachable or gave no usable reply."""


class LLM(Protocol):
    def generate_json(self, system: str, user: str, schema: dict) -> str:
        """Return a JSON text that follows `schema`, or raise LLMError."""
