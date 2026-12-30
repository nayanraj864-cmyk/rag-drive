"""Google Gemini, through the official google-genai SDK."""

import logging

from google import genai
from google.genai import types

from app.llm.base import LLMError

logger = logging.getLogger(__name__)

_TIMEOUT_MS = 45_000  # for each attempt
_ATTEMPTS = 3  # the SDK waits and tries again when Gemini is busy
_TOO_SLOW = "Gemini is overloaded or too slow right now. Try again, or choose another LLM_MODEL in .env"
_REASONS = {
    401: "Gemini rejected the API key. Check GEMINI_API_KEY in .env",
    403: "Gemini rejected the API key. Check GEMINI_API_KEY in .env",
    404: "Gemini does not know this model. Check LLM_MODEL in .env",
    408: _TOO_SLOW,
    429: "Gemini's usage limit was reached. Try again later",
    503: _TOO_SLOW,
    504: _TOO_SLOW,
}


class GeminiLLM:
    def __init__(self, model: str, thinking: str, api_key: str | None, base_url: str | None = None):
        self.model = model
        self.thinking = thinking
        self._client = None  # without a key the server still starts, and /ask explains the problem
        if api_key:
            self._client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    base_url=base_url,  # only the tests set this
                    timeout=_TIMEOUT_MS,
                    retry_options=types.HttpRetryOptions(attempts=_ATTEMPTS, initial_delay=1, max_delay=10),
                ),
            )

    def generate_json(self, system: str, user: str, schema: dict) -> str:
        if self._client is None:
            raise LLMError("Gemini is not set up. Add GEMINI_API_KEY to .env")
        try:
            reply = self._client.interactions.create(
                model=self.model,
                system_instruction=system,
                input=user,
                generation_config={"thinking_level": self.thinking},
                response_format={"type": "text", "mime_type": "application/json", "schema": schema},
                store=False,  # by default Google would keep the question and the passages
            )
        except Exception as error:
            # The SDK's error classes for this call are private, so the HTTP status
            # is used instead. It is missing when Gemini could not be reached.
            raise self._explain(error) from error
        if reply.status != "completed" or not reply.output_text:
            raise LLMError(f"Gemini gave no complete answer (status: {reply.status})")
        return reply.output_text

    @staticmethod
    def _explain(error: Exception) -> LLMError:
        status = getattr(error, "status_code", None)
        logger.error("Gemini call failed: %s, HTTP status %s", type(error).__name__, status)
        if status == 400 and "api key" in str(error).lower():
            status = 401  # Gemini reports a wrong key as a bad request
        if status is None and "timeout" in type(error).__name__.lower():
            status = 408
        if status is None:
            return LLMError("Could not get a reply from Gemini. Check the internet connection")
        return LLMError(_REASONS.get(status, f"Gemini returned an error (HTTP {status})"))
