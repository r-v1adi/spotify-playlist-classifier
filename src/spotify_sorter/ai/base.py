"""Common interface for AI providers (Gemini, OpenAI) using structured JSON output."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TypeVar

from pydantic import BaseModel

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class AIError(Exception):
    """AI provider failure. The message is shown to the user (Spanish).

    ``retryable`` is True for temporary problems (rate limits, timeouts, malformed
    output) and False for ones a retry cannot fix (invalid API key, unknown model).
    """

    def __init__(self, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class AIProvider(ABC):
    """A language model that answers with JSON matching a Pydantic schema."""

    name: str
    model: str

    @abstractmethod
    def generate(self, system: str, prompt: str, schema: type[SchemaT]) -> SchemaT:
        """Send one request and return the parsed response. Raises AIError."""
