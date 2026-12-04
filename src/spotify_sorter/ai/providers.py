"""Gemini, OpenAI and OpenAI-compatible (Groq, OpenRouter) providers (Structured Outputs).

SDKs are imported lazily so the app works with only the provider in use installed.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, ValidationError

from spotify_sorter.ai.base import AIError, AIProvider, SchemaT
from spotify_sorter.config import AI_PROVIDERS, AISettings

logger = logging.getLogger(__name__)

_INVALID_KEY = "La API Key de {name} no es válida o no tiene permiso. Revísala en la configuración."
_RATE_LIMIT = "{name} está limitando las peticiones o se ha agotado tu cuota. Inténtalo en un rato."
_UNKNOWN_MODEL = (
    "El modelo '{model}' no está disponible en {name}. Elige otro modelo en el selector."
)
_CONNECTION = "No se ha podido conectar con {name}. Revisa tu conexión a internet."
_BAD_OUTPUT = "{name} devolvió una respuesta incompleta o con formato incorrecto."
_SERVER = "{name} ha tenido un error temporal ({code}). Reintentando…"


def _error_for_status(name: str, model: str, code: int | None) -> AIError:
    if code in (401, 403):
        return AIError(_INVALID_KEY.format(name=name))
    if code == 404:
        return AIError(_UNKNOWN_MODEL.format(name=name, model=model))
    if code == 429:
        return AIError(_RATE_LIMIT.format(name=name), retryable=True)
    if code == 400:
        return AIError(f"{name} rechazó la petición (400).")
    return AIError(_SERVER.format(name=name, code=code), retryable=True)


def _network_errors() -> tuple[type[BaseException], ...]:
    """Network exception classes of whichever HTTP client google-genai uses."""
    classes: list[type[BaseException]] = [OSError]
    for module_name in ("httpx2", "httpx"):
        try:
            module = __import__(module_name)
        except ImportError:
            continue
        classes.append(module.RequestError)
    return tuple(classes)


class GeminiProvider(AIProvider):
    name = "Gemini"

    def __init__(self, api_key: str, model: str, client: Any | None = None) -> None:
        self.model = model
        if client is None:
            from google import genai

            client = genai.Client(api_key=api_key)
        self._client = client

    def generate(self, system: str, prompt: str, schema: type[SchemaT]) -> SchemaT:
        from google.genai import errors, types

        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.2,
        )
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=prompt, config=config
            )
        except errors.APIError as exc:
            logger.warning("Gemini API error %s: %s", exc.code, exc.message)
            raise _error_for_status(self.name, self.model, exc.code) from exc
        except _network_errors() as exc:
            raise AIError(_CONNECTION.format(name=self.name), retryable=True) from exc

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, schema):
            return parsed
        try:
            return schema.model_validate_json(response.text or "")
        except (ValidationError, ValueError) as exc:
            raise AIError(_BAD_OUTPUT.format(name=self.name), retryable=True) from exc


class OpenAIProvider(AIProvider):
    """OpenAI, or any OpenAI-compatible API when ``base_url`` is given.

    OpenAI itself uses the Responses API. Compatible services (Groq, OpenRouter…)
    use Chat Completions with a JSON Schema ``response_format``, which they all support.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        client: Any | None = None,
        base_url: str | None = None,
        name: str = "OpenAI",
    ) -> None:
        self.model = model
        self.name = name
        self._compatible = base_url is not None
        if client is None:
            import openai

            client = openai.OpenAI(api_key=api_key, base_url=base_url)
        self._client = client

    def generate(self, system: str, prompt: str, schema: type[SchemaT]) -> SchemaT:
        import openai

        try:
            parsed = (
                self._chat_completion(system, prompt, schema)
                if self._compatible
                else self._client.responses.parse(
                    model=self.model, instructions=system, input=prompt, text_format=schema
                ).output_parsed
            )
        except openai.APIConnectionError as exc:  # includes timeouts
            raise AIError(_CONNECTION.format(name=self.name), retryable=True) from exc
        except openai.APIStatusError as exc:
            logger.warning("%s API error %s", self.name, exc.status_code)
            raise _error_for_status(self.name, self.model, exc.status_code) from exc
        except (ValidationError, ValueError, openai.LengthFinishReasonError) as exc:
            raise AIError(_BAD_OUTPUT.format(name=self.name), retryable=True) from exc

        if not isinstance(parsed, schema):
            raise AIError(_BAD_OUTPUT.format(name=self.name), retryable=True)
        return parsed

    def _chat_completion(self, system: str, prompt: str, schema: type[SchemaT]) -> Any:
        completion = self._client.chat.completions.parse(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            response_format=schema,
            temperature=0.2,
        )
        return completion.choices[0].message.parsed if completion.choices else None


def create_provider(settings: AISettings) -> AIProvider:
    """Build the provider described by ``settings`` (see config.load_ai_settings)."""
    key = settings.api_key.get_secret_value()
    if settings.provider == "gemini":
        return GeminiProvider(key, settings.model)
    spec = AI_PROVIDERS[settings.provider]
    return OpenAIProvider(key, settings.model, base_url=spec.base_url, name=spec.label)


class _Ping(BaseModel):
    ok: bool


def verify_provider(provider: AIProvider) -> None:
    """Make one tiny structured request to check the key and model. Raises AIError."""
    provider.generate("Reply with ok set to true.", "ping", _Ping)
