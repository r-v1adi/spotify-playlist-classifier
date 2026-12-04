"""Load and validate settings from .env (Pydantic), and define local paths under data/.

Every user-specific file (OAuth token cache, library, AI caches, downloaded local models)
lives under ``DATA_DIR``, which is ignored by Git.

Running from a source checkout, ``.env`` and ``data/`` sit at the repository root. If the
package is installed elsewhere (e.g. site-packages) they go to ``~/.spotify-sorter``.
``SPOTIFY_SORTER_HOME`` overrides both.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values, set_key, unset_key
from pydantic import BaseModel, SecretStr


def _app_home() -> Path:
    if override := os.environ.get("SPOTIFY_SORTER_HOME"):
        return Path(override).expanduser().resolve()
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / "pyproject.toml").exists():
        return checkout
    return Path.home() / ".spotify-sorter"


PROJECT_ROOT = _app_home()
ENV_PATH = PROJECT_ROOT / ".env"
DATA_DIR = PROJECT_ROOT / "data"
LIBRARY_PATH = DATA_DIR / "library.json"
SPOTIFY_TOKEN_CACHE = DATA_DIR / ".cache"
CLASSIFICATION_CACHE_PATH = DATA_DIR / "classification_cache.json"
TARGETS_PATH = DATA_DIR / "target_playlists.json"
RESULT_PATH = DATA_DIR / "classification_result.json"
EMBEDDINGS_CACHE_PATH = DATA_DIR / "embeddings_cache.npz"
MODELS_DIR = DATA_DIR / "models"

AIProviderName = Literal["gemini", "openai", "groq", "openrouter"]


@dataclass(frozen=True)
class AIProviderSpec:
    """Static facts about one AI provider. ``models[0]`` is the default model."""

    label: str
    key_var: str
    models: tuple[str, ...]
    base_url: str | None = None
    """OpenAI-compatible endpoint; None means the provider's own SDK/API."""


AI_PROVIDERS: dict[str, AIProviderSpec] = {
    "gemini": AIProviderSpec(
        label="Google Gemini",
        key_var="GEMINI_API_KEY",
        models=(
            "gemini-3.5-flash-lite",
            "gemini-3.8-flash",
            "gemini-4-hydrogen",
            "gemini-2.5-flash",
        ),
    ),
    "openai": AIProviderSpec(
        label="OpenAI",
        key_var="OPENAI_API_KEY",
        models=("gpt-5-mini", "gpt-5-nano", "gpt-5"),
    ),
    "groq": AIProviderSpec(
        label="Groq",
        key_var="GROQ_API_KEY",
        models=("openai/gpt-oss-120b", "openai/gpt-oss-20b", "moonshotai/kimi-k2-instruct-0905"),
        base_url="https://api.groq.com/openai/v1",
    ),
    "openrouter": AIProviderSpec(
        label="OpenRouter",
        key_var="OPENROUTER_API_KEY",
        models=("openai/gpt-5-mini", "google/gemini-2.5-flash", "openai/gpt-oss-120b"),
        base_url="https://openrouter.ai/api/v1",
    ),
}
DEFAULT_AI_MODELS: dict[str, str] = {name: spec.models[0] for name, spec in AI_PROVIDERS.items()}
AI_KEY_VARS: dict[str, str] = {name: spec.key_var for name, spec in AI_PROVIDERS.items()}


class AISettings(BaseModel):
    """Which AI provider to use and how to authenticate with it."""

    provider: AIProviderName
    api_key: SecretStr
    model: str


def read_env(key: str, env_path: Path = ENV_PATH) -> str:
    """Value of ``key`` from the process environment, falling back to the .env file."""
    value = os.environ.get(key)
    if not value and env_path.exists():
        value = dotenv_values(env_path).get(key)
    return (value or "").strip()


def saved_ai_keys(env_path: Path = ENV_PATH) -> dict[str, SecretStr]:
    """API keys stored for each provider (only providers that have one)."""
    keys = {name: read_env(var, env_path) for name, var in AI_KEY_VARS.items()}
    return {name: SecretStr(key) for name, key in keys.items() if key}


def load_ai_settings(env_path: Path = ENV_PATH) -> AISettings | None:
    """The active provider (AI_PROVIDER), its API key and model (AI_MODEL).

    If the chosen provider has no key, falls back to the first provider that has one
    (with its default model). None if no key is stored at all.
    """
    keys = saved_ai_keys(env_path)
    if not keys:
        return None
    provider = read_env("AI_PROVIDER", env_path).lower() or "gemini"
    if provider in keys:
        model = read_env("AI_MODEL", env_path) or DEFAULT_AI_MODELS[provider]
    else:
        provider = next(iter(keys))
        model = DEFAULT_AI_MODELS[provider]
    return AISettings(provider=provider, api_key=keys[provider], model=model)


def write_env(values: dict[str, str], env_path: Path = ENV_PATH) -> None:
    """Set keys in the .env file, creating it readable only by the current user."""
    env_path.parent.mkdir(parents=True, exist_ok=True)
    if not env_path.exists():
        env_path.touch(mode=0o600)
    for key, value in values.items():
        set_key(env_path, key, value, quote_mode="never")
        os.environ[key] = value


def remove_env(keys: list[str], env_path: Path = ENV_PATH) -> None:
    """Delete keys from the .env file and from the process environment."""
    for key in keys:
        if env_path.exists() and key in dotenv_values(env_path):
            unset_key(env_path, key, quote_mode="never")
        os.environ.pop(key, None)


def _custom_models_var(provider: str) -> str:
    return f"{provider.upper()}_CUSTOM_MODELS"


def custom_models(provider: str, env_path: Path = ENV_PATH) -> list[str]:
    """Models the user typed for this provider (not in the preset list), oldest first."""
    raw = read_env(_custom_models_var(provider), env_path)
    return [m for m in (part.strip() for part in raw.split(",")) if m]


def model_options(provider: str, env_path: Path = ENV_PATH) -> list[str]:
    """Preset models of the provider followed by the ones the user added."""
    presets = list(AI_PROVIDERS[provider].models)
    return presets + [m for m in custom_models(provider, env_path) if m not in presets]


def remember_model(provider: str, model: str, env_path: Path = ENV_PATH) -> None:
    """Keep a typed model name so it shows up in the model list from now on."""
    model = model.strip()
    if not model or "," in model or model in model_options(provider, env_path):
        return
    models = [*custom_models(provider, env_path), model]
    write_env({_custom_models_var(provider): ",".join(models)}, env_path)


def forget_model(provider: str, model: str, env_path: Path = ENV_PATH) -> None:
    """Remove a model the user added; if it was the active one, use the default."""
    models = [m for m in custom_models(provider, env_path) if m != model]
    var = _custom_models_var(provider)
    if models:
        write_env({var: ",".join(models)}, env_path)
    else:
        remove_env([var], env_path)
    active = load_ai_settings(env_path)
    if active and active.provider == provider and active.model == model:
        set_active_ai(provider, DEFAULT_AI_MODELS[provider], env_path)


def save_ai_settings(settings: AISettings, env_path: Path = ENV_PATH) -> None:
    """Store the provider's API key and make it the active provider and model.

    Keys of other providers are kept, so several can be stored at once.
    """
    write_env(
        {
            AI_KEY_VARS[settings.provider]: settings.api_key.get_secret_value(),
            "AI_PROVIDER": settings.provider,
            "AI_MODEL": settings.model,
        },
        env_path,
    )
    remember_model(settings.provider, settings.model, env_path)


def set_active_ai(provider: str, model: str, env_path: Path = ENV_PATH) -> None:
    """Choose which stored key and model the app uses."""
    if provider not in AI_PROVIDERS:
        raise ValueError(f"unknown AI provider {provider!r}")
    model = model.strip() or DEFAULT_AI_MODELS[provider]
    write_env({"AI_PROVIDER": provider, "AI_MODEL": model}, env_path)
    remember_model(provider, model, env_path)


def delete_ai_key(provider: str, env_path: Path = ENV_PATH) -> None:
    """Forget a provider's key; if it was active, switch to another stored one."""
    active = load_ai_settings(env_path)
    was_active = active is not None and active.provider == provider
    remove_env([AI_KEY_VARS[provider]], env_path)
    if not was_active:
        return
    if remaining := saved_ai_keys(env_path):
        other = next(iter(remaining))
        set_active_ai(other, DEFAULT_AI_MODELS[other], env_path)
    else:
        remove_env(["AI_PROVIDER", "AI_MODEL"], env_path)
