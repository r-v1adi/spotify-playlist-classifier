"""Load and validate settings from .env (Pydantic), and define local paths under data/.

Every user-specific file (OAuth token cache, library, AI caches, downloaded local models)
lives under ``DATA_DIR``, which is ignored by Git.

Running from a source checkout, ``.env`` and ``data/`` sit at the repository root. If the
package is installed elsewhere (e.g. site-packages) they go to ``~/.spotify-sorter``.
``SPOTIFY_SORTER_HOME`` overrides both.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values, set_key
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

AIProviderName = Literal["gemini", "openai"]

DEFAULT_AI_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-5-mini",
}
AI_KEY_VARS: dict[str, str] = {
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
}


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


def load_ai_settings(env_path: Path = ENV_PATH) -> AISettings | None:
    """Read AI_PROVIDER, its API key and optional AI_MODEL; None if incomplete."""
    provider = read_env("AI_PROVIDER", env_path).lower() or "gemini"
    if provider not in AI_KEY_VARS:
        return None
    api_key = read_env(AI_KEY_VARS[provider], env_path)
    if not api_key:
        return None
    model = read_env("AI_MODEL", env_path) or DEFAULT_AI_MODELS[provider]
    return AISettings(provider=provider, api_key=SecretStr(api_key), model=model)


def write_env(values: dict[str, str], env_path: Path = ENV_PATH) -> None:
    """Set keys in the .env file, creating it readable only by the current user."""
    env_path.parent.mkdir(parents=True, exist_ok=True)
    if not env_path.exists():
        env_path.touch(mode=0o600)
    for key, value in values.items():
        set_key(env_path, key, value, quote_mode="never")
        os.environ[key] = value


def save_ai_settings(settings: AISettings, env_path: Path = ENV_PATH) -> None:
    """Persist the chosen provider, its API key and model to .env."""
    write_env(
        {
            "AI_PROVIDER": settings.provider,
            AI_KEY_VARS[settings.provider]: settings.api_key.get_secret_value(),
            "AI_MODEL": settings.model,
        },
        env_path,
    )
