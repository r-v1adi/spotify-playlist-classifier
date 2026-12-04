"""Point the app home at a throwaway folder before any spotify_sorter import.

config.py resolves .env and data/ at import time, so this must run first: no test
may ever read or write the real .env or data/ of the checkout.
"""

import os
import shutil
import tempfile

import pytest

_HOME = tempfile.mkdtemp(prefix="spotify-sorter-tests-")
os.environ["SPOTIFY_SORTER_HOME"] = _HOME
for _key in (
    "SPOTIPY_CLIENT_ID",
    "SPOTIPY_CLIENT_SECRET",
    "SPOTIPY_REDIRECT_URI",
    "AI_PROVIDER",
    "AI_MODEL",
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "GROQ_API_KEY",
    "OPENROUTER_API_KEY",
    "GEMINI_CUSTOM_MODELS",
    "OPENAI_CUSTOM_MODELS",
    "GROQ_CUSTOM_MODELS",
    "OPENROUTER_CUSTOM_MODELS",
):
    os.environ.pop(_key, None)


@pytest.fixture
def app_home():
    """Empty app home (fresh .env and data/) for each test that asks for it."""
    for entry in os.listdir(_HOME):
        path = os.path.join(_HOME, entry)
        shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
    yield _HOME


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_HOME, ignore_errors=True)


@pytest.fixture(autouse=True)
def _restore_environ():
    """config.write_env also sets os.environ; undo it so tests stay independent."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)
