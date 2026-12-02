"""Session state helpers shared by every step of the UI."""

from __future__ import annotations

import spotipy
import streamlit as st

from spotify_sorter.ai.classifier import ClassificationCache, load_targets
from spotify_sorter.auth.spotify_auth import (
    SpotifyAuthError,
    SpotifyUser,
    build_auth_manager,
    get_spotify_client,
    has_cached_token,
    load_credentials,
    verify_connection,
)
from spotify_sorter.classifiers.base import ClassificationResult, TargetPlaylist, load_result
from spotify_sorter.classifiers.local_embeddings import SentenceTransformerEncoder
from spotify_sorter.classifiers.presets import preset_playlists
from spotify_sorter.config import LIBRARY_PATH, AISettings, load_ai_settings
from spotify_sorter.spotify.models import Library

SPOTIFY = "spotify_client"
SPOTIFY_USER = "spotify_user"
LIBRARY = "library"
TARGETS = "targets"
PAGES = "pages"


def spotify_connected() -> bool:
    return SPOTIFY in st.session_state


def get_spotify() -> tuple[spotipy.Spotify, SpotifyUser] | None:
    """The connected client, reconnecting silently from the cached token if possible."""
    if spotify_connected():
        return st.session_state[SPOTIFY], st.session_state[SPOTIFY_USER]
    credentials = load_credentials()
    if credentials is None:
        return None
    manager = build_auth_manager(credentials)
    if not has_cached_token(manager):
        return None
    try:
        sp = get_spotify_client(manager)
        user = verify_connection(sp)
    except SpotifyAuthError:
        return None
    set_spotify(sp, user)
    return sp, user


def set_spotify(sp: spotipy.Spotify, user: SpotifyUser) -> None:
    st.session_state[SPOTIFY] = sp
    st.session_state[SPOTIFY_USER] = user


def forget_spotify() -> None:
    st.session_state.pop(SPOTIFY, None)
    st.session_state.pop(SPOTIFY_USER, None)


def get_ai_settings() -> AISettings | None:
    return load_ai_settings()


def get_library() -> Library | None:
    if LIBRARY not in st.session_state:
        try:
            st.session_state[LIBRARY] = Library.load(LIBRARY_PATH)
        except ValueError:
            st.session_state[LIBRARY] = None
    return st.session_state[LIBRARY]


def set_library(library: Library) -> None:
    st.session_state[LIBRARY] = library


def get_targets() -> list[TargetPlaylist]:
    """Saved target playlists; the 6 presets until the user saves their own."""
    if TARGETS not in st.session_state:
        saved = load_targets()
        st.session_state[TARGETS] = preset_playlists() if saved is None else saved
    return st.session_state[TARGETS]


def set_targets(targets: list[TargetPlaylist]) -> None:
    st.session_state[TARGETS] = targets


def get_cache() -> ClassificationCache:
    return ClassificationCache()


def get_result(targets: list[TargetPlaylist]) -> ClassificationResult | None:
    """Last classification, if it was made for exactly these playlists."""
    return load_result(targets)


@st.cache_resource(show_spinner=False)
def get_encoder() -> SentenceTransformerEncoder:
    """One local model per server process (loading it takes a few seconds)."""
    return SentenceTransformerEncoder()


def go_to(page_key: str) -> None:
    """Switch to another step (pages are registered by app.py)."""
    st.switch_page(st.session_state[PAGES][page_key])
