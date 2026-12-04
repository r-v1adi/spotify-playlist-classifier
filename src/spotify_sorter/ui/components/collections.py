"""Helpers shared by the UI pages: Spotify error messages, readable playlists, labels."""

from __future__ import annotations

import time

import requests
import spotipy
import streamlit as st

from spotify_sorter.spotify.duplicates import Confidence
from spotify_sorter.spotify.library import fetch_user_playlists
from spotify_sorter.spotify.models import LIKED_SOURCE, PlaylistInfo, Track

SPOTIFY_ERRORS = (spotipy.SpotifyException, requests.RequestException)
"""Errors a Spotify call can raise: API answers and network problems (timeouts…)."""

PLAYLISTS = "readable_playlists"
PLAYLISTS_MAX_AGE = 30
"""Seconds a loaded playlist list is trusted before asking Spotify again, so playlists
deleted, created or changed in Spotify show up without restarting the app."""
LIKED_NAME = "Canciones que te gustan"
READABLE_NOTE = (
    "Solo aparecen tus playlists y las colaborativas: Spotify no deja leer el contenido "
    "de las playlists que solo sigues."
)
CONFIDENCE_LABELS = {
    Confidence.EXACT: "🔴 Seguro",
    Confidence.VERY_LIKELY: "🟠 Muy probable",
    Confidence.POSSIBLE: "🟡 Posible",
}


def readable_playlists(sp: spotipy.Spotify, user_id: str) -> list[PlaylistInfo]:
    """Non-empty playlists whose songs Spotify lets us read.

    Kept for ``PLAYLISTS_MAX_AGE`` seconds so widget clicks don't hit Spotify each
    time; after that, or after ``forget_playlists()``, the list is fetched again.
    """
    cached = st.session_state.get(PLAYLISTS)
    if cached and cached["user"] == user_id and time.time() - cached["at"] < PLAYLISTS_MAX_AGE:
        return cached["items"]
    with st.spinner("Cargando tus playlists…"):
        try:
            found = fetch_user_playlists(sp, user_id)
        except SPOTIFY_ERRORS as exc:
            show_spotify_error(exc)
            return cached["items"] if cached else []
    items = [p for p in found if p.is_readable and p.track_count]
    st.session_state[PLAYLISTS] = {"user": user_id, "at": time.time(), "items": items}
    return items


def forget_playlists() -> None:
    """Drop the loaded playlist list: the next ``readable_playlists`` asks Spotify."""
    st.session_state.pop(PLAYLISTS, None)


def refresh_playlists_button(key: str) -> None:
    """Small button to reload the playlist list right now."""
    st.button(
        "Actualizar lista de playlists",
        icon=":material/refresh:",
        key=key,
        on_click=forget_playlists,
        help="Vuelve a leer tus playlists de Spotify (por si has borrado o creado alguna).",
    )


def source_options(playlists: list[PlaylistInfo]) -> dict[str, str]:
    """Source id -> label, Liked Songs first."""
    return {LIKED_SOURCE: f"❤️ {LIKED_NAME}"} | {
        p.id: f"{p.name} ({p.track_count})" for p in playlists
    }


def show_spotify_error(exc: Exception) -> None:
    """Friendly message for any error in ``SPOTIFY_ERRORS``."""
    if isinstance(exc, requests.RequestException):
        st.error(
            "Spotify está tardando demasiado en responder o no hay conexión a internet. "
            "Espera un momento y vuelve a intentarlo."
        )
    elif getattr(exc, "http_status", None) == 429:
        st.error("Spotify está limitando las peticiones. Espera unos minutos y reinténtalo.")
    else:
        st.error(f"Spotify devolvió un error ({exc.http_status}). Inténtalo de nuevo.")


def track_link(track: Track) -> str:
    return f"https://open.spotify.com/track/{track.id}"


def duration(track: Track) -> str:
    return f"{track.duration_sec // 60}:{track.duration_sec % 60:02d}"


def artists(track: Track) -> str:
    return ", ".join([track.artist, *track.featured_artists])
