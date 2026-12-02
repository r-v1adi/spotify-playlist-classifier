"""Helpers shared by the UI pages: Spotify error messages, readable playlists, labels."""

from __future__ import annotations

import requests
import spotipy
import streamlit as st

from spotify_sorter.spotify.duplicates import Confidence
from spotify_sorter.spotify.library import fetch_user_playlists
from spotify_sorter.spotify.models import LIKED_SOURCE, PlaylistInfo, Track

SPOTIFY_ERRORS = (spotipy.SpotifyException, requests.RequestException)
"""Errors a Spotify call can raise: API answers and network problems (timeouts…)."""

PLAYLISTS = "readable_playlists"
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
    """Non-empty playlists whose songs Spotify lets us read (cached for the session)."""
    if PLAYLISTS not in st.session_state:
        with st.spinner("Cargando tus playlists…"):
            try:
                found = fetch_user_playlists(sp, user_id)
            except SPOTIFY_ERRORS as exc:
                show_spotify_error(exc)
                return []
        st.session_state[PLAYLISTS] = [p for p in found if p.is_readable and p.track_count]
    return st.session_state[PLAYLISTS]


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
