"""Remove the repeated songs the user chose. Runs with dry_run=True by default.

Pure logic: no Streamlit, no print/input. Messages for the user are in Spanish.

Spotify's ``DELETE /playlists/{id}/items`` removes *every* occurrence of a URI (removing
a single position is no longer documented). So, in a playlist:

1. the playlist is read again and compared with the analysed snapshot; if it changed,
   nothing is touched;
2. every chosen URI is removed (all its copies);
3. the copies the user wants to keep are added back at their original position.
   Only their "date added" changes.

Liked Songs cannot hold the same track twice, so the chosen tracks are just unsaved
(needs the ``user-library-modify`` scope).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import requests
import spotipy
from pydantic import BaseModel, Field

from spotify_sorter.spotify.library import fetch_entries
from spotify_sorter.spotify.models import LIKED_SOURCE

logger = logging.getLogger(__name__)

REMOVE_BATCH = 100
UNSAVE_BATCH = 40


class RemovalPlan(BaseModel):
    """Entries of one collection the user decided to delete."""

    source_id: str
    """"liked" or a playlist id."""
    name: str
    positions: list[int]
    """Positions (in the analysed snapshot) of the entries to delete."""
    entry_uris: list[str | None]
    """Every entry of the collection when analysed."""


class RemovalResult(BaseModel):
    source_id: str
    name: str
    dry_run: bool = True
    removed: int = 0
    readded: int = 0
    """Kept copies of a removed URI that were (or would be) added back."""
    lost_uris: list[str] = Field(default_factory=list)
    """Kept copies that could not be added back: the user must re-add them."""
    error: str | None = None


def remove_entries(sp: spotipy.Spotify, plan: RemovalPlan, dry_run: bool = True) -> RemovalResult:
    """Delete the planned entries. With ``dry_run=True`` only read requests are made."""
    result = RemovalResult(source_id=plan.source_id, name=plan.name, dry_run=dry_run)
    positions = sorted(set(plan.positions))
    if not positions:
        return result
    try:
        if any(p >= len(plan.entry_uris) or not plan.entry_uris[p] for p in positions):
            result.error = "La selección no coincide con el análisis. Vuelve a buscar."
            return result
        if plan.source_id == LIKED_SOURCE:
            return _unsave(sp, plan, positions, result)
        return _remove_from_playlist(sp, plan, positions, result)
    except (spotipy.SpotifyException, requests.RequestException) as exc:
        logger.warning("Removing from %r failed: %s", plan.name, exc)
        result.error = _user_message(exc)
        return result


def remove_all(
    sp: spotipy.Spotify, plans: Iterable[RemovalPlan], dry_run: bool = True
) -> list[RemovalResult]:
    return [remove_entries(sp, plan, dry_run) for plan in plans if plan.positions]


def _unsave(sp, plan: RemovalPlan, positions: list[int], result: RemovalResult) -> RemovalResult:
    uris = list(dict.fromkeys(plan.entry_uris[p] for p in positions))
    result.removed = len(uris)
    if result.dry_run:
        return result
    for i in range(0, len(uris), UNSAVE_BATCH):
        sp.current_user_saved_tracks_delete(uris[i : i + UNSAVE_BATCH])
    return result


def _remove_from_playlist(
    sp, plan: RemovalPlan, positions: list[int], result: RemovalResult
) -> RemovalResult:
    current = [e.uri for e in fetch_entries(sp, plan.source_id)]
    if current != plan.entry_uris:
        result.error = (
            f"«{plan.name}» ha cambiado desde el análisis. Vuelve a buscar repetidas "
            "antes de borrar; no se ha tocado nada."
        )
        return result

    delete = set(positions)
    affected = {current[p] for p in delete}
    # Copies of an affected URI the user keeps, with their position once the rest is gone.
    keep = [
        (p - sum(d < p for d in delete), uri)
        for p, uri in enumerate(current)
        if uri in affected and p not in delete
    ]
    result.removed = len(delete)
    result.readded = len(keep)
    if result.dry_run:
        return result

    uris = sorted(affected)
    for i in range(0, len(uris), REMOVE_BATCH):
        sp.playlist_remove_all_occurrences_of_items(plan.source_id, uris[i : i + REMOVE_BATCH])
    # Ascending order: every earlier entry is already in place when one is inserted.
    for target, uri in keep:
        if not _add_back(sp, plan.source_id, uri, target):
            result.lost_uris.append(uri)
    if result.lost_uris:
        result.readded -= len(result.lost_uris)
        result.error = (
            f"Se borraron las copias, pero {len(result.lost_uris)} canciones que querías "
            f"conservar no se pudieron volver a añadir a «{plan.name}». Añádelas a mano."
        )
    return result


def _add_back(sp, playlist_id: str, uri: str, position: int) -> bool:
    for attempt in range(2):
        try:
            sp.playlist_add_items(playlist_id, [uri], position=position)
            return True
        except (spotipy.SpotifyException, requests.RequestException) as exc:
            logger.warning("Re-adding %s failed (attempt %d): %s", uri, attempt + 1, exc)
    return False


def _user_message(exc: Exception) -> str:
    if isinstance(exc, spotipy.SpotifyException):
        if exc.http_status == 401:
            return "La sesión de Spotify ha caducado. Vuelve a conectar tu cuenta."
        if exc.http_status == 403:
            return (
                "Spotify no ha dado permiso para borrar. Si es en «Me gusta», vuelve a "
                "conectar tu cuenta en el Paso 1 para conceder el nuevo permiso."
            )
        if exc.http_status == 429:
            return "Spotify está limitando las peticiones. Espera un minuto y reinténtalo."
        return f"Spotify devolvió un error ({exc.http_status})."
    return "No se ha podido conectar con Spotify. Revisa tu conexión a internet."
