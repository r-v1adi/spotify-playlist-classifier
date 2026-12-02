"""Create or update Spotify playlists. Runs with dry_run=True by default.

``upload_playlists`` works by playlist name (step 4); ``add_to_playlist`` adds to a
given playlist id (the playlist comparison tool).

Behaviour:
- an owned playlist with the same name is reused instead of creating a duplicate;
- only songs not already in the playlist are added (nothing is ever removed);
- songs are added in batches of 100; if a batch fails, songs are retried one by one
  and the ones Spotify rejects are reported.

Pure logic: no Streamlit, no print/input. Progress is reported through callbacks.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable

import requests
import spotipy
from pydantic import BaseModel, Field, field_validator

from spotify_sorter.spotify.library import fetch_playlist_track_uris, fetch_user_playlists

logger = logging.getLogger(__name__)

ADD_ITEMS_BATCH = 100

UploadProgress = Callable[[int, int, str], None]
"""Called as ``on_progress(done_playlists, total_playlists, playlist_name)``."""

_TRACK_ID = re.compile(r"^[A-Za-z0-9]{22}$")
_TRACK_URI = re.compile(r"^spotify:track:[A-Za-z0-9]{22}$")


class PlaylistPlan(BaseModel):
    """A playlist the user wants on Spotify and the songs it should contain."""

    name: str
    description: str = ""
    track_uris: list[str] = Field(default_factory=list)
    public: bool = False

    @field_validator("name")
    @classmethod
    def _name_not_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("el nombre de la playlist no puede estar vacío")
        return value

    @field_validator("track_uris")
    @classmethod
    def _normalize_uris(cls, values: list[str]) -> list[str]:
        """Accept ids or URIs, drop invalid entries and duplicates, keep order."""
        return list(dict.fromkeys(uri for v in values if (uri := to_track_uri(v))))


class PlaylistResult(BaseModel):
    """What happened (or would happen, in dry run) to one playlist."""

    name: str
    playlist_id: str | None = None
    created: bool = False
    added: int = 0
    already_present: int = 0
    failed_uris: list[str] = Field(default_factory=list)
    error: str | None = None
    dry_run: bool = True


class UploadReport(BaseModel):
    dry_run: bool
    results: list[PlaylistResult] = Field(default_factory=list)

    @property
    def total_added(self) -> int:
        return sum(r.added for r in self.results)

    @property
    def has_errors(self) -> bool:
        return any(r.error or r.failed_uris for r in self.results)


def to_track_uri(value: str) -> str | None:
    """'spotify:track:<id>' for a track id or URI; None if it is not one."""
    value = value.strip()
    if _TRACK_URI.match(value):
        return value
    if _TRACK_ID.match(value):
        return f"spotify:track:{value}"
    return None


def upload_playlists(
    sp: spotipy.Spotify,
    user_id: str,
    plans: Iterable[PlaylistPlan],
    dry_run: bool = True,
    on_progress: UploadProgress | None = None,
) -> UploadReport:
    """Create/update every planned playlist on Spotify.

    With ``dry_run=True`` (the default) only read requests are made: the report says
    which playlists would be created and how many songs would be added.
    """
    plans = [p for p in plans if p.track_uris]
    owned: dict[str, str] = {}
    for info in fetch_user_playlists(sp, user_id):
        if info.is_owned:
            owned.setdefault(info.name, info.id)

    report = UploadReport(dry_run=dry_run)
    for index, plan in enumerate(plans):
        if on_progress:
            on_progress(index, len(plans), plan.name)
        result = _upload_one(sp, plan, owned.get(plan.name), dry_run)
        if result.created and result.playlist_id:
            owned[plan.name] = result.playlist_id
        report.results.append(result)
    if on_progress:
        on_progress(len(plans), len(plans), "")
    return report


def add_to_playlist(
    sp: spotipy.Spotify,
    playlist_id: str,
    playlist_name: str,
    track_uris: Iterable[str],
    dry_run: bool = True,
) -> PlaylistResult:
    """Add songs to an existing playlist, chosen by id (never creates one).

    Same rules as ``upload_playlists``: songs already in the playlist are skipped,
    nothing is removed, and with ``dry_run=True`` (the default) nothing is written.
    Works with collaborative playlists too, which ``upload_playlists`` (by name) cannot.
    """
    plan = PlaylistPlan(name=playlist_name, track_uris=list(track_uris))
    return _upload_one(sp, plan, playlist_id, dry_run)


def _upload_one(
    sp: spotipy.Spotify, plan: PlaylistPlan, existing_id: str | None, dry_run: bool
) -> PlaylistResult:
    result = PlaylistResult(name=plan.name, playlist_id=existing_id, dry_run=dry_run)
    try:
        present = fetch_playlist_track_uris(sp, existing_id) if existing_id else set()
        to_add = [uri for uri in plan.track_uris if uri not in present]
        result.already_present = len(plan.track_uris) - len(to_add)

        if dry_run:
            result.created = existing_id is None
            result.added = len(to_add)
            return result

        if existing_id is None:
            if not to_add:
                return result
            created = sp.current_user_playlist_create(
                name=plan.name, public=plan.public, description=plan.description
            )
            if not created or not created.get("id"):
                result.error = "Spotify no devolvió la playlist creada."
                return result
            result.playlist_id = created["id"]
            result.created = True

        result.added, result.failed_uris = _add_items(sp, result.playlist_id, to_add)
    except (spotipy.SpotifyException, requests.RequestException) as exc:
        logger.warning("Upload of playlist %r failed: %s", plan.name, exc)
        result.error = _user_message(exc)
    return result


def _add_items(sp: spotipy.Spotify, playlist_id: str, uris: list[str]) -> tuple[int, list[str]]:
    """Add in batches of 100; on a failed batch, retry one by one to isolate bad URIs."""
    added, failed = 0, []
    for i in range(0, len(uris), ADD_ITEMS_BATCH):
        batch = uris[i : i + ADD_ITEMS_BATCH]
        try:
            sp.playlist_add_items(playlist_id, batch)
            added += len(batch)
            continue
        except spotipy.SpotifyException as exc:
            if exc.http_status in (401, 403):
                raise
            logger.info("Batch failed (HTTP %s); retrying one by one", exc.http_status)
        for uri in batch:
            try:
                sp.playlist_add_items(playlist_id, [uri])
                added += 1
            except spotipy.SpotifyException as exc:
                if exc.http_status in (401, 403):
                    raise
                failed.append(uri)
    return added, failed


def _user_message(exc: Exception) -> str:
    if isinstance(exc, spotipy.SpotifyException):
        if exc.http_status == 401:
            return "La sesión de Spotify ha caducado. Vuelve a conectar tu cuenta."
        if exc.http_status == 403:
            return "Spotify no ha dado permiso para modificar esta playlist."
        if exc.http_status == 429:
            return "Spotify está limitando las peticiones. Espera un minuto y reinténtalo."
        return f"Spotify devolvió un error ({exc.http_status})."
    return "No se ha podido conectar con Spotify. Revisa tu conexión a internet."
