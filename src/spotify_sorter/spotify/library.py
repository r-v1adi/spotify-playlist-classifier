"""Fetch Liked Songs and existing playlists into a compact data/library.json.

Pure logic: no Streamlit, no print/input. Progress is reported through callbacks.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import spotipy
from pydantic import BaseModel

from spotify_sorter.spotify.models import LIKED_SOURCE, Library, PlaylistInfo, Track

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int], None]
"""Called as ``on_progress(done, total)``; total is 0 when unknown."""

SyncProgress = Callable[[str, int, int], None]
"""Called as ``on_progress(phase, done, total)``; phase is "liked", "playlists" or "genres"."""

SAVED_TRACKS_PAGE = 50
PLAYLIST_ITEMS_PAGE = 100
PLAYLISTS_PAGE = 50


# ── Pagination ───────────────────────────────────────────────


def iter_pages(sp: spotipy.Spotify, first_page: dict[str, Any] | None) -> Iterator[dict[str, Any]]:
    """Yield a paging object and every following page."""
    page = first_page
    while page:
        yield page
        page = sp.next(page) if page.get("next") else None


def _report(on_progress: ProgressCallback | None, done: int, total: int) -> None:
    if on_progress:
        on_progress(done, total)


def _entry_track(entry: dict[str, Any] | None) -> dict[str, Any] | None:
    """Track object of a saved-track or playlist entry ('track' or newer 'item' key)."""
    if not entry:
        return None
    return entry.get("track") or entry.get("item")


# ── Fetching ─────────────────────────────────────────────────


def fetch_liked_tracks(
    sp: spotipy.Spotify, on_progress: ProgressCallback | None = None
) -> list[Track]:
    """Download every Liked Song, normalized to Track."""
    tracks: list[Track] = []
    seen = 0
    first = sp.current_user_saved_tracks(limit=SAVED_TRACKS_PAGE)
    for page in iter_pages(sp, first):
        total = page.get("total") or 0
        for entry in page.get("items") or []:
            seen += 1
            track = Track.from_spotify(_entry_track(entry), source=LIKED_SOURCE)
            if track:
                tracks.append(track)
        _report(on_progress, seen, total)
    return tracks


def fetch_playlist_tracks(
    sp: spotipy.Spotify,
    playlist_id: str,
    source: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> list[Track]:
    """Download every track of a playlist, normalized to Track."""
    source = source or f"playlist:{playlist_id}"
    tracks: list[Track] = []
    seen = 0
    first = sp.playlist_items(playlist_id, limit=PLAYLIST_ITEMS_PAGE, additional_types=("track",))
    for page in iter_pages(sp, first):
        total = page.get("total") or 0
        for entry in page.get("items") or []:
            seen += 1
            track = Track.from_spotify(_entry_track(entry), source=source)
            if track:
                tracks.append(track)
        _report(on_progress, seen, total)
    return tracks


class PlaylistEntry(BaseModel):
    """One entry of a collection at its real position (local files and episodes too)."""

    position: int
    uri: str | None
    track: Track | None
    """None for entries that are not regular Spotify tracks (local files, episodes)."""


def fetch_entries(
    sp: spotipy.Spotify, source_id: str, on_progress: ProgressCallback | None = None
) -> list[PlaylistEntry]:
    """Every entry of Liked Songs (``"liked"``) or a playlist, with its position."""
    if source_id == LIKED_SOURCE:
        first = sp.current_user_saved_tracks(limit=SAVED_TRACKS_PAGE)
    else:
        first = sp.playlist_items(source_id, limit=PLAYLIST_ITEMS_PAGE, additional_types=("track",))
    source = LIKED_SOURCE if source_id == LIKED_SOURCE else f"playlist:{source_id}"
    entries: list[PlaylistEntry] = []
    for page in iter_pages(sp, first):
        for entry in page.get("items") or []:
            raw = _entry_track(entry)
            entries.append(
                PlaylistEntry(
                    position=len(entries),
                    uri=(raw or {}).get("uri"),
                    track=Track.from_spotify(raw, source=source),
                )
            )
        _report(on_progress, len(entries), page.get("total") or 0)
    return entries


def fetch_collection(
    sp: spotipy.Spotify, source_id: str, on_progress: ProgressCallback | None = None
) -> list[Track]:
    """Every track of Liked Songs (``source_id == "liked"``) or of a playlist, in order."""
    if source_id == LIKED_SOURCE:
        return fetch_liked_tracks(sp, on_progress=on_progress)
    return fetch_playlist_tracks(sp, source_id, on_progress=on_progress)


def fetch_playlist_track_uris(sp: spotipy.Spotify, playlist_id: str) -> set[str]:
    """URIs already in a playlist (local files and episodes included, as Spotify lists them)."""
    uris: set[str] = set()
    first = sp.playlist_items(playlist_id, limit=PLAYLIST_ITEMS_PAGE, additional_types=("track",))
    for page in iter_pages(sp, first):
        for entry in page.get("items") or []:
            track = _entry_track(entry)
            if track and track.get("uri"):
                uris.add(track["uri"])
    return uris


def fetch_user_playlists(sp: spotipy.Spotify, user_id: str) -> list[PlaylistInfo]:
    """Every playlist in the user's library (owned and followed)."""
    playlists: list[PlaylistInfo] = []
    for page in iter_pages(sp, sp.current_user_playlists(limit=PLAYLISTS_PAGE)):
        for raw in page.get("items") or []:
            if not raw or not raw.get("id"):
                continue
            owner_id = (raw.get("owner") or {}).get("id") or ""
            counts = raw.get("tracks") or raw.get("items") or {}
            playlists.append(
                PlaylistInfo(
                    id=raw["id"],
                    name=raw.get("name") or "",
                    owner_id=owner_id,
                    is_owned=owner_id == user_id,
                    collaborative=bool(raw.get("collaborative")),
                    track_count=counts.get("total") or 0,
                    public=raw.get("public"),
                    description=raw.get("description") or "",
                )
            )
    return playlists


def enrich_genres(
    sp: spotipy.Spotify,
    tracks: list[Track],
    known: dict[str, list[str]] | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, list[str]]:
    """Fill ``Track.genres`` from the genres of each track's artists.

    Since February 2026 Spotify no longer offers the batch ``GET /artists?ids=`` to
    Development Mode apps, so each artist is one ``GET /artists/{id}`` request.
    ``known`` (artist id -> genres from a previous sync) avoids repeating requests.
    If Spotify refuses (e.g. rate limit), fetching stops and the remaining artists
    keep empty genres; nothing is raised.

    Returns the updated artist id -> genres mapping, to be stored for the next sync.
    """
    genres_by_artist = dict(known or {})
    artist_ids = dict.fromkeys(aid for t in tracks for aid in t.artist_ids)
    missing = [aid for aid in artist_ids if aid not in genres_by_artist]
    for done, artist_id in enumerate(missing, start=1):
        try:
            artist = sp.artist(artist_id) or {}
        except spotipy.SpotifyException as exc:
            if exc.http_status == 404:
                genres_by_artist[artist_id] = []
                continue
            logger.warning("Stopped fetching artist genres (HTTP %s)", exc.http_status)
            break
        genres_by_artist[artist_id] = artist.get("genres") or []
        _report(on_progress, done, len(missing))

    for track in tracks:
        track.genres = list(
            dict.fromkeys(g for aid in track.artist_ids for g in genres_by_artist.get(aid, []))
        )
    return {aid: genres_by_artist[aid] for aid in artist_ids if aid in genres_by_artist}


# ── Normalization and de-duplication ────────────────────────


def normalize_text(text: str | None) -> str:
    """Lowercase text without bracketed parts, 'remaster' tags or punctuation.

    "Title (feat. X)" and "Title [Video]" become "title", so the same song from two
    sources is merged. "Title - Remix" keeps "remix" and stays a different song.
    """
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"\b\d{4}\s+remaster(ed)?\b", "", text)
    text = re.sub(r"\bremaster(ed)?\b", "", text)
    text = re.sub(r"\([^)]*\)|\[[^\]]*\]", "", text)
    text = re.sub(r"\s(feat\.?|ft\.?|with)\s", " ", f" {text} ")
    text = text.replace("-", " ")
    text = re.sub(r"[^\w ]", "", text)
    return " ".join(text.split())


def dedupe_key(track: Track) -> str:
    """Identity of a song across sources: normalized primary artist + title."""
    return f"{normalize_text(track.artist)}|{normalize_text(track.title)}"


def merge_tracks(*sources: Iterable[Track]) -> list[Track]:
    """Merge track lists, keeping the first copy of each song and joining its sources.

    The result is sorted by artist, then title.
    """
    unique: dict[str, Track] = {}
    for tracks in sources:
        for track in tracks:
            key = dedupe_key(track)
            kept = unique.get(key)
            if kept is None:
                unique[key] = track.model_copy(deep=True)
            else:
                kept.sources.extend(s for s in track.sources if s not in kept.sources)
    return sorted(unique.values(), key=lambda t: (t.artist.lower(), t.title.lower()))


# ── Full sync ────────────────────────────────────────────────


def sync_library(
    sp: spotipy.Spotify,
    user_id: str,
    extra_playlist_ids: Iterable[str] = (),
    fetch_genres: bool = True,
    previous: Library | None = None,
    on_progress: SyncProgress | None = None,
) -> Library:
    """Build a Library from Liked Songs plus the songs of ``extra_playlist_ids``.

    ``extra_playlist_ids``: playlists whose songs should also be classified (e.g. music
    imported from another service). They must be owned by the user or collaborative:
    Spotify only returns the contents of those. ``previous`` reuses already-known artist
    genres. Save the result with ``Library.save``.
    """

    def phase(name: str) -> ProgressCallback | None:
        return (lambda done, total: on_progress(name, done, total)) if on_progress else None

    liked = fetch_liked_tracks(sp, on_progress=phase("liked"))
    extra = [
        fetch_playlist_tracks(sp, pid, on_progress=phase("playlists")) for pid in extra_playlist_ids
    ]
    tracks = merge_tracks(liked, *extra)
    artist_genres = previous.artist_genres if previous else {}
    if fetch_genres:
        artist_genres = enrich_genres(sp, tracks, artist_genres, on_progress=phase("genres"))
    playlists = fetch_user_playlists(sp, user_id)
    return Library(user_id=user_id, tracks=tracks, playlists=playlists, artist_genres=artist_genres)
