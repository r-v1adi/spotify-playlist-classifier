"""Compact Pydantic models for the user's Spotify library.

Raw Spotify objects are large; we keep only what the classifier and the uploader need.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

LIKED_SOURCE = "liked"


class Track(BaseModel):
    """A single song, normalized from a Spotify track object."""

    model_config = ConfigDict(extra="ignore")

    id: str
    uri: str
    title: str
    artist: str
    artist_ids: list[str] = Field(default_factory=list)
    featured_artists: list[str] = Field(default_factory=list)
    album: str = ""
    year: int | None = None
    duration_sec: int = 0
    explicit: bool = False
    popularity: int | None = None
    genres: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)

    @classmethod
    def from_spotify(cls, raw: dict[str, Any] | None, source: str) -> Track | None:
        """Build a Track from a raw Spotify track object.

        Returns None for objects that cannot be added to a playlist: local files,
        podcast episodes, unavailable tracks without an id, or tracks without artists.
        """
        if not raw or raw.get("is_local") or raw.get("type", "track") != "track":
            return None
        track_id = raw.get("id")
        artists = [a for a in raw.get("artists") or [] if a and a.get("name")]
        if not track_id or not artists:
            return None

        album = raw.get("album") or {}
        return cls(
            id=track_id,
            uri=raw.get("uri") or f"spotify:track:{track_id}",
            title=raw.get("name") or "",
            artist=artists[0]["name"],
            artist_ids=[a["id"] for a in artists if a.get("id")],
            featured_artists=[a["name"] for a in artists[1:]],
            album=album.get("name") or "",
            year=_parse_year(album.get("release_date")),
            duration_sec=int((raw.get("duration_ms") or 0) / 1000),
            explicit=bool(raw.get("explicit", False)),
            popularity=raw.get("popularity"),
            sources=[source],
        )

    def to_ai_payload(self) -> dict[str, Any]:
        """Minimal metadata sent to the AI provider (no URIs, no user data)."""
        return {
            "id": self.id,
            "title": self.title,
            "artist": self.artist,
            "year": self.year,
            "genres": self.genres,
        }


class PlaylistInfo(BaseModel):
    """Summary of one of the user's existing playlists (tracks are not stored)."""

    id: str
    name: str
    owner_id: str
    is_owned: bool
    collaborative: bool = False
    track_count: int = 0
    public: bool | None = None
    description: str = ""

    @property
    def is_readable(self) -> bool:
        """Spotify only returns the songs of playlists the user owns or collaborates on."""
        return self.is_owned or self.collaborative


class Library(BaseModel):
    """Snapshot of the user's library, stored in data/library.json."""

    user_id: str
    synced_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    tracks: list[Track] = Field(default_factory=list)
    playlists: list[PlaylistInfo] = Field(default_factory=list)
    artist_genres: dict[str, list[str]] = Field(default_factory=dict)
    """Artist id -> genres, reused by the next sync to save requests."""
    genres_pending: int = 0
    """Artists whose genres could not be fetched yet (the next sync retries them)."""

    def save(self, path: Path) -> None:
        """Write the library as JSON, creating the parent folder if needed."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(self.model_dump(mode="json"), ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Library | None:
        """Read a library saved with ``save``; None if the file does not exist."""
        if not path.exists():
            return None
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


def _parse_year(release_date: str | None) -> int | None:
    """Spotify dates may be 'YYYY', 'YYYY-MM' or 'YYYY-MM-DD'; '0000' means unknown."""
    if not release_date or len(release_date) < 4 or not release_date[:4].isdigit():
        return None
    year = int(release_date[:4])
    return year if year > 0 else None
