"""Shared models and the abstract interface every classifier implements.

Pure logic: no Streamlit, no print/input.

A classifier receives the user's tracks and the target playlists and returns a
``ClassificationResult`` (track id -> playlist names). The last result is stored in
``data/classification_result.json`` so step 4 can review it after a restart.
"""

from __future__ import annotations

import hashlib
import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, Field, ValidationError, field_validator

from spotify_sorter.config import RESULT_PATH
from spotify_sorter.spotify.models import Track

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int], None]
"""Called as ``on_progress(done_tracks, total_tracks)``."""

RESULT_VERSION = 1


# ── Models ───────────────────────────────────────────────────


class PlaylistRules(BaseModel):
    """Deterministic hints for the local classifiers. Every field is optional.

    ``families`` are keys of ``rule_based.TAXONOMY`` (e.g. "electronic", "indie").
    Popularity limits only apply when Spotify provides popularity: since February
    2026 it no longer does for Development Mode apps, so they are usually ignored.
    """

    families: list[str] = Field(default_factory=list)
    exclude_families: list[str] = Field(default_factory=list)
    min_year: int | None = None
    max_year: int | None = None
    min_popularity: int | None = None
    max_popularity: int | None = None

    @property
    def has_year_range(self) -> bool:
        return self.min_year is not None or self.max_year is not None

    @property
    def is_time_based(self) -> bool:
        """Defined by release date only (e.g. "Throwback"), not by genre."""
        return self.has_year_range and not self.families

    @property
    def is_empty(self) -> bool:
        return self == PlaylistRules()


class TargetPlaylist(BaseModel):
    """A playlist the user wants, described in natural language.

    ``keywords`` and ``rules`` are optional extras (presets carry them); the
    classifiers that need them derive them from the text when they are missing.
    """

    name: str
    description: str
    keywords: list[str] = Field(default_factory=list)
    rules: PlaylistRules = Field(default_factory=PlaylistRules)

    @field_validator("name", "description")
    @classmethod
    def _not_empty(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("no puede estar vacío")
        return value

    @property
    def fingerprint(self) -> str:
        """Stable id of this playlist definition (case-insensitive name + description)."""
        raw = f"{self.name.casefold()}\n{self.description}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class ClassificationResult(BaseModel):
    """Outcome of a classifier run."""

    assignments: dict[str, list[str]] = Field(default_factory=dict)
    """Track id -> names of the playlists it belongs to (possibly empty)."""
    failed_ids: list[str] = Field(default_factory=list)
    """Songs left unclassified (a new run retries them)."""
    method: str = ""
    """Which classifier produced it: "rules", "embeddings" or "llm"."""
    classified_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    from_cache: int = 0
    sent_to_ai: int = 0
    stats: dict[str, int] = Field(default_factory=dict)
    """Classifier-specific counters, e.g. {"no_genres": 120}."""

    def tracks_for(self, playlist_name: str) -> list[str]:
        return [tid for tid, names in self.assignments.items() if playlist_name in names]


# ── Interface ────────────────────────────────────────────────


class BaseClassifier(ABC):
    """Assigns each track to zero or more target playlists."""

    method: ClassVar[str]
    """Short id stored in ``ClassificationResult.method``."""
    needs_internet: ClassVar[bool] = False

    @abstractmethod
    def classify(
        self,
        tracks: Sequence[Track],
        targets: Sequence[TargetPlaylist],
        on_progress: ProgressCallback | None = None,
    ) -> ClassificationResult:
        """Classify ``tracks`` (duplicates by id are ignored) into ``targets``."""


def validate_targets(targets: Sequence[TargetPlaylist]) -> None:
    """Raise ValueError if there are no targets or two share a name."""
    if not targets:
        raise ValueError("at least one target playlist is required")
    names = [t.name.casefold() for t in targets]
    if len(set(names)) != len(names):
        raise ValueError("target playlist names must be unique")


def unique_tracks(tracks: Sequence[Track]) -> list[Track]:
    return list({t.id: t for t in tracks}.values())


def report(on_progress: ProgressCallback | None, done: int, total: int) -> None:
    if on_progress:
        on_progress(done, total)


# ── Last result persistence ──────────────────────────────────


def _signature(targets: Sequence[TargetPlaylist]) -> list[str]:
    return [t.fingerprint for t in targets]


def save_result(
    result: ClassificationResult,
    targets: Sequence[TargetPlaylist],
    path: Path = RESULT_PATH,
) -> None:
    """Store the result together with the playlists it was computed for."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": RESULT_VERSION,
        "targets": _signature(targets),
        "result": result.model_dump(mode="json"),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), "utf-8")
    tmp.replace(path)


def load_result(
    targets: Sequence[TargetPlaylist], path: Path = RESULT_PATH
) -> ClassificationResult | None:
    """The stored result, or None if missing, unreadable or made for other playlists."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != RESULT_VERSION or data.get("targets") != _signature(targets):
            return None
        return ClassificationResult.model_validate(data["result"])
    except (ValueError, KeyError, TypeError, AttributeError, ValidationError) as exc:
        logger.warning("Ignoring unreadable classification result: %s", exc)
        return None
