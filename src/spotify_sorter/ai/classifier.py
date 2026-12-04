"""Classify songs in batches of 100, cache results locally and suggest playlists.

Only minimal metadata is sent: title, artist, year, genres (Track.to_ai_payload). Each
song is referred to by a short number within its batch (1, 2, 3…) instead of its
22-character Spotify id, which saves tokens in both the prompt and the answer.
Batches are spaced by ``delay_seconds`` to stay within free-tier rate limits.

The cache stores one yes/no decision per (song, playlist). A playlist is identified
by a hash of its name and description, so:
- re-running never re-sends songs that were already decided;
- adding a playlist only sends songs to the AI for that new playlist;
- editing a playlist's description re-classifies songs for that playlist only.
"""

from __future__ import annotations

import json
import logging
import random
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Sequence
from pathlib import Path

from pydantic import BaseModel, ValidationError

from spotify_sorter.ai.base import AIError, AIProvider
from spotify_sorter.ai.prompts import (
    CLASSIFY_SYSTEM,
    build_classify_prompt,
    build_suggest_prompt,
    build_suggest_system,
)
from spotify_sorter.classifiers.base import (
    ClassificationResult,
    ProgressCallback,
    TargetPlaylist,
    report,
    unique_tracks,
    validate_targets,
)
from spotify_sorter.config import CLASSIFICATION_CACHE_PATH, TARGETS_PATH
from spotify_sorter.spotify.models import Track

logger = logging.getLogger(__name__)

BATCH_SIZE = 100
BATCH_DELAY_SECONDS = 6.5
"""Pause between batches: keeps under ~10 requests/minute (e.g. Gemini free tier)."""
MAX_ATTEMPTS = 3
RETRY_BASE_DELAY = 2.0
CACHE_VERSION = 1

# ── Structured-output schemas ────────────────────────────────
# Kept free of defaults/validators for strict JSON Schema. TargetPlaylist and
# ClassificationResult live in classifiers.base, shared by every classifier.


class _TrackAssignment(BaseModel):
    i: int
    playlists: list[str]


class _BatchClassification(BaseModel):
    assignments: list[_TrackAssignment]


class _PlaylistIdea(BaseModel):
    name: str
    description: str


class _PlaylistIdeas(BaseModel):
    playlists: list[_PlaylistIdea]


# ── Cache ────────────────────────────────────────────────────


class ClassificationCache:
    """JSON file mapping track id -> {playlist fingerprint: belongs (bool)}."""

    def __init__(self, path: Path = CLASSIFICATION_CACHE_PATH) -> None:
        self.path = path
        self.decisions: dict[str, dict[str, bool]] = {}
        self.playlists: dict[str, dict[str, str]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("version") != CACHE_VERSION:
                raise ValueError(f"unsupported cache version {data.get('version')}")
            self.decisions = {
                tid: {fp: bool(v) for fp, v in d.items()} for tid, d in data["tracks"].items()
            }
            self.playlists = data.get("playlists", {})
        except (ValueError, KeyError, AttributeError, TypeError) as exc:
            backup = self.path.with_suffix(".corrupt.json")
            logger.warning("Ignoring unreadable cache (%s); moved to %s", exc, backup.name)
            self.path.replace(backup)

    def get(self, track_id: str, playlist: TargetPlaylist) -> bool | None:
        return self.decisions.get(track_id, {}).get(playlist.fingerprint)

    def set(self, track_id: str, playlist: TargetPlaylist, belongs: bool) -> None:
        self.decisions.setdefault(track_id, {})[playlist.fingerprint] = belongs
        self.playlists[playlist.fingerprint] = {
            "name": playlist.name,
            "description": playlist.description,
        }

    def forget(self, track_ids: Iterable[str], playlists: Iterable[TargetPlaylist]) -> None:
        """Drop the decisions for these songs and playlists, so the AI is asked again."""
        fingerprints = [p.fingerprint for p in playlists]
        for track_id in track_ids:
            if decisions := self.decisions.get(track_id):
                for fp in fingerprints:
                    decisions.pop(fp, None)
                if not decisions:
                    del self.decisions[track_id]

    def save(self) -> None:
        """Atomic write, so an interrupted run never leaves a broken file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        payload = {"version": CACHE_VERSION, "playlists": self.playlists, "tracks": self.decisions}
        tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), "utf-8")
        tmp.replace(self.path)


# ── Target playlists persistence ─────────────────────────────


def save_targets(targets: Sequence[TargetPlaylist], path: Path = TARGETS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [t.model_dump() for t in targets]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def load_targets(path: Path = TARGETS_PATH) -> list[TargetPlaylist] | None:
    """Saved target playlists; None if the user never saved any."""
    if not path.exists():
        return None
    try:
        return [TargetPlaylist.model_validate(t) for t in json.loads(path.read_text("utf-8"))]
    except (ValueError, TypeError) as exc:
        logger.warning("Ignoring unreadable target playlists file: %s", exc)
        return []


def count_pending(
    tracks: Sequence[Track], targets: Sequence[TargetPlaylist], cache: ClassificationCache
) -> int:
    """How many tracks still need the AI for at least one target playlist."""
    return sum(any(cache.get(t.id, p) is None for p in targets) for t in unique_tracks(tracks))


def assignments_from_cache(
    tracks: Sequence[Track], targets: Sequence[TargetPlaylist], cache: ClassificationCache
) -> ClassificationResult:
    """Rebuild a result using only cached decisions (no AI calls).

    Tracks not fully decided for every target are listed in ``failed_ids``.
    """
    result = ClassificationResult(method="llm")
    for track in unique_tracks(tracks):
        decisions = [cache.get(track.id, p) for p in targets]
        if any(d is None for d in decisions):
            result.failed_ids.append(track.id)
        else:
            result.from_cache += 1
            result.assignments[track.id] = [
                p.name for p, d in zip(targets, decisions, strict=True) if d
            ]
    return result


def unassigned_ids(tracks: Sequence[Track], result: ClassificationResult | None) -> list[str]:
    """Songs with no playlist in ``result``: assigned to none, failed, or not in it yet."""
    assignments = result.assignments if result else {}
    return [t.id for t in unique_tracks(tracks) if not assignments.get(t.id)]


def merge_results(
    previous: ClassificationResult, update: ClassificationResult
) -> ClassificationResult:
    """``previous`` with the songs decided in ``update`` replaced.

    Songs that failed in ``update`` keep their previous value and stay in ``failed_ids``.
    """
    assignments = {**previous.assignments, **update.assignments}
    failed = dict.fromkeys(previous.failed_ids + update.failed_ids)
    methods = dict.fromkeys(previous.method.split("+") + [update.method])
    return ClassificationResult(
        assignments=assignments,
        failed_ids=[tid for tid in failed if tid not in update.assignments],
        method="+".join(m for m in methods if m),
        from_cache=update.from_cache,
        sent_to_ai=update.sent_to_ai,
        stats=previous.stats,
    )


# ── Classification ───────────────────────────────────────────


def classify_tracks(
    provider: AIProvider,
    tracks: Sequence[Track],
    targets: Sequence[TargetPlaylist],
    cache: ClassificationCache | None = None,
    batch_size: int = BATCH_SIZE,
    on_progress: ProgressCallback | None = None,
    sleep: Callable[[float], None] = time.sleep,
    delay_seconds: float = BATCH_DELAY_SECONDS,
    only_ids: Collection[str] | None = None,
) -> ClassificationResult:
    """Assign each track to zero or more target playlists.

    Songs already decided for a playlist are read from the cache; the rest are sent
    to the AI in batches of ``batch_size``, grouped by which playlists are pending,
    with a pause of ``delay_seconds`` between requests. The cache is saved after
    every batch, so progress survives interruptions.

    With ``only_ids``, only those songs are classified and returned (the rest of
    ``tracks`` is ignored). Their cached decisions are dropped first, so the AI is
    asked again, e.g. with another model.

    Raises AIError only for problems a retry cannot fix (e.g. an invalid API key);
    temporary failures leave the affected songs in ``failed_ids``.
    """
    validate_targets(targets)
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    cache = cache or ClassificationCache()
    tracks = unique_tracks(tracks)
    if only_ids is not None:
        wanted = set(only_ids)
        tracks = [t for t in tracks if t.id in wanted]
        cache.forget(wanted, targets)
    result = ClassificationResult(method="llm")

    # Group tracks by the set of playlists still undecided for them.
    pending: dict[tuple[int, ...], list[Track]] = {}
    for track in tracks:
        missing = tuple(i for i, t in enumerate(targets) if cache.get(track.id, t) is None)
        if missing:
            pending.setdefault(missing, []).append(track)
        else:
            result.from_cache += 1

    total = len(tracks)
    done = result.from_cache
    report(on_progress, done, total)

    first_request = True
    for target_indexes, group in pending.items():
        group_targets = [targets[i] for i in target_indexes]
        for start in range(0, len(group), batch_size):
            batch = group[start : start + batch_size]
            if not first_request and delay_seconds > 0:
                sleep(delay_seconds)
            first_request = False
            result.sent_to_ai += len(batch)
            decided = _classify_batch(provider, batch, group_targets, sleep)
            for track in batch:
                if track.id in decided:
                    for target in group_targets:
                        cache.set(track.id, target, target.name in decided[track.id])
                else:
                    result.failed_ids.append(track.id)
            cache.save()
            done += len(batch)
            report(on_progress, done, total)

    failed = set(result.failed_ids)
    for track in tracks:
        if track.id not in failed:
            result.assignments[track.id] = [t.name for t in targets if cache.get(track.id, t)]
    return result


def _classify_batch(
    provider: AIProvider,
    batch: list[Track],
    targets: list[TargetPlaylist],
    sleep: Callable[[float], None],
) -> dict[str, set[str]]:
    """Track id -> playlist names, for the tracks the model answered for.

    Songs are numbered from 1 in the prompt; the model answers with those numbers.
    Unknown playlist names are dropped; numbers outside the batch are ignored.
    """
    songs = []
    for number, track in enumerate(batch, 1):
        payload = {k: v for k, v in track.to_ai_payload().items() if k != "id"}
        songs.append({"i": number, **payload})
    prompt = build_classify_prompt(
        [{"name": t.name, "description": t.description} for t in targets], songs
    )
    by_casefold = {t.name.casefold(): t.name for t in targets}

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = provider.generate(CLASSIFY_SYSTEM, prompt, _BatchClassification)
        except AIError as exc:
            if not exc.retryable:
                raise
            logger.warning("Batch attempt %d/%d failed: %s", attempt, MAX_ATTEMPTS, exc)
            if attempt < MAX_ATTEMPTS:
                sleep(RETRY_BASE_DELAY * 2 ** (attempt - 1))
            continue

        decided: dict[str, set[str]] = {}
        for item in response.assignments:
            if 1 <= item.i <= len(batch):
                decided[batch[item.i - 1].id] = {
                    by_casefold[n.strip().casefold()]
                    for n in item.playlists
                    if n.strip().casefold() in by_casefold
                }
        return decided
    return {}


# ── Playlist suggestions ─────────────────────────────────────


def build_library_profile(tracks: Sequence[Track], top: int = 15) -> dict:
    """Aggregate stats of the whole library (cheap context for the AI)."""
    genres = Counter(g for t in tracks for g in t.genres)
    artists = Counter(t.artist for t in tracks)
    decades = Counter(f"{t.year // 10 * 10}s" for t in tracks if t.year)
    return {
        "total_songs": len(tracks),
        "top_genres": dict(genres.most_common(top)),
        "top_artists": dict(artists.most_common(top)),
        "decades": dict(sorted(decades.items())),
        "explicit_share": round(sum(t.explicit for t in tracks) / len(tracks), 2),
    }


def suggest_playlists(
    provider: AIProvider,
    tracks: Sequence[Track],
    count: int = 5,
    sample_size: int = 150,
    existing_names: Iterable[str] = (),
    language: str = "Spanish",
    seed: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[TargetPlaylist]:
    """Propose ``count`` playlists from a random sample plus a profile of the library.

    Returns up to ``count`` valid, distinct ideas. Raises AIError if none is usable.
    """
    if not tracks:
        raise ValueError("the library is empty")
    existing = list(existing_names)
    sample = random.Random(seed).sample(list(tracks), min(sample_size, len(tracks)))
    payload = [{k: v for k, v in t.to_ai_payload().items() if k != "id"} for t in sample]
    system = build_suggest_system(count, existing, language)
    prompt = build_suggest_prompt(build_library_profile(tracks), payload)

    last_error: AIError | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if attempt > 1:
            sleep(RETRY_BASE_DELAY * 2 ** (attempt - 2))
        try:
            response = provider.generate(system, prompt, _PlaylistIdeas)
        except AIError as exc:
            if not exc.retryable:
                raise
            last_error = exc
            continue
        ideas = _valid_ideas(response.playlists, existing, count)
        if ideas:
            return ideas
    raise last_error or AIError("La IA no devolvió ninguna sugerencia válida. Inténtalo de nuevo.")


def _valid_ideas(raw: list[_PlaylistIdea], existing: list[str], count: int) -> list[TargetPlaylist]:
    seen = {n.casefold() for n in existing}
    ideas: list[TargetPlaylist] = []
    for item in raw:
        try:
            idea = TargetPlaylist(name=item.name, description=item.description)
        except ValidationError:
            continue
        if idea.name.casefold() not in seen:
            seen.add(idea.name.casefold())
            ideas.append(idea)
    return ideas[:count]
