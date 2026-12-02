"""Compare two collections (playlists or Liked Songs): which songs are, or may be, in both.

Pure logic: no Streamlit, no print/input. Uses the same criteria as the duplicates
finder (``duplicates.compare_tracks``):

- ``exact``: the same Spotify track is in both.
- ``very_likely``: the same song with another id or a neutral suffix (remaster,
  feat., radio edit…) and the same duration.
- ``possible``: another version (live, remix…), a very different duration or an
  almost identical title.

Every song of A is compared with the songs of B that share an artist and keeps all its
links, best first (e.g. the studio version "exact" and the live one "possible"). Songs
with no link at all are listed as "only in A" / "only in B".
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from pydantic import BaseModel, Field

from spotify_sorter.spotify.duplicates import (
    CONFIDENCE_RANK,
    Confidence,
    artist_keys,
    compare_tracks,
)
from spotify_sorter.spotify.models import Track


class Counterpart(BaseModel):
    """A song of B linked to a song of A, with how sure the link is."""

    track: Track
    confidence: Confidence
    reason: str


class TrackMatch(BaseModel):
    """A song of A and every song of B it is, or may be, the same as (best first)."""

    left: Track
    right: list[Counterpart]

    @property
    def confidence(self) -> Confidence:
        """The strongest link (exact > very likely > possible)."""
        return self.right[0].confidence


class ComparisonReport(BaseModel):
    left_id: str = ""
    right_id: str = ""
    """Source ids ("liked" or a playlist id), set by the caller."""
    left_name: str
    right_name: str
    left_total: int
    right_total: int
    matches: list[TrackMatch] = Field(default_factory=list)
    only_left: list[Track] = Field(default_factory=list)
    only_right: list[Track] = Field(default_factory=list)

    def count(self, confidence: Confidence) -> int:
        return sum(m.confidence == confidence for m in self.matches)


def _unique(tracks: Sequence[Track]) -> list[Track]:
    return list({t.id: t for t in tracks}.values())


def compare_collections(
    left: Sequence[Track],
    right: Sequence[Track],
    left_name: str = "A",
    right_name: str = "B",
    include_possible: bool = True,
) -> ComparisonReport:
    """Which songs of ``left`` are, or may be, in ``right`` (repeats inside one side count once)."""
    left_tracks, right_tracks = _unique(left), _unique(right)
    right_by_id = {t.id: t for t in right_tracks}
    right_by_artist: dict[str, list[Track]] = defaultdict(list)
    for track in right_tracks:
        for artist in artist_keys(track):
            right_by_artist[artist].append(track)

    report = ComparisonReport(
        left_name=left_name,
        right_name=right_name,
        left_total=len(left_tracks),
        right_total=len(right_tracks),
    )
    matched_right: set[str] = set()
    for track in left_tracks:
        candidates = {c.id: c for a in artist_keys(track) for c in right_by_artist[a]}
        if track.id in right_by_id:
            candidates[track.id] = right_by_id[track.id]
        found: list[Counterpart] = []
        for other in candidates.values():
            match = compare_tracks(track, other)
            if match and (include_possible or match[0] != Confidence.POSSIBLE):
                found.append(Counterpart(track=other, confidence=match[0], reason=match[1]))
        if not found:
            report.only_left.append(track)
            continue
        found.sort(key=lambda c: (CONFIDENCE_RANK[c.confidence], c.track.title.casefold()))
        matched_right.update(c.track.id for c in found)
        report.matches.append(TrackMatch(left=track, right=found))

    report.only_right = [t for t in right_tracks if t.id not in matched_right]
    report.matches.sort(key=lambda m: (CONFIDENCE_RANK[m.confidence], m.left.artist.casefold()))
    return report
