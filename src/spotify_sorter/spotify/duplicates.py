"""Find repeated songs inside one collection (Liked Songs or a playlist).

Pure logic: no Streamlit, no print/input. Reasons are user-facing, so in Spanish.

Spotify often has several ids for the same song (single, album, remaster,
compilation), and titles carry suffixes ("coletillas") such as " - 2011 Remaster",
"(feat. X)", "(Radio Edit)" or "(Live at Wembley)". Each title is split into a core
title and its tags. Tags that do not change the recording (remaster, feat., radio edit,
explicit, mono…) are ignored; the rest ("live", "acoustic", "Kygo Remix"…) mark a
different version.

Confidence of a group:
- ``exact``: the very same Spotify track appears more than once (playlists only).
- ``very_likely``: same core title and artist, only neutral tags differ and the
  durations are within ``SAME_DURATION_SEC`` seconds.
- ``possible``: same song but a different version (live, remix…), very different
  durations, or almost identical titles ("Colorful" / "Colourful").
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from difflib import SequenceMatcher
from enum import StrEnum
from functools import lru_cache
from itertools import combinations

from pydantic import BaseModel, Field

from spotify_sorter.spotify.models import Track

SAME_DURATION_SEC = 3
FUZZY_RATIO = 0.88
FUZZY_MIN_LENGTH = 4


class Confidence(StrEnum):
    EXACT = "exact"
    VERY_LIKELY = "very_likely"
    POSSIBLE = "possible"


CONFIDENCE_RANK = {Confidence.EXACT: 0, Confidence.VERY_LIKELY: 1, Confidence.POSSIBLE: 2}


class DuplicateGroup(BaseModel):
    """Occurrences of what is (probably) the same song in one collection."""

    confidence: Confidence
    reasons: list[str] = Field(default_factory=list)
    tracks: list[Track]
    """One entry per occurrence, in collection order (the same id may repeat)."""
    indices: list[int] = Field(default_factory=list)
    """Index of each occurrence in the analysed track list."""

    @property
    def extra_copies(self) -> int:
        """How many entries could be removed, keeping one."""
        return len(self.tracks) - 1


class CollectionReport(BaseModel):
    """Duplicate analysis of one collection."""

    source_id: str
    """"liked" or a playlist id."""
    name: str
    total: int
    groups: list[DuplicateGroup] = Field(default_factory=list)
    positions: list[int] = Field(default_factory=list)
    """Real position in the collection of each analysed track (to delete exact copies)."""
    entry_uris: list[str | None] = Field(default_factory=list)
    """Every entry of the collection when analysed, to detect later changes."""

    def position_of(self, index: int) -> int:
        return self.positions[index] if self.positions else index

    def count(self, confidence: Confidence) -> int:
        return sum(g.confidence == confidence for g in self.groups)


# ── Title parsing ────────────────────────────────────────────

_NEUTRAL_WORDS = frozenset(
    """remaster remastered remasterizado remasterizada remasterizacion remastering
    digital digitally mono stereo single album radio edit explicit clean deluxe edition
    edicion bonus track original mix version lp from the of de la el del en and y
    expanded anniversary aniversario special especial""".split()
)
_LEADING_TAG = re.compile(r"^\s*[(\[][^)\]]*[)\]]\s*")
_BRACKETED = re.compile(r"[(\[]([^)\]]*)[)\]]")
_FEAT = re.compile(r"\s(?:feat\.?|ft\.?|featuring)\s.*$")
_FEAT_TAG = re.compile(r"^(?:feat\.?|ft\.?|featuring|with|con|from|de la pelicula|from the)\b")

_VARIANT_LABELS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("live", "vivo", "directo", "concert", "concierto", "session", "sessions"), "en directo"),
    (("acoustic", "acustico", "acustica", "unplugged"), "acústica"),
    (("remix", "rework", "bootleg", "vip", "club", "extended", "dub"), "remix o mezcla"),
    (("sped", "slowed", "reverb", "nightcore", "speed"), "acelerada o ralentizada"),
    (("instrumental", "karaoke"), "instrumental"),
    (("demo",), "maqueta"),
    (("cover",), "versión de otro artista"),
    (("taylors", "rerecorded", "re-recorded", "regrabada"), "regrabación"),
)


def _normalize(text: str) -> str:
    """Lowercase, accents and punctuation removed, single spaces."""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace("'", "").replace("’", "")
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def _descriptor(tag: str) -> str:
    """What a tag says beyond neutral words: "" for "2011 Remaster" or "feat. X"."""
    tag = tag.strip()
    if _FEAT_TAG.match(tag.casefold()):
        return ""
    words = [w for w in _normalize(tag).split() if w not in _NEUTRAL_WORDS and not w.isdigit()]
    return " ".join(words)


@lru_cache(maxsize=65536)
def split_title(title: str) -> tuple[str, frozenset[str]]:
    """Normalized core title and the non-neutral descriptors of its tags.

    "Song - 2011 Remaster" -> ("song", {}); "Song (Live at Wembley)" -> ("song",
    {"live at wembley"}); "(I Can't Get No) Satisfaction" -> ("satisfaction", {}).
    """
    text = _LEADING_TAG.sub("", title)  # a leading "(…)" is part of the name
    tags = _BRACKETED.findall(text)
    text = _BRACKETED.sub(" ", text)
    # " - suffix" is a tag only if it looks like one (neutral words, a year, a variant).
    if " - " in text:
        head, _, tail = text.partition(" - ")
        if (
            not _descriptor(tail)
            or variant_labels(_descriptor(tail))
            or re.search(r"\b(19|20)\d\d\b", tail)
        ):
            text = head
            tags.append(tail)
    text = _FEAT.sub("", f" {text.casefold()} ")
    descriptors = frozenset(d for d in (_descriptor(t) for t in tags) if d)
    return _normalize(text), descriptors


def variant_labels(descriptor: str) -> list[str]:
    """Readable kinds of version ("en directo", "remix o mezcla"…) in a descriptor."""
    words = set(descriptor.split())
    return [label for keys, label in _VARIANT_LABELS if words & set(keys)]


def artist_keys(track: Track) -> frozenset[str]:
    """Normalized names of every artist of the track (main and featured)."""
    return frozenset(_normalize(a) for a in [track.artist, *track.featured_artists] if a)


def _format_duration(seconds: int) -> str:
    return f"{seconds // 60}:{seconds % 60:02d}"


# ── Grouping ─────────────────────────────────────────────────


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)


def compare_tracks(a: Track, b: Track) -> tuple[Confidence, str] | None:
    """Confidence and reason if two tracks are (probably) the same song, else None.

    Shared by ``find_duplicates`` (inside one collection) and
    ``compare.compare_collections`` (between two collections).
    """
    if a.id == b.id:
        return Confidence.EXACT, "Misma pista"
    if not artist_keys(a) & artist_keys(b):
        return None
    (core_a, desc_a), (core_b, desc_b) = split_title(a.title), split_title(b.title)
    if core_a != core_b:
        if (
            min(len(core_a), len(core_b)) < FUZZY_MIN_LENGTH
            or re.findall(r"\d+", core_a) != re.findall(r"\d+", core_b)
            or SequenceMatcher(None, core_a, core_b).ratio() < FUZZY_RATIO
        ):
            return None
        return Confidence.POSSIBLE, "Títulos casi iguales"
    if desc_a != desc_b:
        labels = sorted({lbl for d in desc_a ^ desc_b for lbl in variant_labels(d)})
        if labels:
            return Confidence.POSSIBLE, "Versión distinta: " + ", ".join(labels)
        return Confidence.POSSIBLE, "Mismo título con coletillas distintas"
    gap = abs(a.duration_sec - b.duration_sec)
    if a.duration_sec and b.duration_sec and gap > SAME_DURATION_SEC:
        return (
            Confidence.POSSIBLE,
            f"Duración distinta ({_format_duration(a.duration_sec)} y "
            f"{_format_duration(b.duration_sec)})",
        )
    if a.title.strip().casefold() == b.title.strip().casefold():
        return Confidence.VERY_LIKELY, "Misma canción con otro ID (single, álbum o recopilatorio)"
    return Confidence.VERY_LIKELY, "Misma canción con distinta coletilla (remaster, feat., edit…)"


def find_duplicates(tracks: Sequence[Track], include_possible: bool = True) -> list[DuplicateGroup]:
    """Groups of repeated songs among ``tracks`` (one collection, in its order).

    Most certain groups first. With ``include_possible=False`` only exact and very
    likely matches are linked.
    """
    uf = _UnionFind(len(tracks))
    edges: list[tuple[int, int, Confidence, str]] = []

    # 1. The same Spotify track more than once.
    first_by_id: dict[str, int] = {}
    for i, track in enumerate(tracks):
        if track.id in first_by_id:
            edges.append((first_by_id[track.id], i, Confidence.EXACT, "Repetida (misma pista)"))
        else:
            first_by_id[track.id] = i

    # 2. Different ids that look like the same song, compared within each artist.
    unique = list(first_by_id.values())
    by_artist: dict[str, list[int]] = defaultdict(list)
    for i in unique:
        for artist in artist_keys(tracks[i]):
            by_artist[artist].append(i)
    compared: set[tuple[int, int]] = set()
    for members in by_artist.values():
        for i, j in combinations(members, 2):
            if (i, j) in compared:
                continue
            compared.add((i, j))
            match = compare_tracks(tracks[i], tracks[j])
            if match and (include_possible or match[0] != Confidence.POSSIBLE):
                edges.append((i, j, *match))

    for i, j, _, _ in edges:
        uf.union(i, j)
    # Copies of a track join the group of its first occurrence.
    members_of: dict[int, list[int]] = defaultdict(list)
    for i in range(len(tracks)):
        members_of[uf.find(i)].append(i)

    groups = []
    for members in members_of.values():
        if len(members) < 2:
            continue
        member_set = set(members)
        group_edges = [(c, r) for i, j, c, r in edges if i in member_set and j in member_set]
        confidence = max((c for c, _ in group_edges), key=CONFIDENCE_RANK.__getitem__)
        reasons = list(dict.fromkeys(r for _, r in group_edges))
        groups.append(
            DuplicateGroup(
                confidence=confidence,
                reasons=reasons,
                tracks=[tracks[i] for i in sorted(members)],
                indices=sorted(members),
            )
        )
    groups.sort(key=lambda g: (CONFIDENCE_RANK[g.confidence], g.tracks[0].artist.casefold()))
    return groups


def analyze_collection(
    source_id: str,
    name: str,
    tracks: Sequence[Track],
    include_possible: bool = True,
    positions: Sequence[int] = (),
    entry_uris: Sequence[str | None] = (),
) -> CollectionReport:
    """Find duplicates in one collection. ``positions``/``entry_uris`` come from
    ``library.fetch_entries`` and are needed to remove the copies later."""
    return CollectionReport(
        source_id=source_id,
        name=name,
        total=len(tracks),
        groups=find_duplicates(tracks, include_possible),
        positions=list(positions),
        entry_uris=list(entry_uris),
    )
