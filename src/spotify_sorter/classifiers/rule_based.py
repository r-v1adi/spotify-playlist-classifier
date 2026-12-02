"""Offline classifier: Spotify genre taxonomy + release decade + popularity.

No internet, no models, no API keys: instant even for large libraries.

How a song is scored against a playlist:
1. Hard filters: year range, popularity range (only when Spotify gave popularity)
   and excluded genre families. Failing any of them means "no".
2. Each genre family shared with the playlist adds 2 points (max 4), each playlist
   keyword found in the song's genres adds 1 (max 2).
3. Playlists defined only by date (e.g. "Throwback") accept every song in range.
A song enters a playlist with ``MIN_SCORE`` (2) points or more.

Playlists typed by the user carry no rules: they are derived from the name and the
description (genre words, moods like "tranquilas" or "fiesta", decades like
"años 80", and negations like "nada de reggaetón").

Limitation: songs whose artists have no genres on Spotify can only match
date-based playlists. The result reports them in ``stats["no_genres"]``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from spotify_sorter.classifiers.base import (
    BaseClassifier,
    ClassificationResult,
    PlaylistRules,
    ProgressCallback,
    TargetPlaylist,
    report,
    unique_tracks,
    validate_targets,
)
from spotify_sorter.classifiers.presets import THROWBACK_MAX_YEAR
from spotify_sorter.spotify.models import Track

MIN_SCORE = 2.0

# ── Taxonomy ─────────────────────────────────────────────────
# Family -> phrases found in Spotify genre names (matched as whole words, accents
# ignored). A genre may belong to several families: "latin trap" is hip_hop and
# urban_latin, "indie pop" is indie and pop.

# fmt: off
TAXONOMY: dict[str, tuple[str, ...]] = {
    "electronic": (
        "edm", "electronic", "electronica", "electro", "house", "techno", "trance",
        "dubstep", "drum and bass", "dnb", "hardstyle", "big room", "future bass",
        "breakbeat", "uk garage", "bass music", "jungle", "eurodance", "synthwave", "idm",
    ),
    "hard_dance": (
        "hardstyle", "hardcore techno", "gabber", "drum and bass", "dnb", "dubstep",
        "brostep", "big room", "hard techno", "phonk", "jungle", "riddim",
    ),
    "dance": (
        "dance", "disco", "house", "edm", "club", "eurodance", "dance pop", "nu disco",
        "electropop", "moombahton",
    ),
    "hip_hop": (
        "hip hop", "rap", "trap", "drill", "grime", "boom bap", "phonk", "gangster rap",
    ),
    "urban_latin": (
        "reggaeton", "latin trap", "trap latino", "urbano latino", "dembow", "perreo",
        "latin hip hop", "moombahton", "neoperreo", "trap argentino", "rkt", "urbano",
        "trap espanol",
    ),
    "latin": (
        "latin", "latino", "salsa", "bachata", "cumbia", "merengue", "bolero", "ranchera",
        "mariachi", "corrido", "corridos tumbados", "banda", "norteno", "regional mexican",
        "flamenco", "rumba", "samba", "mpb", "tango", "vallenato",
    ),
    "pop": ("pop",),
    "rock": ("rock",),
    "hard_rock": (
        "hard rock", "metal", "punk", "grunge", "nu metal", "metalcore", "post-hardcore",
        "hardcore", "thrash", "stoner rock", "arena rock",
    ),
    "metal": ("metal", "metalcore", "deathcore", "djent", "thrash", "doom"),
    "punk": ("punk", "pop punk", "skate punk", "post-hardcore"),
    "indie": ("indie", "bedroom pop", "indietronica"),
    "alternative": (
        "alternative", "alt", "shoegaze", "dream pop", "post-punk", "new wave", "emo",
        "grunge", "britpop", "garage rock", "math rock", "post-rock", "noise pop",
        "art rock", "psychedelic", "neo-psychedelic", "madchester", "slowcore", "art pop",
    ),
    "acoustic": (
        "acoustic", "folk", "singer-songwriter", "cantautor", "cantautora", "unplugged",
        "americana", "nueva trova", "trova",
    ),
    "chill": (
        "chill", "chillout", "chillwave", "downtempo", "trip hop", "bossa nova", "lounge",
        "easy listening", "sleep", "soft rock", "soft pop", "yacht rock", "quiet storm",
        "bedroom pop", "dream pop", "neo soul",
    ),
    "ambient": ("ambient", "new age", "drone", "meditation", "healing", "space music"),
    "lofi": ("lo-fi", "lofi", "chillhop", "jazzhop", "lo-fi beats", "study beats"),
    "classical": (
        "classical", "orchestra", "orchestral", "baroque", "opera", "romantic era",
        "early music", "string quartet", "neoclassical", "neo-classical", "choral",
        "minimalism", "chamber music", "modern classical", "contemporary classical",
        "clasica", "musica clasica",
    ),
    "piano": ("piano", "solo piano", "neoclassical"),
    "soundtrack": (
        "soundtrack", "score", "video game music", "movie tunes", "cinematic", "epicore",
        "trailer music", "anime score", "banda sonora",
    ),
    "jazz": (
        "jazz", "swing", "bebop", "big band", "jazz fusion", "smooth jazz", "vocal jazz",
        "bossa nova",
    ),
    "soul_rnb": (
        "soul", "r&b", "rnb", "neo soul", "motown", "quiet storm", "new jack swing",
    ),
    "funk_disco": (
        "funk", "disco", "boogie", "nu disco", "funk carioca", "italo disco", "french house",
    ),
    "instrumental": (
        "instrumental", "post-rock", "math rock", "lo-fi beats", "chillhop", "piano",
        "classical guitar", "soundtrack", "score",
    ),
    "reggae": ("reggae", "dub", "dancehall", "ska", "rocksteady"),
    "country": ("country", "bluegrass"),
    "blues": ("blues",),
    "asian_pop": ("k-pop", "j-pop", "j-rock", "anime", "city pop", "c-pop"),
}

# Free-text hints for user-written playlists: word prefix -> families.
_ENERGY = ("electronic", "hard_dance", "hip_hop", "hard_rock", "metal", "punk")
_CALM = ("chill", "ambient", "lofi", "acoustic", "jazz", "soul_rnb")
_PARTY = ("dance", "urban_latin", "hip_hop", "funk_disco", "electronic")
_FOCUS = ("instrumental", "classical", "piano", "soundtrack", "lofi", "ambient")
_SAD = ("acoustic", "chill", "indie", "alternative")

TEXT_HINTS: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(
        ("energ", "workout", "gym", "gimnas", "entren", "correr", "running", "deport",
         "cardio", "motiva", "potent", "intens", "cañer", "caner", "hype"),
        _ENERGY,
    ),
    **dict.fromkeys(
        ("chill", "relaj", "relax", "tranquil", "calm", "suave", "dormir", "sleep",
         "descans", "domingo", "lluvi", "rain", "paz", "zen", "medit"),
        _CALM,
    ),
    **dict.fromkeys(
        ("fiesta", "party", "bail", "club", "perre", "discotec", "finde", "previa",
         "fest"),
        _PARTY,
    ),
    **dict.fromkeys(
        ("estudi", "study", "concentr", "focus", "leer", "lectura", "productiv",
         "programa", "coding"),
        _FOCUS,
    ),
    **dict.fromkeys(("triste", "sad", "melanc", "llorar", "desamor", "nostalg"), _SAD),
    **dict.fromkeys(("romant", "amor", "love"), ("soul_rnb", "acoustic", "chill")),
    **dict.fromkeys(("urban",), ("urban_latin", "hip_hop")),
    **dict.fromkeys(("alternativ",), ("alternative", "indie")),
    **dict.fromkeys(("acust", "acoust"), ("acoustic",)),
    **dict.fromkeys(("electron",), ("electronic",)),
    **dict.fromkeys(("rockero", "rockera"), ("rock",)),
}
# fmt: on

_THROWBACK_WORDS = (
    "clasicos",
    "clasicas",
    "clasico",
    "throwback",
    "oldies",
    "retro",
    "old school",
    "de siempre",
    "antiguas",
    "antiguos",
    "nostalgia",
    "classics",
)
_NEGATION = re.compile(r"\b(?:nada de|sin|no|ni|excepto|salvo|not|without|except)\b")
_STOPWORDS = frozenset(
    "canciones cancion musica para con que los las del una unos unas como mas muy pero "
    "songs song music with that from this these those your mis tus todo toda todas todos "
    "temas tema playlist lista ritmo estilo tipo cosas algo nada siempre".split()
)


def _normalize(text: str) -> str:
    """Lowercase, accents removed, single spaces."""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(text.split())


def _phrase_pattern(phrases: Iterable[str]) -> re.Pattern[str]:
    alternatives = sorted({re.escape(_normalize(p)) for p in phrases}, key=len, reverse=True)
    return re.compile(rf"(?<![\w&-])(?:{'|'.join(alternatives)})(?![\w&-])")


_FAMILY_PATTERNS = {family: _phrase_pattern(phrases) for family, phrases in TAXONOMY.items()}


def families_for(text: str) -> set[str]:
    """Taxonomy families mentioned in a genre name or any free text."""
    normalized = _normalize(text)
    return {family for family, pattern in _FAMILY_PATTERNS.items() if pattern.search(normalized)}


# ── Rules derived from free text ─────────────────────────────


def _decade_range(text: str) -> tuple[int | None, int | None]:
    """Years covered by decades like "80s", "años 90", "2000s" or "the 70's"."""
    starts: list[int] = []
    for match in re.finditer(r"\b(19[5-9]0|20[0-2]0)\s*'?s?\b", text):
        starts.append(int(match.group(1)))
    for match in re.finditer(r"(?:\banos|\blos|\bthe)\s+'?([5-9]0)\b|\b([5-9]0)'?s\b", text):
        starts.append(1900 + int(match.group(1) or match.group(2)))
    if not starts:
        return None, None
    return min(starts), max(starts) + 9


def _hint_families(words: Iterable[str]) -> set[str]:
    found: set[str] = set()
    for word in words:
        for prefix, families in TEXT_HINTS.items():
            if word.startswith(prefix):
                found.update(families)
    return found


def _split_polarity(text: str) -> tuple[str, str]:
    """Split text into what is wanted and what is negated ("nada de…", "sin…", "no…")."""
    positive, negative = [], []
    for clause in re.split(r"[.;,:!?()\n]", text):
        negated = _NEGATION.search(clause)
        positive.append(clause[: negated.start()] if negated else clause)
        negative.append(clause[negated.end() :] if negated else "")
    return " . ".join(positive), " . ".join(negative)


def rules_from_text(name: str, description: str) -> PlaylistRules:
    """Best-effort rules for a playlist described by the user in Spanish or English."""
    text = _normalize(f"{name}. {description}")
    positive, negative = _split_polarity(text)
    include = families_for(positive) | _hint_families(positive.split())
    exclude = families_for(negative) | _hint_families(negative.split())

    min_year, max_year = _decade_range(text)
    if max_year is None and any(w in text for w in _THROWBACK_WORDS):
        max_year = THROWBACK_MAX_YEAR
    return PlaylistRules(
        families=sorted(include - exclude),
        exclude_families=sorted(exclude),
        min_year=min_year,
        max_year=max_year,
    )


def keywords_from_text(name: str, description: str) -> list[str]:
    """Wanted content words of the name and description (matched against genre names)."""
    positive, _ = _split_polarity(_normalize(f"{name}. {description}"))
    words = re.findall(r"[a-z0-9&-]{4,}", positive)
    return list(dict.fromkeys(w for w in words if w not in _STOPWORDS))


def effective_rules(target: TargetPlaylist) -> tuple[PlaylistRules, list[str]]:
    """The target's own rules and keywords, or ones derived from its text if it has none."""
    if not target.rules.is_empty or target.keywords:
        return target.rules, target.keywords
    return (
        rules_from_text(target.name, target.description),
        keywords_from_text(target.name, target.description),
    )


def understands(target: TargetPlaylist) -> bool:
    """False if the rule-based classifier finds nothing usable for this playlist."""
    rules, _ = effective_rules(target)
    return bool(rules.families or rules.has_year_range)


# ── Scoring ──────────────────────────────────────────────────


@dataclass(frozen=True)
class _Profile:
    families: frozenset[str]
    genre_text: str
    year: int | None
    popularity: int | None


def _profile(track: Track) -> _Profile:
    genre_text = " | ".join(_normalize(g) for g in track.genres)
    return _Profile(
        families=frozenset(f for g in track.genres for f in families_for(g)),
        genre_text=genre_text,
        year=track.year,
        popularity=track.popularity,
    )


def _in_range(value: int | None, low: int | None, high: int | None, unknown_ok: bool) -> bool:
    if low is None and high is None:
        return True
    if value is None:
        return unknown_ok
    return (low is None or value >= low) and (high is None or value <= high)


@dataclass(frozen=True)
class PreparedPlaylist:
    """A target with its effective rules and compiled keywords, ready for scoring."""

    name: str
    rules: PlaylistRules
    keywords: re.Pattern[str] | None

    @classmethod
    def from_target(cls, target: TargetPlaylist) -> PreparedPlaylist:
        rules, keywords = effective_rules(target)
        return cls(target.name, rules, _phrase_pattern(keywords) if keywords else None)


def passes_hard_rules(track: Track, rules: PlaylistRules) -> bool:
    """Year, popularity and excluded families (used by the embeddings classifier too)."""
    return _passes(_profile(track), rules)


def rule_points(track: Track, playlist: PreparedPlaylist) -> float:
    """``score`` for a single track (used by the hybrid embeddings classifier)."""
    return score(_profile(track), playlist)


def _passes(profile: _Profile, rules: PlaylistRules) -> bool:
    return (
        _in_range(profile.year, rules.min_year, rules.max_year, unknown_ok=False)
        and _in_range(
            profile.popularity, rules.min_popularity, rules.max_popularity, unknown_ok=True
        )
        and not profile.families & set(rules.exclude_families)
    )


def score(profile: _Profile, playlist: PreparedPlaylist) -> float:
    """Points of a song for one playlist; 0 when a hard rule fails."""
    rules = playlist.rules
    if not _passes(profile, rules):
        return 0.0
    if rules.is_time_based:
        return MIN_SCORE
    family_hits = len(profile.families & set(rules.families))
    keyword_hits = (
        len(set(playlist.keywords.findall(profile.genre_text)))
        if playlist.keywords and profile.genre_text
        else 0
    )
    return 2.0 * min(family_hits, 2) + min(keyword_hits, 2)


class RuleBasedClassifier(BaseClassifier):
    """Genres + decade + popularity. Works offline with no setup."""

    method = "rules"

    def __init__(self, min_score: float = MIN_SCORE) -> None:
        self.min_score = min_score

    def classify(
        self,
        tracks: Sequence[Track],
        targets: Sequence[TargetPlaylist],
        on_progress: ProgressCallback | None = None,
    ) -> ClassificationResult:
        validate_targets(targets)
        tracks = unique_tracks(tracks)
        prepared = [PreparedPlaylist.from_target(t) for t in targets]
        result = ClassificationResult(method=self.method)
        no_genres = 0
        for done, track in enumerate(tracks, start=1):
            profile = _profile(track)
            no_genres += not track.genres
            result.assignments[track.id] = [
                p.name for p in prepared if score(profile, p) >= self.min_score
            ]
            if done % 500 == 0:
                report(on_progress, done, len(tracks))
        report(on_progress, len(tracks), len(tracks))
        result.stats["no_genres"] = no_genres
        return result
