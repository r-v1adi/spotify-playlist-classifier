"""Six general-purpose playlists that work out of the box, with keywords and rules.

The descriptions (Spanish, as the user sees them) feed the embeddings and LLM
classifiers; ``keywords`` and ``rules`` feed the rule-based one. Family names are
keys of ``rule_based.TAXONOMY``.
"""

from __future__ import annotations

from spotify_sorter.classifiers.base import PlaylistRules, TargetPlaylist

THROWBACK_MAX_YEAR = 2009
"""Songs released up to this year count as "classics"."""

WORKOUT = TargetPlaylist(
    name="Energía / Workout",
    description=(
        "Canciones con mucha energía y ritmo rápido para entrenar, correr o motivarse: "
        "electrónica potente, rap, rock duro y metal."
    ),
    keywords=["workout", "gym", "hardstyle", "drum and bass", "phonk", "hard rock", "edm"],
    rules=PlaylistRules(
        families=["electronic", "hard_dance", "hip_hop", "hard_rock", "metal", "punk"],
        exclude_families=["ambient", "classical", "lofi", "acoustic", "chill", "jazz"],
    ),
)

CHILL = TargetPlaylist(
    name="Chill / Relax",
    description=(
        "Canciones tranquilas, suaves y relajantes para descansar o desconectar: acústico, "
        "lo-fi, soul suave, jazz tranquilo y ambient."
    ),
    keywords=["chill", "relax", "acoustic", "lo-fi", "sleep", "downtempo", "soft", "bossa nova"],
    rules=PlaylistRules(
        families=["chill", "ambient", "lofi", "acoustic", "soul_rnb", "jazz"],
        exclude_families=["metal", "punk", "hard_dance", "hard_rock"],
    ),
)

PARTY = TargetPlaylist(
    name="Fiesta / Urbano",
    description=(
        "Canciones para bailar y salir de fiesta: reggaetón, trap latino, música urbana, "
        "dance, funk y pop de discoteca."
    ),
    keywords=["reggaeton", "trap", "dembow", "perreo", "dance", "club", "party", "urbano"],
    rules=PlaylistRules(
        families=["urban_latin", "dance", "funk_disco", "hip_hop"],
        exclude_families=["ambient", "classical", "acoustic", "metal"],
    ),
)

FOCUS = TargetPlaylist(
    name="Focus / Instrumental",
    description=(
        "Música para concentrarse, estudiar o trabajar, casi siempre sin letra: piano, "
        "clásica, bandas sonoras, lo-fi y post-rock instrumental."
    ),
    keywords=["instrumental", "piano", "study", "focus", "lo-fi", "score", "post-rock"],
    rules=PlaylistRules(
        families=["instrumental", "classical", "piano", "soundtrack", "lofi", "ambient"],
        exclude_families=["urban_latin", "hip_hop", "metal", "punk"],
    ),
)

THROWBACK = TargetPlaylist(
    name="Clásicos Throwback",
    description=(
        f"Éxitos y canciones de siempre publicadas hasta {THROWBACK_MAX_YEAR}: los clásicos "
        "de los 70, 80, 90 y 2000 que todo el mundo conoce."
    ),
    keywords=["classic", "oldies", "80s", "90s", "retro"],
    rules=PlaylistRules(max_year=THROWBACK_MAX_YEAR, min_popularity=40),
)

INDIE = TargetPlaylist(
    name="Indie / Alternativo",
    description=(
        "Indie, rock alternativo y sonidos fuera de lo comercial: indie pop, dream pop, "
        "shoegaze, post-punk y bandas emergentes."
    ),
    keywords=["indie", "alternative", "shoegaze", "dream pop", "bedroom pop", "post-punk"],
    rules=PlaylistRules(
        families=["indie", "alternative"],
        exclude_families=["urban_latin", "classical"],
    ),
)

PRESETS: tuple[TargetPlaylist, ...] = (WORKOUT, CHILL, PARTY, FOCUS, THROWBACK, INDIE)


def preset_playlists() -> list[TargetPlaylist]:
    """Fresh copies of the presets (safe to modify)."""
    return [p.model_copy(deep=True) for p in PRESETS]


def find_preset(name: str) -> TargetPlaylist | None:
    """The preset with this name (case-insensitive), if any."""
    return next((p for p in PRESETS if p.name.casefold() == name.strip().casefold()), None)
