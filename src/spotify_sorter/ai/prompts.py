"""System prompts and request builders. Every request asks for strict JSON output.

Payloads are compact JSON to keep token usage low.
"""

from __future__ import annotations

import json
from typing import Any

CLASSIFY_SYSTEM = """\
You are a music curator. You sort songs into playlists defined by the user.

Rules:
- Each playlist has a name and a natural-language description. A song belongs to a
  playlist only if it clearly fits that description.
- A song may belong to several playlists, or to none. Do not force a match.
- Use your knowledge of the artist and song: genre, language, era, mood, energy.
  The "genres" field may be empty; "year" may be null.
- Return exactly one entry per input song, with its number "i" unchanged.
- In "playlists", use only the exact playlist names given. Use [] when none fits.
- Respond only with JSON matching the schema."""

SUGGEST_SYSTEM = """\
You are a music curator. From a summary and a sample of a user's music library,
propose playlists that would organize it well.

Rules:
- Propose exactly {count} distinct playlists that fit this specific library: its
  genres, languages, eras and moods. Avoid generic ideas the library cannot fill.
- Each playlist should be able to hold a meaningful share of the library, and
  together they should cover most of it. Overlap between playlists is fine.
- "name": short and catchy (max 40 characters), an emoji is welcome.
- "description": one or two sentences that state clearly which songs belong, so
  that another model can later decide membership song by song.
- Do not repeat these existing playlist names: {existing}.
- Write names and descriptions in {language}.
- Respond only with JSON matching the schema."""


def _compact(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def build_classify_prompt(playlists: list[dict[str, str]], songs: list[dict[str, Any]]) -> str:
    """User message for one batch: target playlists plus the songs to sort."""
    return f"PLAYLISTS:\n{_compact(playlists)}\n\nSONGS:\n{_compact(songs)}"


def build_suggest_system(count: int, existing_names: list[str], language: str) -> str:
    existing = ", ".join(f'"{n}"' for n in existing_names) or "(none)"
    return SUGGEST_SYSTEM.format(count=count, existing=existing, language=language)


def build_suggest_prompt(profile: dict[str, Any], sample: list[dict[str, Any]]) -> str:
    """User message with the whole-library profile and a sample of songs."""
    return f"LIBRARY PROFILE:\n{_compact(profile)}\n\nSAMPLE SONGS:\n{_compact(sample)}"
