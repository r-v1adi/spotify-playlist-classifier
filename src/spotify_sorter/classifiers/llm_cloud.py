"""Cloud LLM classifier (Gemini, OpenAI, Groq, OpenRouter): the most precise mode.

Only for users who configured an API key. It wraps ``ai.classifier.classify_tracks``:
batches of 100 songs with structured JSON output, a pause between batches, and the
local cache in ``data/classification_cache.json``, so a song is never sent twice for
the same playlist. Only title, artist, year and genres leave the computer.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Sequence

from spotify_sorter.ai.base import AIProvider
from spotify_sorter.ai.classifier import (
    BATCH_DELAY_SECONDS,
    BATCH_SIZE,
    ClassificationCache,
    assignments_from_cache,
    classify_tracks,
    count_pending,
)
from spotify_sorter.ai.providers import create_provider
from spotify_sorter.classifiers.base import (
    BaseClassifier,
    ClassificationResult,
    ProgressCallback,
    TargetPlaylist,
)
from spotify_sorter.config import AISettings
from spotify_sorter.spotify.models import Track


class LLMCloudClassifier(BaseClassifier):
    """Sends songs to the configured AI provider. Raises ``AIError`` on fatal errors."""

    method = "llm"
    needs_internet = True

    def __init__(
        self,
        provider: AIProvider,
        cache: ClassificationCache | None = None,
        batch_size: int = BATCH_SIZE,
        sleep: Callable[[float], None] = time.sleep,
        delay_seconds: float = BATCH_DELAY_SECONDS,
    ) -> None:
        self.provider = provider
        self.cache = cache or ClassificationCache()
        self.batch_size = batch_size
        self.sleep = sleep
        self.delay_seconds = delay_seconds

    @classmethod
    def from_settings(
        cls,
        settings: AISettings,
        cache: ClassificationCache | None = None,
        batch_size: int = BATCH_SIZE,
        delay_seconds: float = BATCH_DELAY_SECONDS,
    ) -> LLMCloudClassifier:
        return cls(
            create_provider(settings), cache, batch_size=batch_size, delay_seconds=delay_seconds
        )

    def pending(self, tracks: Sequence[Track], targets: Sequence[TargetPlaylist]) -> int:
        """Songs that still need the AI (the rest come from the cache, for free)."""
        return count_pending(tracks, targets, self.cache)

    def classify(
        self,
        tracks: Sequence[Track],
        targets: Sequence[TargetPlaylist],
        on_progress: ProgressCallback | None = None,
        only_ids: Collection[str] | None = None,
    ) -> ClassificationResult:
        """Classify ``tracks``; with ``only_ids``, ask the AI again for just those songs."""
        return classify_tracks(
            self.provider,
            tracks,
            targets,
            self.cache,
            batch_size=self.batch_size,
            on_progress=on_progress,
            sleep=self.sleep,
            delay_seconds=self.delay_seconds,
            only_ids=only_ids,
        )

    def partial_result(
        self, tracks: Sequence[Track], targets: Sequence[TargetPlaylist]
    ) -> ClassificationResult:
        """What is already decided in the cache, e.g. after a run stopped by an error."""
        return assignments_from_cache(tracks, targets, self.cache)
