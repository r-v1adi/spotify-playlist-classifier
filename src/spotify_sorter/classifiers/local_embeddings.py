"""Local semantic classifier with sentence-transformers (no API keys, no data sent).

Each song ("Title - Artist. Géneros: … Año …") and each playlist ("Name. Description.
Keywords") is turned into a vector by ``paraphrase-multilingual-MiniLM-L12-v2``, a
small multilingual model that runs on the CPU. The decision is hybrid:

- similarity is compared *within each playlist* (z-score over the whole library),
  because absolute cosine values between a song and a description are low and noisy;
- the genre points of ``rule_based`` are added (``rule_weight`` per point), since a
  title like "Levels" says little but the genre "progressive house" says a lot;
- a song is accepted with a combined score ``>= min_zscore`` (and, without genre
  points, ``similarity >= min_similarity``) or with a clear genre match as in
  ``rule_based``; only its ``top_k`` best playlists by combined score are kept;
- hard rules of the playlist (year range, excluded genres) still apply, and
  date-only playlists such as "Clásicos Throwback" are decided by those rules.

The model (~470 MB) is downloaded from Hugging Face the first time into
``data/models``; afterwards everything works offline. Song vectors are cached in
``data/embeddings_cache.npz`` so re-classifying only encodes new songs.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

from spotify_sorter.classifiers.base import (
    BaseClassifier,
    ClassificationResult,
    ProgressCallback,
    TargetPlaylist,
    report,
    unique_tracks,
    validate_targets,
)
from spotify_sorter.classifiers.rule_based import (
    MIN_SCORE,
    PreparedPlaylist,
    passes_hard_rules,
    rule_points,
)
from spotify_sorter.config import EMBEDDINGS_CACHE_PATH, MODELS_DIR
from spotify_sorter.spotify.models import Track

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_DOWNLOAD_MB = 470
ENCODE_CHUNK = 128
MIN_ZSCORE = 1.0
MIN_SIMILARITY = 0.15
SMALL_LIBRARY = 20
"""Below this many songs z-scores are meaningless; an absolute threshold is used."""
SMALL_LIBRARY_SIMILARITY = 0.35
SMALL_LIBRARY_RULE_WEIGHT = 0.1
RULE_WEIGHT = 0.5
TOP_K = 2


class EmbeddingsUnavailableError(RuntimeError):
    """The local model cannot be used (not installed, or first download failed)."""


def embeddings_available() -> bool:
    """True if sentence-transformers is installed (the model may still need downloading)."""
    return importlib.util.find_spec("sentence_transformers") is not None


def model_is_downloaded(model_name: str = DEFAULT_MODEL, cache_dir: Path = MODELS_DIR) -> bool:
    folder = cache_dir / f"models--{model_name.replace('/', '--')}"
    return folder.is_dir() and any(folder.glob("snapshots/*/config.json"))


# ── Encoders ─────────────────────────────────────────────────


class Encoder(Protocol):
    """Turns texts into L2-normalized float32 vectors, one row per text."""

    model_name: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEncoder:
    """Loads the model lazily, from ``cache_dir`` when available (offline)."""

    def __init__(self, model_name: str = DEFAULT_MODEL, cache_dir: Path = MODELS_DIR) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model: SentenceTransformer | None = None

    def load(self) -> None:
        """Load (downloading the first time). Raises EmbeddingsUnavailableError."""
        if self._model is not None:
            return
        # No usage telemetry; never ask the Hugging Face Hub for anything but the model.
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingsUnavailableError(
                "El modo local inteligente no está instalado en este equipo. "
                "Usa el modo rápido o reinstala con «uv run spotify-sorter»."
            ) from exc

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        offline = model_is_downloaded(self.model_name, self.cache_dir)
        try:
            self._model = SentenceTransformer(
                self.model_name,
                cache_folder=str(self.cache_dir),
                device="cpu",
                local_files_only=offline,
            )
        except Exception as exc:  # network, disk or corrupted download
            logger.warning("Could not load %s: %s", self.model_name, exc)
            raise EmbeddingsUnavailableError(
                "No se pudo descargar el modelo local. Comprueba tu conexión a internet "
                "(solo hace falta la primera vez) y vuelve a intentarlo."
            ) from exc

    def encode(self, texts: list[str]) -> np.ndarray:
        self.load()
        assert self._model is not None
        vectors = self._model.encode(
            texts,
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


# ── Vector cache ─────────────────────────────────────────────


class EmbeddingCache:
    """Song vectors keyed by hash(model + text), stored as a NumPy .npz (no pickle)."""

    def __init__(self, path: Path = EMBEDDINGS_CACHE_PATH) -> None:
        self.path = path
        self.vectors: dict[str, np.ndarray] = {}
        self._dirty = False
        self._load()

    @staticmethod
    def key(model_name: str, text: str) -> str:
        return hashlib.sha256(f"{model_name}\n{text}".encode()).hexdigest()[:24]

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            with np.load(self.path, allow_pickle=False) as data:
                keys, vectors = data["keys"], data["vectors"]
                self.vectors = dict(zip(keys.tolist(), vectors, strict=True))
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Ignoring unreadable embeddings cache: %s", exc)
            self.vectors = {}

    def get(self, key: str) -> np.ndarray | None:
        return self.vectors.get(key)

    def put(self, key: str, vector: np.ndarray) -> None:
        self.vectors[key] = vector
        self._dirty = True

    def save(self) -> None:
        if not self._dirty or not self.vectors:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp.npz")
        keys = np.array(list(self.vectors), dtype=str)
        with open(tmp, "wb") as fh:
            np.savez(fh, keys=keys, vectors=np.stack(list(self.vectors.values())))
        tmp.replace(self.path)
        self._dirty = False


# ── Texts ────────────────────────────────────────────────────


def track_text(track: Track) -> str:
    parts = [f"{track.title} - {track.artist}"]
    if track.genres:
        parts.append(f"Géneros: {', '.join(track.genres[:6])}")
    if track.year:
        parts.append(f"Año {track.year}")
    return ". ".join(parts)


def playlist_text(target: TargetPlaylist) -> str:
    text = f"{target.name}. {target.description}"
    return f"{text} {', '.join(target.keywords)}" if target.keywords else text


# ── Classifier ───────────────────────────────────────────────


class EmbeddingClassifier(BaseClassifier):
    """Semantic similarity between songs and playlist descriptions, computed locally."""

    method = "embeddings"

    def __init__(
        self,
        encoder: Encoder | None = None,
        cache: EmbeddingCache | None = None,
        min_zscore: float = MIN_ZSCORE,
        min_similarity: float = MIN_SIMILARITY,
        top_k: int = TOP_K,
        rule_weight: float = RULE_WEIGHT,
    ) -> None:
        self.encoder = encoder or SentenceTransformerEncoder()
        self.cache = cache
        self.min_zscore = min_zscore
        self.min_similarity = min_similarity
        self.top_k = top_k
        self.rule_weight = rule_weight

    def classify(
        self,
        tracks: Sequence[Track],
        targets: Sequence[TargetPlaylist],
        on_progress: ProgressCallback | None = None,
    ) -> ClassificationResult:
        validate_targets(targets)
        tracks = unique_tracks(tracks)
        result = ClassificationResult(method=self.method)
        if not tracks:
            return result

        song_vectors = self._encode_tracks(tracks, result, on_progress)
        playlist_vectors = self.encoder.encode([playlist_text(t) for t in targets])
        similarity = song_vectors @ playlist_vectors.T  # (songs, playlists), cosine
        prepared = [PreparedPlaylist.from_target(t) for t in targets]
        rules = [p.rules for p in prepared]
        points = np.array([[rule_points(t, p) for p in prepared] for t in tracks])
        semantic = np.array([not r.is_time_based for r in rules])
        accepted = self._accept(similarity, points, semantic)

        for i, track in enumerate(tracks):
            names = []
            for j, target in enumerate(targets):
                if not passes_hard_rules(track, rules[j]):
                    continue
                if rules[j].is_time_based or accepted[i, j]:
                    names.append(target.name)
            result.assignments[track.id] = names
        result.stats["no_genres"] = sum(not t.genres for t in tracks)
        return result

    def _encode_tracks(
        self,
        tracks: list[Track],
        result: ClassificationResult,
        on_progress: ProgressCallback | None,
    ) -> np.ndarray:
        model = self.encoder.model_name
        keys = [EmbeddingCache.key(model, track_text(t)) for t in tracks]
        vectors: list[np.ndarray | None] = [self.cache.get(k) if self.cache else None for k in keys]
        missing = [i for i, v in enumerate(vectors) if v is None]
        result.from_cache = len(tracks) - len(missing)
        done = result.from_cache
        report(on_progress, done, len(tracks))
        for start in range(0, len(missing), ENCODE_CHUNK):
            chunk = missing[start : start + ENCODE_CHUNK]
            encoded = self.encoder.encode([track_text(tracks[i]) for i in chunk])
            for i, vector in zip(chunk, encoded, strict=True):
                vectors[i] = vector
                if self.cache:
                    self.cache.put(keys[i], vector)
            if self.cache:
                self.cache.save()
            done += len(chunk)
            report(on_progress, done, len(tracks))
        return np.stack(vectors).astype(np.float32)

    def _accept(
        self, similarity: np.ndarray, points: np.ndarray, semantic: np.ndarray
    ) -> np.ndarray:
        """Boolean (songs, playlists) matrix of matches.

        ``points`` are the rule-based genre points of each (song, playlist).

        ``semantic`` marks the playlists decided by similarity (not date-only ones);
        only those compete for a song's ``top_k`` places.
        """
        if similarity.shape[0] < SMALL_LIBRARY:
            score = similarity + SMALL_LIBRARY_RULE_WEIGHT * points
            accepted = score >= SMALL_LIBRARY_SIMILARITY
        else:
            std = similarity.std(axis=0)
            z = (similarity - similarity.mean(axis=0)) / np.where(std > 1e-6, std, 1.0)
            score = z + self.rule_weight * points
            # The similarity floor only guards songs with no genre evidence at all.
            plausible = (similarity >= self.min_similarity) | (points > 0)
            accepted = (score >= self.min_zscore) & plausible
        # A clear genre match is enough on its own: some titles ("Levels") carry no
        # meaning for the model, but their genres ("progressive house") do.
        accepted |= points >= MIN_SCORE
        accepted &= semantic
        if self.top_k < int(semantic.sum()):
            # Keep only each song's top_k playlists.
            ranked = np.where(semantic, score, -np.inf)
            rank = np.argsort(-ranked, axis=1)[:, : self.top_k]
            best = np.zeros_like(accepted)
            np.put_along_axis(best, rank, True, axis=1)
            accepted &= best
        return accepted
