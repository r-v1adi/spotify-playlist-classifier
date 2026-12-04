import sys

import numpy as np
import pytest
from fake_encoder import FakeEncoder
from test_ai_classifier import FakeProvider

from spotify_sorter.ai.base import AIError
from spotify_sorter.ai.classifier import ClassificationCache, load_targets, save_targets
from spotify_sorter.classifiers.base import (
    BaseClassifier,
    ClassificationResult,
    PlaylistRules,
    TargetPlaylist,
    load_result,
    save_result,
)
from spotify_sorter.classifiers.llm_cloud import LLMCloudClassifier
from spotify_sorter.classifiers.local_embeddings import (
    EmbeddingCache,
    EmbeddingClassifier,
    EmbeddingsUnavailableError,
    SentenceTransformerEncoder,
    model_is_downloaded,
    track_text,
)
from spotify_sorter.classifiers.presets import (
    CHILL,
    FOCUS,
    INDIE,
    PARTY,
    PRESETS,
    THROWBACK,
    WORKOUT,
    find_preset,
    preset_playlists,
)
from spotify_sorter.classifiers.rule_based import (
    TAXONOMY,
    RuleBasedClassifier,
    families_for,
    rules_from_text,
    understands,
)
from spotify_sorter.spotify.models import Track


def song(tid, title, genres=(), year=2015, popularity=None, artist="Artist"):
    return Track(
        id=tid,
        uri=f"spotify:track:{tid}",
        title=title,
        artist=artist,
        year=year,
        popularity=popularity,
        genres=list(genres),
    )


LIBRARY = [
    song("reggaeton", "Gasolina", ["reggaeton", "latin hip hop"], 2018),
    song("metal", "Heavy", ["nu metal", "alternative metal"], 2015),
    song("lofi", "Study", ["lo-fi beats", "chillhop"], 2020),
    song("indie", "Wanna", ["indie rock", "sheffield indie"], 2013),
    song("old_pop", "Billie", ["pop"], 1983),
    song("no_genre", "Mystery", [], 2021),
    song("classical", "Clair", ["classical", "impressionism"], 2016),
]


def assigned(result, tid):
    return set(result.assignments[tid])


# ── Presets and taxonomy ─────────────────────────────────────


def test_six_presets_reference_known_families():
    assert [p.name for p in PRESETS] == [
        "Energía / Workout",
        "Chill / Relax",
        "Fiesta / Urbano",
        "Focus / Instrumental",
        "Clásicos Throwback",
        "Indie / Alternativo",
    ]
    for preset in PRESETS:
        assert preset.keywords
        assert set(preset.rules.families + preset.rules.exclude_families) <= TAXONOMY.keys()
    assert THROWBACK.rules.is_time_based
    assert find_preset("  chill / relax ") == CHILL
    copies = preset_playlists()
    copies[0].keywords.append("x")
    assert "x" not in WORKOUT.keywords  # presets are never mutated


@pytest.mark.parametrize(
    ("genre", "expected", "absent"),
    [
        ("latin trap", {"hip_hop", "urban_latin"}, set()),
        ("reggaetón", {"urban_latin"}, {"reggae"}),
        ("indie pop", {"indie", "pop"}, set()),
        ("r&b", {"soul_rnb"}, set()),
        ("dubstep", {"electronic", "hard_dance"}, {"reggae"}),
        ("alt z", {"alternative"}, set()),
        ("rockabilly", set(), {"rock"}),
    ],
)
def test_families_for_genres(genre, expected, absent):
    families = families_for(genre)
    assert expected <= families
    assert not families & absent


def test_rules_from_free_text():
    rock80 = rules_from_text("Rock ochentero", "Rock de los 80")
    assert rock80.families == ["rock"] and (rock80.min_year, rock80.max_year) == (1980, 1989)

    calm = rules_from_text("Dormir", "Canciones suaves. Nada de fiesta ni reggaetón")
    assert "chill" in calm.families
    assert {"urban_latin", "dance"} <= set(calm.exclude_families)
    assert "urban_latin" not in calm.families

    oldies = rules_from_text("Clásicos", "Canciones de siempre")
    assert oldies.is_time_based and oldies.max_year == 2009

    assert rules_from_text("Coche", "Para cantar en el coche").is_empty
    assert not understands(TargetPlaylist(name="Coche", description="Para cantar en el coche"))
    assert understands(TargetPlaylist(name="Hip hop", description="Rap de los 90s y 2000s"))


# ── Rule-based classifier ────────────────────────────────────


def test_rule_based_with_presets():
    result = RuleBasedClassifier().classify(LIBRARY, preset_playlists())
    assert isinstance(RuleBasedClassifier(), BaseClassifier)
    assert result.method == "rules" and not result.failed_ids
    assert PARTY.name in assigned(result, "reggaeton")
    assert CHILL.name not in assigned(result, "reggaeton")
    assert WORKOUT.name in assigned(result, "metal")
    assert CHILL.name not in assigned(result, "metal")  # excluded family
    assert {CHILL.name, FOCUS.name} <= assigned(result, "lofi")
    assert assigned(result, "indie") == {INDIE.name}
    assert assigned(result, "old_pop") == {THROWBACK.name}
    assert assigned(result, "no_genre") == set()
    assert FOCUS.name in assigned(result, "classical")
    assert result.stats["no_genres"] == 1


def test_rule_based_year_and_popularity():
    tracks = [
        song("hit90", "Hit", ["pop"], 1995, popularity=80),
        song("rare90", "Rare", ["pop"], 1995, popularity=10),  # below min_popularity
        song("unknown_pop", "Old", ["pop"], 1995),  # no popularity: rule ignored
        song("no_year", "When", ["pop"], None),  # unknown year: cannot be a classic
        song("new", "New", ["pop"], 2024, popularity=90),
    ]
    result = RuleBasedClassifier().classify(tracks, [THROWBACK])
    names = {tid for tid, names in result.assignments.items() if names}
    assert names == {"hit90", "unknown_pop"}


def test_rule_based_custom_playlist_and_validation():
    custom = TargetPlaylist(name="Perreo", description="Reggaetón y trap latino para la previa")
    result = RuleBasedClassifier().classify(LIBRARY + LIBRARY[:1], [custom])
    assert len(result.assignments) == len(LIBRARY)  # duplicates by id ignored
    assert assigned(result, "reggaeton") == {"Perreo"}
    assert assigned(result, "classical") == set()

    with pytest.raises(ValueError):
        RuleBasedClassifier().classify(LIBRARY, [])
    with pytest.raises(ValueError):
        RuleBasedClassifier().classify(LIBRARY, [custom, custom.model_copy()])


# ── Local embeddings classifier ──────────────────────────────


def semantic_targets():
    return [
        TargetPlaylist(name="Mar", description="ocean waves beach summer"),
        TargetPlaylist(name="Noche", description="night moon stars dark"),
        TargetPlaylist(name="Ciudad", description="city traffic streets neon"),
    ]


def semantic_library(n=30):
    themes = ["ocean waves beach", "night moon stars", "city traffic streets"]
    return [song(f"s{i}", f"{themes[i % 3]} song{i}", [], 2015 + i % 5) for i in range(n)]


def test_embeddings_match_by_meaning_and_use_cache(tmp_path):
    encoder = FakeEncoder()
    cache = EmbeddingCache(tmp_path / "emb.npz")
    classifier = EmbeddingClassifier(encoder=encoder, cache=cache)
    tracks = semantic_library()
    progress = []
    result = classifier.classify(
        tracks, semantic_targets(), on_progress=lambda d, t: progress.append(d)
    )

    assert result.method == "embeddings"
    for i, track in enumerate(tracks):
        assert assigned(result, track.id) == {["Mar", "Noche", "Ciudad"][i % 3]}
    assert progress[-1] == len(tracks)

    # Second run: song vectors come from the cache file; only playlists are encoded.
    encoder2 = FakeEncoder()
    again = EmbeddingClassifier(encoder=encoder2, cache=EmbeddingCache(tmp_path / "emb.npz"))
    result2 = again.classify(tracks, semantic_targets())
    assert result2.from_cache == len(tracks)
    assert encoder2.calls == [[f"{t.name}. {t.description}" for t in semantic_targets()]]
    assert result2.assignments == result.assignments


def test_embeddings_apply_hard_rules_and_time_based_playlists():
    tracks = semantic_library(30) + [song("old", "ocean waves beach oldie", [], 1980)]
    targets = semantic_targets()
    targets[0] = targets[0].model_copy(update={"rules": PlaylistRules(min_year=2016)})
    result = EmbeddingClassifier(encoder=FakeEncoder()).classify(tracks, targets + [THROWBACK])
    assert assigned(result, "old") == {THROWBACK.name}  # too old for "Mar", a classic
    assert assigned(result, "s0") == set()  # an ocean song, but from 2015 < 2016
    assert assigned(result, "s3") == {"Mar"}  # ocean song from 2018


def test_embeddings_genre_match_wins_when_title_says_nothing():
    tracks = semantic_library(30) + [song("edm", "Levels", ["progressive house", "edm"])]
    workout = WORKOUT.model_copy(deep=True)
    result = EmbeddingClassifier(encoder=FakeEncoder()).classify(
        tracks, semantic_targets() + [workout]
    )
    assert workout.name in assigned(result, "edm")


def test_embeddings_small_library_and_top_k():
    tracks = [song("a", "ocean waves beach night moon city streets")]
    targets = semantic_targets()
    result = EmbeddingClassifier(encoder=FakeEncoder(), top_k=1).classify(tracks, targets)
    assert len(result.assignments["a"]) <= 1
    assert EmbeddingClassifier(encoder=FakeEncoder()).classify([], targets).assignments == {}


def test_embedding_cache_roundtrip_and_corrupt_file(tmp_path):
    path = tmp_path / "emb.npz"
    cache = EmbeddingCache(path)
    cache.save()  # nothing to save: no file
    assert not path.exists()
    cache.put("k", np.ones(4, dtype=np.float32))
    cache.save()
    assert np.array_equal(EmbeddingCache(path).get("k"), np.ones(4))
    path.write_bytes(b"not numpy")
    assert EmbeddingCache(path).vectors == {}
    assert "Géneros: pop" in track_text(song("x", "T", ["pop"], 2000))


def test_encoder_reports_missing_library(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # import fails
    encoder = SentenceTransformerEncoder(cache_dir=tmp_path)
    with pytest.raises(EmbeddingsUnavailableError, match="no está instalado"):
        encoder.encode(["hola"])
    assert not model_is_downloaded(cache_dir=tmp_path)


# ── Cloud LLM classifier ─────────────────────────────────────


def test_llm_cloud_wraps_batch_classifier(tmp_path):
    cache = ClassificationCache(tmp_path / "cache.json")
    tracks = [song(f"t{i}", f"Song {i}") for i in range(4)]
    target = TargetPlaylist(name="Chill", description="Calm")
    classifier = LLMCloudClassifier(FakeProvider(), cache, sleep=lambda s: None)
    assert classifier.needs_internet and classifier.pending(tracks, [target]) == 4

    result = classifier.classify(tracks, [target])
    assert result.method == "llm"
    assert result.tracks_for("Chill") == ["t0", "t2"]
    assert classifier.pending(tracks, [target]) == 0
    assert classifier.partial_result(tracks, [target]).assignments == result.assignments

    failing = LLMCloudClassifier(FakeProvider(errors=[AIError("bad key")]), cache)
    with pytest.raises(AIError):
        failing.classify(tracks + [song("t9", "New")], [target])


# ── Persistence ──────────────────────────────────────────────


def test_result_is_stored_for_its_playlists(tmp_path):
    path = tmp_path / "result.json"
    targets = preset_playlists()[:2]
    result = ClassificationResult(assignments={"a": [targets[0].name]}, method="rules")
    assert load_result(targets, path) is None
    save_result(result, targets, path)
    loaded = load_result(targets, path)
    assert loaded.assignments == result.assignments and loaded.method == "rules"

    edited = [targets[0].model_copy(update={"description": "Otra cosa"}), targets[1]]
    kept = load_result(edited, path)  # the edited playlist is no longer covered
    assert kept.playlists == [targets[1].fingerprint] and kept.assignments == {"a": []}
    assert load_result([edited[0]], path) is None  # made for other playlists
    path.write_text("{broken", encoding="utf-8")
    assert load_result(targets, path) is None


def test_targets_keep_keywords_and_rules(tmp_path):
    path = tmp_path / "targets.json"
    assert load_targets(path) is None  # never saved: the UI shows the presets
    save_targets(preset_playlists(), path)
    assert load_targets(path) == preset_playlists()
    save_targets([], path)
    assert load_targets(path) == []


def test_stored_result_survives_adding_editing_and_removing_playlists(tmp_path):
    from spotify_sorter.classifiers.base import load_result, save_result

    path = tmp_path / "result.json"
    chill = TargetPlaylist(name="Chill", description="Calm songs")
    gym = TargetPlaylist(name="Gym", description="Energy")
    save_result(
        ClassificationResult(assignments={"a": ["Chill", "Gym"], "b": []}), [chill, gym], path
    )

    party = TargetPlaylist(name="Party", description="Dance")
    loaded = load_result([chill, gym, party], path)  # a playlist was added
    assert loaded.assignments == {"a": ["Chill", "Gym"], "b": []}
    assert loaded.playlists == [chill.fingerprint, gym.fingerprint]

    gym2 = TargetPlaylist(name="Gym", description="Running songs")
    loaded = load_result([chill, gym2], path)  # Gym edited: only Chill is still valid
    assert loaded.assignments == {"a": ["Chill"], "b": []}
    assert loaded.playlists == [chill.fingerprint]

    assert load_result([party], path) is None  # nothing in common
