import json

import pytest

from spotify_sorter.ai.base import AIError, AIProvider
from spotify_sorter.ai.classifier import (
    ClassificationCache,
    TargetPlaylist,
    _BatchClassification,
    _PlaylistIdeas,
    classify_tracks,
    suggest_playlists,
)
from spotify_sorter.classifiers.base import ClassificationResult, merge_results, unassigned_ids
from spotify_sorter.spotify.models import Track

CHILL = TargetPlaylist(name="Chill", description="Calm, acoustic songs")
GYM = TargetPlaylist(name="Gym", description="High energy songs")


def make_tracks(n: int) -> list[Track]:
    return [
        Track(id=f"t{i}", uri=f"spotify:track:t{i}", title=f"Song {i}", artist="A", year=2010)
        for i in range(n)
    ]


class FakeProvider(AIProvider):
    """Puts even-numbered songs in every requested playlist; records each request.

    Songs arrive numbered by "i"; the track number is read from the title ("Song 7").
    """

    name = "Fake"
    model = "fake"

    def __init__(self, errors: list[AIError] | None = None, drop_ids: set[str] = frozenset()):
        self.calls: list[dict] = []
        self.errors = list(errors or [])
        self.drop_ids = drop_ids

    def generate(self, system, prompt, schema):
        if self.errors:
            raise self.errors.pop(0)
        playlists = json.loads(prompt.split("PLAYLISTS:\n")[1].split("\n\nSONGS:")[0])
        songs = json.loads(prompt.split("SONGS:\n")[1])
        self.calls.append({"playlists": [p["name"] for p in playlists], "songs": songs})
        assignments = [
            {
                "i": s["i"],
                "playlists": [p["name"].upper() for p in playlists] + ["Unknown"]
                if _number(s) % 2 == 0
                else [],
            }
            for s in songs
            if f"t{_number(s)}" not in self.drop_ids
        ]
        assignments.append({"i": len(songs) + 1, "playlists": ["Chill"]})  # not in batch
        assignments.append({"i": 0, "playlists": ["Chill"]})
        return schema.model_validate({"assignments": assignments})


def _number(song: dict) -> int:
    return int(song["title"].split()[-1])


def _ids(call: dict) -> list[str]:
    return [f"t{_number(s)}" for s in call["songs"]]


@pytest.fixture
def cache(tmp_path):
    return ClassificationCache(tmp_path / "data" / "classification_cache.json")


def test_batches_of_100_with_short_indexes_and_pauses(cache):
    provider = FakeProvider()
    progress, sleeps = [], []
    result = classify_tracks(
        provider,
        make_tracks(250),
        [CHILL, GYM],
        cache,
        on_progress=lambda d, t: progress.append(d),
        sleep=sleeps.append,
    )
    assert [len(c["songs"]) for c in provider.calls] == [100, 100, 50]
    first = provider.calls[0]["songs"][0]
    assert first == {"i": 1, "title": "Song 0", "artist": "A", "year": 2010, "genres": []}
    assert [s["i"] for s in provider.calls[2]["songs"]] == list(range(1, 51))
    assert sleeps == [6.5, 6.5]  # between batches, not before the first
    assert result.sent_to_ai == 250 and result.from_cache == 0 and not result.failed_ids
    assert result.assignments["t0"] == ["Chill", "Gym"]  # case-normalized, unknown dropped
    assert result.assignments["t1"] == []
    assert result.assignments["t200"] == ["Chill", "Gym"]  # index mapped back per batch
    assert len(result.assignments) == 250
    assert progress == [0, 100, 200, 250]


def test_custom_batch_size_and_delay(cache):
    provider, sleeps = FakeProvider(), []
    classify_tracks(
        provider,
        make_tracks(5),
        [CHILL],
        cache,
        batch_size=2,
        delay_seconds=0.5,
        sleep=sleeps.append,
    )
    assert [len(c["songs"]) for c in provider.calls] == [2, 2, 1]
    assert sleeps == [0.5, 0.5]
    with pytest.raises(ValueError):
        classify_tracks(provider, make_tracks(1), [CHILL], cache, batch_size=0)


def test_only_ids_asks_again_for_just_those_songs(cache):
    classify_tracks(FakeProvider(), make_tracks(6), [CHILL, GYM], cache)
    provider = FakeProvider()
    result = classify_tracks(provider, make_tracks(6), [CHILL, GYM], cache, only_ids={"t1", "t3"})
    assert [_ids(c) for c in provider.calls] == [["t1", "t3"]]
    assert set(result.assignments) == {"t1", "t3"}
    assert cache.get("t0", CHILL) is True  # other songs keep their cached decisions


def test_second_run_is_served_from_cache(cache, tmp_path):
    classify_tracks(FakeProvider(), make_tracks(10), [CHILL, GYM], cache)
    provider = FakeProvider()
    reloaded = ClassificationCache(cache.path)
    result = classify_tracks(provider, make_tracks(10), [CHILL, GYM], reloaded)
    assert provider.calls == []
    assert result.from_cache == 10
    assert len(result.tracks_for("Chill")) == 5


def test_new_playlist_only_sends_that_playlist(cache):
    classify_tracks(FakeProvider(), make_tracks(10), [CHILL], cache)
    provider = FakeProvider()
    result = classify_tracks(provider, make_tracks(10), [CHILL, GYM], cache)
    assert [c["playlists"] for c in provider.calls] == [["Gym"]]
    assert result.assignments["t2"] == ["Chill", "Gym"]


def test_edited_description_reclassifies_only_that_playlist(cache):
    classify_tracks(FakeProvider(), make_tracks(4), [CHILL, GYM], cache)
    provider = FakeProvider()
    edited = TargetPlaylist(name="Gym", description="Songs for running")
    classify_tracks(provider, make_tracks(4), [CHILL, edited], cache)
    assert [c["playlists"] for c in provider.calls] == [["Gym"]]


def test_retryable_errors_are_retried(cache):
    sleeps = []
    provider = FakeProvider(errors=[AIError("busy", retryable=True)] * 2)
    result = classify_tracks(provider, make_tracks(3), [CHILL], cache, sleep=sleeps.append)
    assert sleeps == [2.0, 4.0]
    assert not result.failed_ids


def test_persistent_failure_marks_songs_failed_and_does_not_cache(cache):
    provider = FakeProvider(errors=[AIError("busy", retryable=True)] * 3)
    result = classify_tracks(provider, make_tracks(3), [CHILL], cache, sleep=lambda s: None)
    assert result.failed_ids == ["t0", "t1", "t2"]
    assert result.assignments == {}
    assert cache.get("t0", CHILL) is None


def test_missing_ids_are_failed_and_retried_next_run(cache):
    result = classify_tracks(FakeProvider(drop_ids={"t1"}), make_tracks(3), [CHILL], cache)
    assert result.failed_ids == ["t1"]
    provider = FakeProvider()
    classify_tracks(provider, make_tracks(3), [CHILL], cache)
    assert _ids(provider.calls[0]) == ["t1"]


def test_fatal_error_is_raised_and_earlier_batches_are_kept(cache):
    class FailSecond(FakeProvider):
        def generate(self, system, prompt, schema):
            if self.calls:
                raise AIError("bad key")
            return super().generate(system, prompt, schema)

    with pytest.raises(AIError, match="bad key"):
        classify_tracks(FailSecond(), make_tracks(160), [CHILL], cache, sleep=lambda s: None)
    assert len(ClassificationCache(cache.path).decisions) == 100


def test_unassigned_ids_and_merge_of_some_songs():
    tracks = make_tracks(4)
    previous = ClassificationResult(
        assignments={"t0": ["Chill"], "t1": [], "t2": ["Gym"]}, failed_ids=["t3"], method="rules"
    )
    assert unassigned_ids(tracks, previous) == ["t1", "t3"]
    assert unassigned_ids(tracks, None) == ["t0", "t1", "t2", "t3"]

    update = ClassificationResult(assignments={"t1": ["Gym"]}, failed_ids=["t3"], method="llm")
    merged = merge_results(previous, update, [CHILL, GYM])
    assert merged.assignments == {"t0": ["Chill"], "t1": ["Gym"], "t2": ["Gym"]}
    assert merged.failed_ids == ["t3"]
    assert merged.method == "rules+llm"
    assert merge_results(merged, update, [CHILL, GYM]).method == "rules+llm"


def test_merge_of_some_playlists_keeps_the_others():
    previous = ClassificationResult(
        assignments={"t0": ["Chill", "Gym"], "t1": ["Gym"], "t2": []},
        playlists=[CHILL.fingerprint, GYM.fingerprint],
    )
    party = TargetPlaylist(name="Party", description="Dance songs")
    update = ClassificationResult(
        assignments={"t0": [], "t1": ["Party"], "t2": ["Party"]}, method="llm"
    )
    merged = merge_results(previous, update, [party])
    assert merged.assignments == {"t0": ["Chill", "Gym"], "t1": ["Gym", "Party"], "t2": ["Party"]}
    assert merged.playlists == [CHILL.fingerprint, GYM.fingerprint, party.fingerprint]
    assert merged.updated == [party.fingerprint]

    # Re-classifying Gym replaces only Gym's songs.
    regym = merge_results(
        merged, ClassificationResult(assignments={"t0": [], "t2": ["Gym"]}), [GYM]
    )
    assert regym.assignments == {"t0": ["Chill"], "t1": ["Gym", "Party"], "t2": ["Party", "Gym"]}


def test_corrupt_cache_is_set_aside(tmp_path):
    path = tmp_path / "classification_cache.json"
    path.write_text("{not json")
    assert ClassificationCache(path).decisions == {}
    assert (tmp_path / "classification_cache.corrupt.json").exists()


def test_duplicate_target_names_rejected(cache):
    with pytest.raises(ValueError):
        classify_tracks(FakeProvider(), make_tracks(1), [CHILL, CHILL], cache)


class IdeasProvider(AIProvider):
    name = "Fake"
    model = "fake"

    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    def generate(self, system, prompt, schema):
        self.prompts.append((system, prompt))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return schema.model_validate({"playlists": answer})


def test_suggest_playlists_samples_and_filters():
    ideas = [{"name": f"Idea {i}", "description": f"Songs of kind {i}"} for i in range(6)]
    ideas += [
        {"name": "Chill", "description": "dup of existing"},
        {"name": " ", "description": "x"},
    ]
    provider = IdeasProvider([ideas])
    result = suggest_playlists(
        provider, make_tracks(500), existing_names=["chill"], sample_size=100, seed=1
    )
    assert [r.name for r in result] == [f"Idea {i}" for i in range(5)]
    system, prompt = provider.prompts[0]
    assert "exactly 5" in system and '"chill"' in system and "Spanish" in system
    sample = json.loads(prompt.split("SAMPLE SONGS:\n")[1])
    assert len(sample) == 100 and "id" not in sample[0]
    assert '"total_songs":500' in prompt


def test_suggest_retries_then_raises_last_error():
    provider = IdeasProvider([AIError("busy", retryable=True), [], AIError("busy2", True)])
    with pytest.raises(AIError, match="busy2"):
        suggest_playlists(provider, make_tracks(3), sleep=lambda s: None)


def test_output_schemas_are_valid_strict_json_schema():
    from google.genai import types
    from openai.lib._pydantic import to_strict_json_schema

    for schema in (_BatchClassification, _PlaylistIdeas):
        strict = to_strict_json_schema(schema)
        assert strict["additionalProperties"] is False
        types.GenerateContentConfig(response_mime_type="application/json", response_schema=schema)


def test_reset_classification(tmp_path):
    from spotify_sorter.ai.classifier import classification_saved, reset_classification

    result, cache_path = tmp_path / "result.json", tmp_path / "cache.json"
    assert not classification_saved(result, cache_path)
    result.write_text("{}")
    cache_path.write_text("{}")
    assert classification_saved(result, cache_path)
    reset_classification(result, cache_path)
    assert not result.exists() and not cache_path.exists()
    reset_classification(result, cache_path)  # nothing to delete: no error
