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
from spotify_sorter.spotify.models import Track

CHILL = TargetPlaylist(name="Chill", description="Calm, acoustic songs")
GYM = TargetPlaylist(name="Gym", description="High energy songs")


def make_tracks(n: int) -> list[Track]:
    return [
        Track(id=f"t{i}", uri=f"spotify:track:t{i}", title=f"Song {i}", artist="A", year=2010)
        for i in range(n)
    ]


class FakeProvider(AIProvider):
    """Puts even-numbered songs in every requested playlist; records each request."""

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
                "id": s["id"],
                "playlists": [p["name"].upper() for p in playlists] + ["Unknown"]
                if int(s["id"][1:]) % 2 == 0
                else [],
            }
            for s in songs
            if s["id"] not in self.drop_ids
        ]
        assignments.append({"id": "not-in-batch", "playlists": ["Chill"]})
        return schema.model_validate({"assignments": assignments})


@pytest.fixture
def cache(tmp_path):
    return ClassificationCache(tmp_path / "data" / "classification_cache.json")


def test_batches_of_50_with_minimal_payload(cache):
    provider = FakeProvider()
    progress = []
    result = classify_tracks(
        provider, make_tracks(120), [CHILL, GYM], cache, on_progress=lambda d, t: progress.append(d)
    )
    assert [len(c["songs"]) for c in provider.calls] == [50, 50, 20]
    assert set(provider.calls[0]["songs"][0]) == {"id", "title", "artist", "year", "genres"}
    assert result.sent_to_ai == 120 and result.from_cache == 0 and not result.failed_ids
    assert result.assignments["t0"] == ["Chill", "Gym"]  # case-normalized, unknown dropped
    assert result.assignments["t1"] == []
    assert "not-in-batch" not in result.assignments
    assert progress == [0, 50, 100, 120]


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
    assert [s["id"] for s in provider.calls[0]["songs"]] == ["t1"]


def test_fatal_error_is_raised_and_earlier_batches_are_kept(cache):
    class FailSecond(FakeProvider):
        def generate(self, system, prompt, schema):
            if self.calls:
                raise AIError("bad key")
            return super().generate(system, prompt, schema)

    with pytest.raises(AIError, match="bad key"):
        classify_tracks(FailSecond(), make_tracks(60), [CHILL], cache)
    assert len(ClassificationCache(cache.path).decisions) == 50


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
