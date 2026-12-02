from fake_spotify import FakeSpotify, make_track

from spotify_sorter.spotify.library import (
    enrich_genres,
    fetch_liked_tracks,
    merge_tracks,
    normalize_text,
    sync_library,
)
from spotify_sorter.spotify.models import Library, Track


def test_track_from_spotify_is_compact():
    raw = make_track("a1", "Song", "Artist", release_date="1999-01-01")
    track = Track.from_spotify(raw, source="liked")
    assert track is not None
    assert track.year == 1999
    assert track.duration_sec == 200
    assert track.sources == ["liked"]
    assert track.to_ai_payload() == {
        "id": track.id,
        "title": "Song",
        "artist": "Artist",
        "year": 1999,
        "genres": [],
    }


def test_track_from_spotify_skips_unusable_items():
    local = make_track("l1", "Local", "A") | {"is_local": True, "id": None}
    episode = make_track("e1", "Ep", "A") | {"type": "episode"}
    no_artist = make_track("n1", "X", "A") | {"artists": []}
    for raw in (None, local, episode, no_artist):
        assert Track.from_spotify(raw, source="liked") is None


def test_unknown_release_year():
    assert Track.from_spotify(make_track("y", "S", "A", release_date="0000"), "x").year is None


def test_normalize_text():
    assert normalize_text("Título (feat. Bad Bunny)") == "título"
    assert normalize_text("Song [Official Video]") == "song"
    assert normalize_text("Song - 2011 Remaster") == "song"
    assert normalize_text("Song - Remix") == "song remix"


def test_fetch_liked_paginates_and_reports_progress():
    liked = [make_track(f"t{i}", f"S{i}", "A") for i in range(5)]
    calls = []
    tracks = fetch_liked_tracks(FakeSpotify(liked), on_progress=lambda d, t: calls.append((d, t)))
    assert len(tracks) == 5
    assert calls[-1] == (5, 5)


def test_merge_deduplicates_and_joins_sources():
    a = Track.from_spotify(make_track("a", "Song (feat. X)", "Artist"), "liked")
    b = Track.from_spotify(make_track("b", "Song", "Artist"), "playlist:p")
    c = Track.from_spotify(make_track("c", "Other", "Aardvark"), "liked")
    merged = merge_tracks([a, c], [b])
    assert [t.title for t in merged] == ["Other", "Song (feat. X)"]
    assert merged[1].sources == ["liked", "playlist:p"]
    assert a.sources == ["liked"]  # inputs are not mutated


def test_enrich_genres_failure_is_not_fatal():
    tracks = [Track.from_spotify(make_track("a", "S", "A"), "liked")]
    assert enrich_genres(FakeSpotify([], artists_status=429), tracks) == {}
    assert tracks[0].genres == []


def test_enrich_genres_one_request_per_new_artist():
    tracks = [
        Track.from_spotify(make_track(f"t{i}", f"S{i}", f"Art{i % 3}"), "liked") for i in range(6)
    ]
    sp = FakeSpotify([], genres={"art_Art0": ["pop"], "art_Art1": ["rock"]})
    known = enrich_genres(sp, tracks, known={"art_Art2": ["jazz"]})
    assert sorted(sp.artist_calls) == ["art_Art0", "art_Art1"]
    assert known == {"art_Art0": ["pop"], "art_Art1": ["rock"], "art_Art2": ["jazz"]}
    assert [t.genres for t in tracks[:3]] == [["pop"], ["rock"], ["jazz"]]


def test_sync_library_roundtrip(tmp_path):
    liked = [make_track("a", "Song", "Artist", artist_id="art1")]
    sp = FakeSpotify(
        liked,
        playlists={
            "p1": {
                "name": "Import",
                "items": [
                    make_track("b", "Song (Live)", "Artist"),
                    make_track("c", "New", "Other"),
                ],
            },
            "p2": {"name": "Followed", "owner": "someone", "items": []},
        },
        genres={"art1": ["pop", "latin"]},
    )
    phases = []
    lib = sync_library(
        sp, "me", extra_playlist_ids=["p1"], on_progress=lambda p, d, n: phases.append(p)
    )
    assert {"liked", "playlists", "genres"} <= set(phases)
    again = sync_library(sp, "me", extra_playlist_ids=["p1"], previous=lib)
    assert again.artist_genres == lib.artist_genres
    assert sp.artist_calls.count("art1") == 1  # second sync reused known genres
    assert len(lib.tracks) == 2
    assert lib.tracks[0].genres == ["pop", "latin"]
    assert {p.name: p.is_owned for p in lib.playlists} == {"Import": True, "Followed": False}

    path = tmp_path / "data" / "library.json"
    lib.save(path)
    assert Library.load(path) == lib
    assert Library.load(tmp_path / "missing.json") is None
