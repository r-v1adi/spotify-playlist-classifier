"""Slow or flaky Spotify: timeouts and rate limits must never crash the app."""

import requests
import spotipy
from fake_spotify import FakeSpotify, make_track
from streamlit.testing.v1 import AppTest

from spotify_sorter import config
from spotify_sorter.auth.spotify_auth import REQUESTS_TIMEOUT, SpotifyUser, _make_session
from spotify_sorter.spotify.library import enrich_genres, sync_library
from spotify_sorter.spotify.models import Library, Track
from spotify_sorter.ui import state

TIMEOUT = requests.exceptions.ReadTimeout("Read timed out. (read timeout=5)")


def liked(n=3):
    return [make_track(f"t{i}", f"Song {i}", f"Artist{i}") for i in range(n)]


def tracks(sp):
    return [Track.from_spotify(t, "liked") for t in sp.liked]


def test_session_retries_reads_only_and_waits_longer():
    assert REQUESTS_TIMEOUT >= 15
    retry = _make_session(True).get_adapter("https://api.spotify.com").max_retries
    assert retry.total == 3 and retry.read == 3
    assert retry.allowed_methods == frozenset({"GET"})  # never re-send a write
    assert 429 not in retry.status_forcelist


def test_a_timeout_is_retried():
    sp = FakeSpotify(liked(1), genres={"art_Artist0": ["pop"]})
    sp.artist_errors = [TIMEOUT]
    sleeps = []
    result = enrich_genres(sp, tracks(sp), sleep=sleeps.append)
    assert result == {"art_Artist0": ["pop"]} and result.pending == 0
    assert sleeps == [2.0]


def test_persistent_timeouts_stop_and_keep_what_was_fetched():
    sp = FakeSpotify(liked(3), genres={"art_Artist0": ["pop"]})
    songs = tracks(sp)
    first = enrich_genres(sp, songs[:1], sleep=lambda s: None)  # artist 0 already known
    sp.artist_errors = [TIMEOUT] * 3  # artist 1 never answers
    result = enrich_genres(sp, songs, known=first, sleep=lambda s: None)
    assert result == {"art_Artist0": ["pop"]}
    assert result.pending == 2
    assert songs[0].genres == ["pop"]

    # Next sync: only the missing artists are requested.
    sp.artist_calls.clear()
    again = enrich_genres(sp, songs, known=result, sleep=lambda s: None)
    assert sp.artist_calls == ["art_Artist1", "art_Artist2"] and again.pending == 0


def test_rate_limit_waits_only_when_short():
    sp = FakeSpotify(liked(2))
    short = spotipy.SpotifyException(429, -1, "slow down", headers={"Retry-After": "3"})
    sp.artist_errors = [short]
    sleeps = []
    assert enrich_genres(sp, tracks(sp), sleep=sleeps.append).pending == 0
    assert sleeps == [4.0]

    sp = FakeSpotify(liked(2))
    sp.artist_errors = [
        spotipy.SpotifyException(429, -1, "slow down", headers={"Retry-After": "3600"})
    ]
    sleeps = []
    assert enrich_genres(sp, tracks(sp), sleep=sleeps.append).pending == 2
    assert sleeps == []  # never waits an hour


def test_sync_records_pending_genres():
    sp = FakeSpotify(liked(2))
    sp.artist_errors = [
        spotipy.SpotifyException(429, -1, "slow down", headers={"Retry-After": "3600"})
    ]
    library = sync_library(sp, "me")
    assert len(library.tracks) == 2 and library.genres_pending == 2


def test_library_page_reports_instead_of_crashing(app_home, monkeypatch):
    config.write_env({"SPOTIPY_CLIENT_ID": "id", "SPOTIPY_CLIENT_SECRET": "secret"})
    sp = FakeSpotify(liked(2))
    monkeypatch.setattr(state, "get_spotify", lambda: (sp, SpotifyUser(id="me", display_name="Yo")))

    def script():
        from spotify_sorter.ui.components import library_sync

        library_sync.render()

    # Spotify asks to wait an hour: genre fetching stops at once, the sync goes on.
    sp.artist_errors = [
        spotipy.SpotifyException(429, -1, "slow down", headers={"Retry-After": "3600"})
    ]
    at = AppTest.from_function(script, default_timeout=10).run()
    sync = next(b for b in at.button if b.key == "sync_library")
    sync.click().run()
    assert not at.exception
    assert any("faltan los géneros de 2" in w.value for w in at.warning)
    assert Library.load(config.LIBRARY_PATH).genres_pending == 2

    # A timeout while reading Liked Songs: friendly error, no traceback.
    def broken(*a, **k):
        raise TIMEOUT

    sp.current_user_saved_tracks = broken
    sync = next(b for b in at.button if b.key == "sync_library")
    sync.click().run()
    assert not at.exception
    assert any("tardando demasiado" in e.value for e in at.error)
