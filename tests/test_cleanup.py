import inspect

import pytest
from fake_spotify import FakeSpotify, make_track
from streamlit.testing.v1 import AppTest

from spotify_sorter.auth.spotify_auth import SCOPES, SpotifyUser
from spotify_sorter.spotify.cleanup import RemovalPlan, remove_all, remove_entries
from spotify_sorter.spotify.duplicates import analyze_collection
from spotify_sorter.spotify.library import fetch_entries
from spotify_sorter.spotify.models import Track
from spotify_sorter.ui import state
from spotify_sorter.ui.components.duplicates_finder import DELETE, _rows

A = make_track("a", "Song", "Band")
A2 = make_track("a2", "Song - Remastered 2011", "Band")
B = make_track("b", "Other", "Band")
C = make_track("c", "Third", "Band")
LOCAL = {"is_local": True, "uri": "spotify:local:x", "name": "Mine", "artists": []}


def playlist_sp(items, **kw):
    return FakeSpotify([], playlists={"p": {"name": "Mía", "items": list(items)}}, **kw)


def uris(sp, pid="p"):
    return [t["uri"] for t in sp.playlists[pid]["items"]]


def plan_for(sp, positions, pid="p"):
    return RemovalPlan(
        source_id=pid,
        name="Mía",
        positions=positions,
        entry_uris=[e.uri for e in fetch_entries(sp, pid)],
    )


def test_dry_run_is_default_and_writes_nothing():
    assert inspect.signature(remove_entries).parameters["dry_run"].default is True
    sp = playlist_sp([A, B, A])
    result = remove_entries(sp, plan_for(sp, [2]))
    assert sp.writes == []
    assert (result.removed, result.readded, result.error) == (1, 1, None)


@pytest.mark.parametrize(
    ("delete", "expected"),
    [
        ([2], [A, B, LOCAL, C, A2]),  # keep the first copy of A
        ([0], [B, A, LOCAL, C, A2]),  # keep the second copy, where it was
        ([5], [A, B, A, LOCAL, C]),  # remove the remastered version (another id)
        ([0, 2], [B, LOCAL, C, A2]),  # every copy of A
    ],
)
def test_remove_keeps_the_chosen_copies_in_place(delete, expected):
    sp = playlist_sp([A, B, A, LOCAL, C, A2])  # the local file also has a position
    result = remove_entries(sp, plan_for(sp, delete), dry_run=False)
    assert result.error is None
    assert uris(sp) == [t["uri"] for t in expected]
    assert result.removed == len(delete)


def test_nothing_is_touched_if_the_playlist_changed():
    sp = playlist_sp([A, B, A])
    plan = plan_for(sp, [2])
    sp.playlists["p"]["items"].append(C)  # changed after the analysis
    result = remove_entries(sp, plan, dry_run=False)
    assert "ha cambiado" in result.error
    assert sp.writes == []

    bad = plan.model_copy(update={"positions": [9]})
    assert "no coincide" in remove_entries(sp, bad, dry_run=False).error


def test_liked_songs_are_unsaved():
    assert "user-library-modify" in SCOPES
    sp = FakeSpotify([A, A2, B])
    plan = RemovalPlan(
        source_id="liked",
        name="Me gusta",
        positions=[1],
        entry_uris=[e.uri for e in fetch_entries(sp, "liked")],
    )
    assert remove_all(sp, [plan])[0].removed == 1 and sp.writes == []
    remove_all(sp, [plan, plan.model_copy(update={"positions": []})], dry_run=False)
    assert sp.writes == [("unsave", [A2["uri"]])]


def test_errors_are_reported():
    sp = playlist_sp([A, B, A])
    plan = plan_for(sp, [2])

    def forbidden(*a, **k):
        import spotipy

        raise spotipy.SpotifyException(403, -1, "forbidden")

    sp.playlist_remove_all_occurrences_of_items = forbidden
    assert "permiso" in remove_entries(sp, plan, dry_run=False).error

    sp = playlist_sp([A, B, A], bad_uris={A["uri"]})  # A cannot be added back
    result = remove_entries(sp, plan_for(sp, [2]), dry_run=False)
    assert result.lost_uris == [A["uri"]] and "Añádelas a mano" in result.error
    assert uris(sp) == [B["uri"]]


def test_preselection_keeps_first_copy_of_sure_groups():
    song, remaster, live = (
        Track.from_spotify(t, "liked") for t in (A, A2, make_track("l", "Song (Live)", "Band"))
    )
    # Remaster: very likely -> the second copy comes pre-marked for deletion.
    report = analyze_collection("liked", "Me gusta", [song, remaster], positions=[0, 1])
    assert [r[DELETE] for r in _rows(report)] == [False, True]
    # Studio + live: only possible -> nothing pre-marked; rows keep real positions.
    report = analyze_collection("liked", "Me gusta", [song, live], positions=[0, 3])
    rows = _rows(report)
    assert [r[DELETE] for r in rows] == [False, False] and [r["pos"] for r in rows] == [0, 3]


def test_duplicates_page_removes_after_confirmation(app_home, monkeypatch):
    sp = FakeSpotify([A, A2, C], playlists={"p": {"name": "Mía", "items": [A, B, A]}})
    monkeypatch.setattr(state, "get_spotify", lambda: (sp, SpotifyUser(id="me", display_name="Yo")))

    def script():
        from spotify_sorter.ui.components import duplicates_finder

        duplicates_finder.render()

    at = AppTest.from_function(script, default_timeout=10).run()
    next(b for b in at.button if "Buscar" in b.label).click().run()
    assert not at.exception
    assert any("Se borrarán **2**" in m.value for m in at.markdown)
    delete = next(b for b in at.button if "Borrar seleccionadas" in b.label)
    assert delete.disabled

    next(b for b in at.button if "Simular" in b.label).click().run()
    assert sp.writes == []
    assert any("se borrarían **2**" in i.value for i in at.info)

    next(c for c in at.checkbox if "Entiendo" in c.label).check().run()
    next(b for b in at.button if "Borrar seleccionadas" in b.label).click().run()
    assert not at.exception
    assert ("unsave", [A2["uri"]]) in sp.writes
    assert uris(sp) == [A["uri"], B["uri"]]
    assert any("Se borraron 2" in s.value for s in at.success)
