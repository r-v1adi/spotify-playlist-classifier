from fake_spotify import FakeSpotify, make_track
from streamlit.testing.v1 import AppTest
from test_duplicates import t

from spotify_sorter.auth.spotify_auth import SpotifyUser
from spotify_sorter.spotify.compare import compare_collections
from spotify_sorter.spotify.duplicates import Confidence
from spotify_sorter.ui import state


def links(report):
    return {(m.left.id, c.track.id): c.confidence for m in report.matches for c in m.right}


def test_compare_collections_levels_and_leftovers():
    a = [
        t("same", "Bohemian Rhapsody"),
        t("orig", "Hey Jude", artist="The Beatles"),
        t("song", "Song", artist="Band"),
        t("only_a", "Yesterday", artist="The Beatles"),
        t("same", "Bohemian Rhapsody"),  # repeated inside A: counted once
    ]
    b = [
        t("same", "Bohemian Rhapsody"),
        t("remaster", "Hey Jude - Remastered 2015", artist="The Beatles", duration=201),
        t("studio", "Song", artist="Band"),
        t("live", "Song (Live)", artist="Band"),
        t("only_b", "Help!", artist="The Beatles"),
    ]
    report = compare_collections(a, b, "A", "B")
    assert links(report) == {
        ("same", "same"): Confidence.EXACT,
        ("orig", "remaster"): Confidence.VERY_LIKELY,
        ("song", "studio"): Confidence.VERY_LIKELY,
        ("song", "live"): Confidence.POSSIBLE,
    }
    song = next(m for m in report.matches if m.left.id == "song")
    assert [c.track.id for c in song.right] == ["studio", "live"]  # best first
    assert song.confidence == Confidence.VERY_LIKELY
    assert [x.id for x in report.only_left] == ["only_a"]
    assert [x.id for x in report.only_right] == ["only_b"]
    assert report.left_total == 4 and report.right_total == 5
    assert (report.count(Confidence.EXACT), report.count(Confidence.VERY_LIKELY)) == (1, 2)

    strict = compare_collections(a, b, include_possible=False)
    assert ("song", "live") not in links(strict)
    assert "live" in {x.id for x in strict.only_right}  # no longer linked to A


def test_compare_needs_the_same_artist():
    report = compare_collections(
        [t("1", "Hello", artist="Adele")], [t("2", "Hello", artist="Lionel")]
    )
    assert report.matches == [] and len(report.only_left) == len(report.only_right) == 1


def test_compare_page(app_home, monkeypatch):
    liked = [
        make_track("a", "Hey Jude", "The Beatles"),
        make_track("b", "Yesterday", "The Beatles"),
    ]
    mine = [make_track("c", "Hey Jude - Remastered 2015", "The Beatles"), liked[1]]
    sp = FakeSpotify(liked, playlists={"p1": {"name": "Mía", "items": mine}})
    monkeypatch.setattr(state, "get_spotify", lambda: (sp, SpotifyUser(id="me", display_name="Yo")))

    def script():
        from spotify_sorter.ui.components import playlist_compare

        playlist_compare.render()

    at = AppTest.from_function(script, default_timeout=10).run()
    assert not at.exception
    assert at.selectbox[0].value == "liked" and at.selectbox[1].value == "p1"
    next(b for b in at.button if "Comparar" in b.label).click().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["En ambas · 🔴 Seguro"] == "1"  # Yesterday
    assert metrics["En ambas · 🟠 Muy probable"] == "1"  # Hey Jude / remaster
    assert metrics["Solo en A"] == metrics["Solo en B"] == "0"
    assert sp.writes == []

    at.selectbox[1].set_value("liked").run()
    assert any("distintas" in w.value for w in at.warning)


def test_copy_missing_songs_to_b(app_home, monkeypatch):
    liked = [
        make_track("a", "Hey Jude", "The Beatles"),
        make_track("b", "Yesterday", "The Beatles"),
        make_track("d", "Help!", "The Beatles"),
    ]
    sp = FakeSpotify(liked, playlists={"p1": {"name": "Mía", "items": [liked[1]]}})
    monkeypatch.setattr(state, "get_spotify", lambda: (sp, SpotifyUser(id="me", display_name="Yo")))

    def script():
        from spotify_sorter.ui.components import playlist_compare

        playlist_compare.render()

    at = AppTest.from_function(script, default_timeout=10).run()
    next(b for b in at.button if "Comparar" in b.label).click().run()
    add = next(b for b in at.button if "Añadir a" in b.label)
    assert add.disabled  # needs the confirmation checkbox

    next(b for b in at.button if "Simular" in b.label).click().run()
    assert not at.exception
    assert sp.writes == []
    assert any("se añadirían **2**" in i.value for i in at.info)

    next(c for c in at.checkbox if "Entiendo" in c.label).check().run()
    next(b for b in at.button if "Añadir a" in b.label).click().run()
    assert not at.exception
    assert sp.writes == [("add", "p1", [liked[0]["uri"], liked[2]["uri"]])]
    assert any("Se añadieron 2" in s.value for s in at.success)
    assert not any(m.label == "Solo en A" for m in at.metric)  # stale comparison removed


def test_no_copy_when_b_is_liked_songs(app_home, monkeypatch):
    liked = [make_track("a", "Hey Jude", "The Beatles")]
    sp = FakeSpotify(liked, playlists={"p1": {"name": "Mía", "items": [make_track("x", "X", "Y")]}})
    monkeypatch.setattr(state, "get_spotify", lambda: (sp, SpotifyUser(id="me", display_name="Yo")))

    def script():
        from spotify_sorter.ui.components import playlist_compare

        playlist_compare.render()

    at = AppTest.from_function(script, default_timeout=10).run()
    at.selectbox[0].set_value("p1").run()
    at.selectbox[1].set_value("liked").run()
    next(b for b in at.button if "Comparar" in b.label).click().run()
    assert not any("Añadir a" in b.label for b in at.button)
    assert any("no «Me gusta»" in c.value for c in at.caption)
