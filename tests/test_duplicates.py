import pytest
from fake_spotify import FakeSpotify, make_track
from streamlit.testing.v1 import AppTest

from spotify_sorter.auth.spotify_auth import SpotifyUser
from spotify_sorter.spotify.duplicates import (
    Confidence,
    analyze_collection,
    find_duplicates,
    split_title,
)
from spotify_sorter.spotify.models import Track
from spotify_sorter.ui import state


def t(tid, title, artist="Queen", duration=200, featured=()):
    return Track(
        id=tid,
        uri=f"spotify:track:{tid}",
        title=title,
        artist=artist,
        featured_artists=list(featured),
        duration_sec=duration,
    )


@pytest.mark.parametrize(
    ("title", "core", "descriptors"),
    [
        ("Song - 2011 Remaster", "song", set()),
        ("Song - Remastered 2009 Version", "song", set()),
        ("Song (feat. Pitbull)", "song", set()),
        ("Song feat. Pitbull", "song", set()),
        ("Tusa (with Nicki Minaj)", "tusa", set()),
        ("Song - Radio Edit", "song", set()),
        ("Song [Explicit]", "song", set()),
        ("Song (Live at Wembley 1986)", "song", {"live at wembley"}),
        ("Song - En Directo", "song", {"directo"}),
        ("Song (Kygo Remix)", "song", {"kygo remix"}),
        ("Song - Part 2", "song part 2", set()),  # not a tag: part of the name
        ("(I Can't Get No) Satisfaction - Mono", "satisfaction", set()),
        ("Don’t Stop Me Now", "dont stop me now", set()),
        ("Señorita", "senorita", set()),
    ],
)
def test_split_title(title, core, descriptors):
    assert split_title(title) == (core, frozenset(descriptors))


def confidences(groups):
    return [(g.confidence, sorted(x.id for x in g.tracks)) for g in groups]


def test_exact_and_neutral_suffixes():
    tracks = [
        t("a", "Bohemian Rhapsody"),
        t("b", "Bohemian Rhapsody - Remastered 2011", duration=201),
        t("c", "Other Song"),
        t("a", "Bohemian Rhapsody"),  # same track added twice
        t("d", "Under Pressure (feat. David Bowie)", featured=["David Bowie"]),
        t("e", "Under Pressure", artist="David Bowie"),  # artists overlap
    ]
    groups = find_duplicates(tracks)
    assert confidences(groups) == [
        # a/a is exact but the group also holds b: its weakest link decides.
        (Confidence.VERY_LIKELY, ["a", "a", "b"]),
        (Confidence.VERY_LIKELY, ["d", "e"]),
    ]
    assert groups[0].extra_copies == 2
    assert "Repetida (misma pista)" in groups[0].reasons

    only_exact = find_duplicates([t("x", "Song"), t("y", "Other"), t("x", "Song")])
    assert confidences(only_exact) == [(Confidence.EXACT, ["x", "x"])]


def test_possible_matches_and_filter():
    tracks = [
        t("s", "Song"),
        t("l", "Song (Live at Wembley)"),
        t("k1", "Track (Kygo Remix)", artist="Avicii"),
        t("k2", "Track (Tiësto Remix)", artist="Avicii"),
        t("r", "Long Song"),
        t("re", "Long Song - Radio Edit", duration=150),  # same tags, very different length
        t("c1", "Colorful", artist="Band"),
        t("c2", "Colourful", artist="Band"),
    ]
    groups = find_duplicates(tracks)
    assert {(g.confidence, tuple(sorted(x.id for x in g.tracks))) for g in groups} == {
        (Confidence.POSSIBLE, ("l", "s")),
        (Confidence.POSSIBLE, ("k1", "k2")),
        (Confidence.POSSIBLE, ("r", "re")),
        (Confidence.POSSIBLE, ("c1", "c2")),
    }
    live = next(g for g in groups if g.tracks[0].id in {"s", "l"})
    assert live.reasons == ["Versión distinta: en directo"]
    assert find_duplicates(tracks, include_possible=False) == []


def test_not_duplicates():
    tracks = [
        t("1", "Part 1"),
        t("2", "Part 2"),
        t("3", "Hello", artist="Adele"),
        t("4", "Hello", artist="Lionel Richie"),  # same title, other artist
        t("5", "Intro"),
        t("6", "Outro"),
    ]
    assert find_duplicates(tracks) == []
    report = analyze_collection("liked", "Me gusta", tracks)
    assert report.total == 6 and report.groups == []


# ── UI ───────────────────────────────────────────────────────


def _page() -> AppTest:
    def script():
        from spotify_sorter.ui.components import duplicates_finder

        duplicates_finder.render()

    return AppTest.from_function(script, default_timeout=10).run()


def test_duplicates_page_reads_only_readable_playlists(app_home, monkeypatch):
    liked = [
        make_track("a", "Hey Jude", "The Beatles"),
        make_track("b", "Hey Jude - Remastered 2015", "The Beatles"),
        make_track("c", "Yesterday", "The Beatles"),
    ]
    mine = [make_track("x", "Song", "Band"), make_track("y", "Other", "Band")]
    mine.append(mine[0])  # added twice
    sp = FakeSpotify(
        liked,
        playlists={
            "p1": {"name": "Mía", "items": mine},
            "p2": {"name": "Ajena", "owner": "someone", "items": liked},
            "p3": {"name": "Colaborativa", "owner": "friend", "collaborative": True, "items": []},
        },
    )
    monkeypatch.setattr(state, "get_spotify", lambda: (sp, SpotifyUser(id="me", display_name="Yo")))

    at = _page()
    assert not at.exception
    assert at.multiselect[0].options == ["Mía (3)"]  # followed and empty ones left out
    next(b for b in at.button if "Buscar" in b.label).click().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Canciones revisadas"] == "6"
    assert metrics["🔴 Seguro"] == "1" and metrics["🟠 Muy probable"] == "1"
    assert any("Descargar" in b.label for b in at.get("download_button"))
    assert sp.writes == []  # read-only
