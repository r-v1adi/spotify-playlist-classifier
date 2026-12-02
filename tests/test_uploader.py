import inspect

from fake_spotify import FakeSpotify, make_track

from spotify_sorter.spotify.uploader import PlaylistPlan, to_track_uri, upload_playlists


def uri(n: str) -> str:
    return f"spotify:track:{n.ljust(22, '0')}"


def test_dry_run_is_the_default():
    assert inspect.signature(upload_playlists).parameters["dry_run"].default is True


def test_dry_run_makes_no_writes():
    sp = FakeSpotify([], playlists={"p1": {"name": "Chill", "items": [make_track("a", "S", "A")]}})
    plans = [
        PlaylistPlan(name="Chill", track_uris=[uri("a"), uri("b")]),
        PlaylistPlan(name="Gym", track_uris=[uri("c")]),
    ]
    report = upload_playlists(sp, "me", plans)
    assert sp.writes == []
    assert report.dry_run
    chill, gym = report.results
    assert (chill.created, chill.added, chill.already_present) == (False, 1, 1)
    assert (gym.created, gym.added) == (True, 1)


def test_real_upload_reuses_playlist_and_skips_existing():
    sp = FakeSpotify([], playlists={"p1": {"name": "Chill", "items": [make_track("a", "S", "A")]}})
    plans = [PlaylistPlan(name="Chill", track_uris=[uri("a"), uri("b")])]
    report = upload_playlists(sp, "me", plans, dry_run=False)
    assert sp.writes == [("add", "p1", [uri("b")])]
    assert report.total_added == 1


def test_does_not_reuse_playlists_owned_by_others():
    sp = FakeSpotify([], playlists={"p1": {"name": "Chill", "owner": "other", "items": []}})
    upload_playlists(sp, "me", [PlaylistPlan(name="Chill", track_uris=[uri("a")])], dry_run=False)
    assert sp.writes[0] == ("create", "Chill")


def test_batches_of_100_and_isolates_bad_uris():
    good = [uri(f"g{i:03d}x") for i in range(150)]
    bad = uri("bad")
    sp = FakeSpotify([], bad_uris={bad})
    plan = PlaylistPlan(name="Big", track_uris=[*good, bad])
    result = upload_playlists(sp, "me", [plan], dry_run=False).results[0]
    assert result.created and result.added == 150
    assert result.failed_uris == [bad]


def test_same_name_twice_creates_one_playlist():
    sp = FakeSpotify([])
    plans = [
        PlaylistPlan(name="X", track_uris=[uri("a")]),
        PlaylistPlan(name="X", track_uris=[uri("b")]),
    ]
    upload_playlists(sp, "me", plans, dry_run=False)
    assert [w for w in sp.writes if w[0] == "create"] == [("create", "X")]


def test_plan_normalizes_uris():
    tid = "a".ljust(22, "0")
    plan = PlaylistPlan(name=" Mix ", track_uris=[tid, f"spotify:track:{tid}", "garbage", ""])
    assert plan.name == "Mix"
    assert plan.track_uris == [f"spotify:track:{tid}"]
    assert to_track_uri("spotify:episode:" + tid) is None


def test_add_to_playlist_by_id_never_creates():
    from spotify_sorter.spotify.uploader import add_to_playlist

    assert inspect.signature(add_to_playlist).parameters["dry_run"].default is True
    sp = FakeSpotify(
        [],
        playlists={
            "p1": {"name": "Shared", "owner": "friend", "items": [make_track("a", "S", "A")]}
        },
    )
    dry = add_to_playlist(sp, "p1", "Shared", [uri("a"), uri("b"), uri("b")])
    assert sp.writes == []
    assert (dry.created, dry.added, dry.already_present) == (False, 1, 1)

    done = add_to_playlist(sp, "p1", "Shared", [uri("a"), uri("b")], dry_run=False)
    assert sp.writes == [("add", "p1", [uri("b")])]  # only the missing one, same playlist
    assert (done.created, done.added, done.playlist_id) == (False, 1, "p1")
