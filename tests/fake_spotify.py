"""In-memory stand-in for spotipy.Spotify, used to test without network access."""

from __future__ import annotations

from typing import Any

import spotipy


def make_track(
    track_id: str,
    title: str,
    artist: str,
    artist_id: str | None = None,
    release_date: str = "2015-06-01",
) -> dict[str, Any]:
    track_id = track_id.ljust(22, "0")
    return {
        "type": "track",
        "id": track_id,
        "uri": f"spotify:track:{track_id}",
        "name": title,
        "artists": [{"id": artist_id or f"art_{artist}", "name": artist}],
        "album": {"name": f"{title} album", "release_date": release_date},
        "duration_ms": 200_500,
        "explicit": False,
        "popularity": 50,
        "is_local": False,
    }


class FakeSpotify:
    def __init__(
        self,
        liked: list[dict[str, Any]],
        playlists: dict[str, dict[str, Any]] | None = None,
        genres: dict[str, list[str]] | None = None,
        user_id: str = "me",
        page_size: int = 2,
        bad_uris: set[str] | None = None,
        artists_status: int | None = None,
    ) -> None:
        self.liked = liked
        self.playlists = playlists or {}  # id -> {"name", "owner", "items": [track]}
        self.genres = genres or {}
        self.user_id = user_id
        self.page_size = page_size
        self.bad_uris = bad_uris or set()
        self.artists_status = artists_status
        self.writes: list[tuple[str, Any]] = []
        self.artist_calls: list[str] = []
        self.artist_errors: list[Exception] = []  # raised in order by artist()

    # paging helpers
    def _page(self, kind: str, items: list[Any], offset: int, key: str | None = None) -> dict:
        chunk = items[offset : offset + self.page_size]
        has_next = offset + self.page_size < len(items)
        return {
            "items": [{key: x} if key else x for x in chunk],
            "total": len(items),
            "next": f"{kind}|{offset + self.page_size}" if has_next else None,
        }

    def next(self, page: dict) -> dict | None:
        kind, offset = page["next"].split("|")
        offset = int(offset)
        if kind == "liked":
            return self._page("liked", self.liked, offset, "track")
        if kind == "me_playlists":
            return self._page("me_playlists", self._playlist_summaries(), offset)
        return self._page(kind, self.playlists[kind]["items"], offset, "track")

    # read endpoints
    def current_user(self) -> dict:
        return {"id": self.user_id, "display_name": "Me"}

    def current_user_saved_tracks(self, limit: int = 20, offset: int = 0, market=None) -> dict:
        return self._page("liked", self.liked, offset, "track")

    def playlist_items(self, playlist_id: str, limit: int = 50, offset: int = 0, **_: Any) -> dict:
        return self._page(playlist_id, self.playlists[playlist_id]["items"], offset, "track")

    def _playlist_summaries(self) -> list[dict]:
        return [
            {
                "id": pid,
                "name": p["name"],
                "owner": {"id": p.get("owner", self.user_id)},
                "tracks": {"total": len(p["items"])},
                "public": False,
                "collaborative": p.get("collaborative", False),
                "description": "",
            }
            for pid, p in self.playlists.items()
        ]

    def current_user_playlists(self, limit: int = 50, offset: int = 0) -> dict:
        return self._page("me_playlists", self._playlist_summaries(), offset)

    def artist(self, artist_id: str) -> dict:
        self.artist_calls.append(artist_id)
        if self.artist_errors:
            raise self.artist_errors.pop(0)
        if self.artists_status:
            raise spotipy.SpotifyException(self.artists_status, -1, "error")
        return {"id": artist_id, "genres": self.genres.get(artist_id, [])}

    def artists(self, ids: list[str]) -> dict:
        if self.artists_status:
            raise spotipy.SpotifyException(self.artists_status, -1, "forbidden")
        assert len(ids) <= 50
        return {"artists": [{"id": a, "genres": self.genres.get(a, [])} for a in ids]}

    # write endpoints
    def current_user_playlist_create(self, name: str, public: bool = True, **kw: Any) -> dict:
        pid = f"new{len(self.playlists)}"
        self.playlists[pid] = {"name": name, "owner": self.user_id, "items": []}
        self.writes.append(("create", name))
        return {"id": pid}

    def playlist_add_items(self, playlist_id: str, items: list[str], position=None) -> dict:
        assert len(items) <= 100
        if any(uri in self.bad_uris for uri in items):
            raise spotipy.SpotifyException(400, -1, "Invalid track uri")
        new = [{"uri": uri, "id": uri[-22:]} for uri in items]
        target = self.playlists[playlist_id]["items"]
        if position is None:
            self.writes.append(("add", playlist_id, list(items)))
            target.extend(new)
        else:
            self.writes.append(("add_at", playlist_id, list(items), position))
            target[position:position] = new
        return {"snapshot_id": "x"}

    def playlist_remove_all_occurrences_of_items(self, playlist_id, items, snapshot_id=None):
        assert len(items) <= 100
        self.writes.append(("remove", playlist_id, list(items)))
        playlist = self.playlists[playlist_id]
        playlist["items"] = [t for t in playlist["items"] if t["uri"] not in items]
        return {"snapshot_id": "y"}

    def current_user_saved_tracks_delete(self, tracks=None):
        assert len(tracks) <= 50
        self.writes.append(("unsave", list(tracks)))
        self.liked = [t for t in self.liked if t["uri"] not in tracks]
