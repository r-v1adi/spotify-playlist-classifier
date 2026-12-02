import os
import stat

from spotify_sorter.auth import spotify_auth as auth


def test_save_and_load_credentials(tmp_path, monkeypatch):
    for key in (auth.ENV_CLIENT_ID, auth.ENV_CLIENT_SECRET, auth.ENV_REDIRECT_URI):
        monkeypatch.delenv(key, raising=False)
    env = tmp_path / ".env"
    assert auth.load_credentials(env) is None

    creds = auth.SpotifyCredentials(client_id=" id123 ", client_secret=" s3cr3t ")
    auth.save_credentials(creds, env)
    assert stat.S_IMODE(os.stat(env).st_mode) == 0o600

    loaded = auth.load_credentials(env)
    assert loaded.client_id == "id123"
    assert loaded.client_secret.get_secret_value() == "s3cr3t"
    assert loaded.redirect_uri == auth.DEFAULT_REDIRECT_URI
    assert "s3cr3t" not in repr(loaded)


def test_token_cache_goes_to_data_dir(tmp_path):
    creds = auth.SpotifyCredentials(client_id="id", client_secret="secret")
    cache = tmp_path / "data" / ".cache"
    manager = auth.build_auth_manager(creds, cache_path=cache)
    assert manager.cache_handler.cache_path == str(cache)
    assert cache.parent.is_dir()
    assert auth.has_cached_token(manager) is False


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _login(tmp_path, monkeypatch, query: str | None, timeout: float = 10):
    """Run login_with_browser while a thread plays the browser redirect."""
    import threading
    import urllib.parse
    import urllib.request

    port = _free_port()
    creds = auth.SpotifyCredentials(
        client_id="id", client_secret="secret", redirect_uri=f"http://127.0.0.1:{port}/callback"
    )
    manager = auth.build_auth_manager(creds, cache_path=tmp_path / ".cache")
    exchanged = []
    monkeypatch.setattr(manager, "get_access_token", lambda code, **_: exchanged.append(code))

    def on_url(url: str) -> None:
        state = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["state"][0]
        if query is None:
            return
        target = f"http://127.0.0.1:{port}/callback?{query.format(state=state)}"
        threading.Thread(target=lambda: urllib.request.urlopen(target, timeout=5).read()).start()

    auth.login_with_browser(manager, on_url, timeout=timeout)
    return exchanged


def test_login_with_browser_exchanges_code(tmp_path, monkeypatch):
    assert _login(tmp_path, monkeypatch, "code=abc&state={state}") == ["abc"]


def test_login_rejects_wrong_state(tmp_path, monkeypatch):
    import pytest

    with pytest.raises(auth.SpotifyAuthError, match="no es válida"):
        _login(tmp_path, monkeypatch, "code=abc&state=forged")


def test_login_reports_user_cancel_and_timeout(tmp_path, monkeypatch):
    import pytest

    with pytest.raises(auth.SpotifyAuthError, match="cancelado"):
        _login(tmp_path, monkeypatch, "error=access_denied&state={state}")
    with pytest.raises(auth.SpotifyAuthError, match="tiempo"):
        _login(tmp_path, monkeypatch, None, timeout=1.5)


def test_client_requires_cached_token(tmp_path):
    import pytest

    creds = auth.SpotifyCredentials(client_id="id", client_secret="secret")
    manager = auth.build_auth_manager(creds, cache_path=tmp_path / ".cache")
    with pytest.raises(auth.SpotifyAuthError):
        auth.get_spotify_client(manager)
