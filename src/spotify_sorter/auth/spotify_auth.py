"""OAuth2 Authorization Code flow, live credential check and saving credentials to .env.

Tokens are cached under data/ (never ./.cache).
Pure logic: no Streamlit, no print/input. Error messages are user-facing (Spanish).
"""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

import requests
import spotipy
from pydantic import BaseModel, SecretStr, field_validator
from requests.adapters import HTTPAdapter
from spotipy.cache_handler import CacheFileHandler
from spotipy.oauth2 import (
    SpotifyClientCredentials,
    SpotifyOAuth,
    SpotifyOauthError,
    start_local_http_server,
)
from urllib3.util.retry import Retry

from spotify_sorter.config import ENV_PATH, SPOTIFY_TOKEN_CACHE, read_env, write_env

DEFAULT_REDIRECT_URI = "http://127.0.0.1:8888/callback"

SCOPES: tuple[str, ...] = (
    "user-library-read",
    "user-library-modify",  # remove repeated songs from Liked Songs
    "playlist-read-private",
    "playlist-read-collaborative",
    "playlist-modify-public",
    "playlist-modify-private",
)

REQUESTS_TIMEOUT = 20
"""Seconds to wait for each Spotify answer (spotipy's default of 5 is too short)."""
HTTP_RETRIES = 3

ENV_CLIENT_ID = "SPOTIPY_CLIENT_ID"
ENV_CLIENT_SECRET = "SPOTIPY_CLIENT_SECRET"
ENV_REDIRECT_URI = "SPOTIPY_REDIRECT_URI"


class SpotifyAuthError(Exception):
    """Authentication or credential problem. The message is shown to the user."""


class SpotifyCredentials(BaseModel):
    """Credentials of the user's own Spotify Developer app."""

    client_id: str
    client_secret: SecretStr
    redirect_uri: str = DEFAULT_REDIRECT_URI

    @field_validator("client_id", "redirect_uri")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("no puede estar vacío")
        return value

    @field_validator("client_secret")
    @classmethod
    def _strip_secret(cls, value: SecretStr) -> SecretStr:
        stripped = value.get_secret_value().strip()
        if not stripped:
            raise ValueError("no puede estar vacío")
        return SecretStr(stripped)


class SpotifyUser(BaseModel):
    """The authenticated Spotify account."""

    id: str
    display_name: str


def load_credentials(env_path: Path = ENV_PATH) -> SpotifyCredentials | None:
    """Read credentials from the process environment, falling back to the .env file.

    Returns None if the client id or secret is missing.
    """

    def read(key: str) -> str:
        return read_env(key, env_path)

    client_id, client_secret = read(ENV_CLIENT_ID), read(ENV_CLIENT_SECRET)
    if not client_id or not client_secret:
        return None
    return SpotifyCredentials(
        client_id=client_id,
        client_secret=SecretStr(client_secret),
        redirect_uri=read(ENV_REDIRECT_URI) or DEFAULT_REDIRECT_URI,
    )


def save_credentials(credentials: SpotifyCredentials, env_path: Path = ENV_PATH) -> None:
    """Write credentials to the .env file (created with owner-only permissions)."""
    write_env(
        {
            ENV_CLIENT_ID: credentials.client_id,
            ENV_CLIENT_SECRET: credentials.client_secret.get_secret_value(),
            ENV_REDIRECT_URI: credentials.redirect_uri,
        },
        env_path,
    )


def validate_app_credentials(
    credentials: SpotifyCredentials, ignore_system_proxy: bool = True
) -> None:
    """Check the client id/secret against Spotify without asking the user to log in.

    Uses the Client Credentials flow (no user token is cached). Raises SpotifyAuthError.
    """
    manager = SpotifyClientCredentials(
        client_id=credentials.client_id,
        client_secret=credentials.client_secret.get_secret_value(),
        requests_session=_make_session(ignore_system_proxy),
        cache_handler=spotipy.MemoryCacheHandler(),
    )
    try:
        manager.get_access_token(as_dict=False)
    except SpotifyOauthError as exc:
        raise SpotifyAuthError(
            "Spotify ha rechazado el Client ID o el Client Secret. "
            "Cópialos de nuevo desde developer.spotify.com/dashboard."
        ) from exc
    except requests.RequestException as exc:
        raise SpotifyAuthError(
            "No se ha podido conectar con Spotify. Revisa tu conexión a internet."
        ) from exc


def build_auth_manager(
    credentials: SpotifyCredentials,
    scopes: tuple[str, ...] = SCOPES,
    cache_path: Path = SPOTIFY_TOKEN_CACHE,
    ignore_system_proxy: bool = True,
) -> SpotifyOAuth:
    """Create the OAuth manager. The user token is cached in ``cache_path`` (under data/)."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    return SpotifyOAuth(
        client_id=credentials.client_id,
        client_secret=credentials.client_secret.get_secret_value(),
        redirect_uri=credentials.redirect_uri,
        scope=" ".join(scopes),
        cache_handler=CacheFileHandler(cache_path=str(cache_path)),
        open_browser=False,
        requests_session=_make_session(ignore_system_proxy),
    )


def has_cached_token(auth_manager: SpotifyOAuth) -> bool:
    """True if a valid (or refreshable) user token is already cached."""
    return auth_manager.validate_token(auth_manager.cache_handler.get_cached_token()) is not None


def login_with_browser(
    auth_manager: SpotifyOAuth,
    on_auth_url: Callable[[str], None],
    timeout: float = 180,
) -> None:
    """Run the Authorization Code flow and cache the user token.

    Starts a one-shot server on the redirect URI's port, calls ``on_auth_url(url)`` so
    the caller can open/show the Spotify consent page, then waits up to ``timeout``
    seconds for Spotify to redirect back. Raises SpotifyAuthError.
    """
    redirect = urlparse(auth_manager.redirect_uri)
    if redirect.hostname not in ("127.0.0.1", "localhost") or not redirect.port:
        raise SpotifyAuthError(
            f"La Redirect URI debe ser exactamente {DEFAULT_REDIRECT_URI} "
            "(en tu .env y en el Dashboard de Spotify)."
        )
    try:
        server = start_local_http_server(redirect.port)
    except OSError as exc:
        raise SpotifyAuthError(
            f"El puerto {redirect.port} está ocupado por otro programa. "
            "Ciérralo (o reinicia el ordenador) y vuelve a intentarlo."
        ) from exc

    state = secrets.token_urlsafe(16)
    try:
        server.timeout = 1  # handle_request() returns every second to check the deadline
        on_auth_url(auth_manager.get_authorize_url(state=state))
        deadline = time.monotonic() + timeout
        while server.auth_code is None and server.error is None:
            if time.monotonic() > deadline:
                raise SpotifyAuthError(
                    "Se agotó el tiempo de espera. Pulsa de nuevo el botón para conectar."
                )
            server.handle_request()
    finally:
        server.server_close()

    if server.error is not None:
        raise SpotifyAuthError("Has cancelado la autorización en Spotify o se ha rechazado.")
    if getattr(server, "state", None) != state:
        raise SpotifyAuthError("La respuesta de Spotify no es válida. Inténtalo de nuevo.")
    try:
        auth_manager.get_access_token(server.auth_code, as_dict=False, check_cache=False)
    except SpotifyOauthError as exc:
        raise SpotifyAuthError(
            "Spotify no aceptó el inicio de sesión. Comprueba que la Redirect URI de tu "
            f"app es exactamente {DEFAULT_REDIRECT_URI}"
        ) from exc


def get_spotify_client(
    auth_manager: SpotifyOAuth, ignore_system_proxy: bool = True
) -> spotipy.Spotify:
    """Return an authenticated client. Requires a cached token (see login_with_browser).

    Raises SpotifyAuthError instead of letting spotipy fall back to a console prompt.
    """
    if not has_cached_token(auth_manager):
        raise SpotifyAuthError("Primero conecta tu cuenta de Spotify.")
    return spotipy.Spotify(
        auth_manager=auth_manager,
        requests_session=_make_session(ignore_system_proxy),
        requests_timeout=REQUESTS_TIMEOUT,
    )


def verify_connection(sp: spotipy.Spotify) -> SpotifyUser:
    """Call the API as the user to confirm the login works. Raises SpotifyAuthError."""
    try:
        me = sp.current_user()
    except SpotifyOauthError as exc:
        raise SpotifyAuthError(
            "No se pudo completar el inicio de sesión en Spotify. "
            f"Comprueba que la Redirect URI de tu app es exactamente {DEFAULT_REDIRECT_URI}"
        ) from exc
    except spotipy.SpotifyException as exc:
        if exc.http_status == 403:
            raise SpotifyAuthError(
                "Spotify no permite el acceso a esta cuenta. Si tu app está en modo "
                "desarrollo, añade tu email en 'User Management' del Dashboard."
            ) from exc
        raise SpotifyAuthError(f"Spotify devolvió un error ({exc.http_status}).") from exc
    except requests.RequestException as exc:
        raise SpotifyAuthError(
            "No se ha podido conectar con Spotify. Revisa tu conexión a internet."
        ) from exc
    if not me or not me.get("id"):
        raise SpotifyAuthError("Spotify no devolvió los datos de tu cuenta.")
    return SpotifyUser(id=me["id"], display_name=me.get("display_name") or me["id"])


def logout(cache_path: Path = SPOTIFY_TOKEN_CACHE) -> None:
    """Delete the cached user token."""
    cache_path.unlink(missing_ok=True)


def _make_session(ignore_system_proxy: bool) -> requests.Session:
    """HTTP session for spotipy, with automatic retries.

    System proxy variables are ignored by default (trust_env=False): a misconfigured
    proxy used to break the connection to Spotify.

    A custom session means spotipy does not install its own retries, so they are set
    here: connection errors, read timeouts and 5xx answers are retried for GET only
    (never for writes, which could add a song twice). 429 is not retried here: callers
    decide whether waiting for ``Retry-After`` is reasonable.
    """
    session = requests.Session()
    session.trust_env = not ignore_system_proxy
    retry = Retry(
        total=HTTP_RETRIES,
        connect=HTTP_RETRIES,
        read=HTTP_RETRIES,
        status=HTTP_RETRIES,
        backoff_factor=1.0,
        status_forcelist=(500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        raise_on_status=False,
        respect_retry_after_header=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session
