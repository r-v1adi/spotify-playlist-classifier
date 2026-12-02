"""Step 2: download Liked Songs (and optionally owned playlists) into data/library.json."""

from __future__ import annotations

import pandas as pd
import spotipy
import streamlit as st

from spotify_sorter.config import LIBRARY_PATH
from spotify_sorter.spotify.library import sync_library
from spotify_sorter.ui import state
from spotify_sorter.ui.components.collections import SPOTIFY_ERRORS, show_spotify_error

PHASE_LABELS = {
    "liked": "Descargando tus canciones de «Me gusta»",
    "playlists": "Descargando canciones de las playlists elegidas",
    "genres": "Consultando los géneros de cada artista",
}


def render() -> None:
    st.title("Paso 2 · Tu biblioteca")
    connection = state.get_spotify()
    if connection is None:
        st.info("Primero conecta tu cuenta de Spotify en el Paso 1.")
        return
    sp, user = connection
    library = state.get_library()

    if library and library.user_id != user.id:
        st.warning("La biblioteca guardada es de otra cuenta. Vuelve a sincronizar.")
        library = None

    if library:
        c1, c2, c3 = st.columns(3)
        c1.metric("Canciones", len(library.tracks))
        c2.metric("Tus playlists", len(library.playlists))
        c3.metric("Última sincronización", library.synced_at.astimezone().strftime("%d/%m %H:%M"))
    else:
        st.write(
            "Vamos a descargar tus canciones de **«Me gusta»**. Solo se guardan datos básicos "
            "(título, artista, álbum, año y géneros) en tu ordenador."
        )

    extra_ids: list[str] = []
    with st.expander("Incluir también canciones de otras playlists (opcional)"):
        if not library:
            st.caption("Disponible después de la primera sincronización.")
        else:
            own = {p.id: p for p in library.playlists if p.is_owned}
            st.caption(
                "Spotify solo permite leer las playlists que has creado tú. Útil, por ejemplo, "
                "si importaste música de otra plataforma a una playlist."
            )
            extra_ids = st.multiselect(
                "Playlists",
                options=list(own),
                format_func=lambda pid: f"{own[pid].name} ({own[pid].track_count})",
            )

    fetch_genres = st.checkbox(
        "Consultar géneros de los artistas (más preciso, pero tarda más la primera vez)",
        value=True,
        help="Spotify obliga a pedir los artistas uno a uno. En siguientes "
        "sincronizaciones solo se consultan los artistas nuevos.",
    )

    label = "Volver a sincronizar" if library else "Descargar mi biblioteca"
    # Fixed key: the label changes after the first sync and must not lose the click.
    if st.button(label, type="primary", key="sync_library"):
        _run_sync(sp, user.id, extra_ids, fetch_genres, library)

    library = state.get_library()
    if library and library.user_id == user.id:
        _preview(library)
        if st.button("Ir al Paso 3 →"):
            state.go_to("classify")


def _run_sync(sp: spotipy.Spotify, user_id: str, extra_ids, fetch_genres: bool, previous) -> None:
    bar = st.progress(0.0, text="Conectando con Spotify…")

    def on_progress(phase: str, done: int, total: int) -> None:
        fraction = min(done / total, 1.0) if total else 0.0
        bar.progress(fraction, text=f"{PHASE_LABELS[phase]}… {done}/{total or '?'}")

    try:
        library = sync_library(
            sp,
            user_id,
            extra_playlist_ids=extra_ids,
            fetch_genres=fetch_genres,
            previous=previous,
            on_progress=on_progress,
        )
    except SPOTIFY_ERRORS as exc:
        bar.empty()
        show_spotify_error(exc)
        return
    library.save(LIBRARY_PATH)
    state.set_library(library)
    bar.empty()
    missing = sum(1 for t in library.tracks if not t.genres)
    st.success(f"¡Listo! {len(library.tracks)} canciones guardadas.")
    if library.genres_pending:
        st.warning(
            f"Spotify no respondió a tiempo y faltan los géneros de {library.genres_pending} "
            "artistas. Ya puedes seguir; si quieres completarlos, pulsa «Sincronizar» más "
            "tarde: continuará donde se quedó, sin repetir lo ya descargado."
        )
    if fetch_genres and missing == len(library.tracks) and library.tracks:
        st.info(
            "Spotify no ha devuelto géneros. Para clasificar, usa el modo «Local inteligente» "
            "o la IA en la nube: el modo rápido depende de los géneros."
        )


def _preview(library) -> None:
    st.subheader("Vista previa")
    df = pd.DataFrame(
        [
            {
                "Canción": t.title,
                "Artista": t.artist,
                "Álbum": t.album,
                "Año": t.year,
                "Géneros": ", ".join(t.genres),
            }
            for t in library.tracks
        ]
    )
    st.dataframe(df, hide_index=True, height=400)
