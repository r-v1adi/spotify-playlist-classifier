"""Streamlit entry point and 4-step navigation.

Run with ``spotify-sorter`` (see README), or: streamlit run src/spotify_sorter/ui/app.py
"""

from __future__ import annotations

import streamlit as st

from spotify_sorter.auth.spotify_auth import load_credentials
from spotify_sorter.ui import state
from spotify_sorter.ui.components import (
    duplicates_finder,
    library_sync,
    playlist_builder,
    playlist_compare,
    review_table,
    setup_wizard,
    shutdown,
)


def _sidebar_status() -> None:
    connection = state.get_spotify()
    library = state.get_library()
    checks = [
        ("App de Spotify", load_credentials() is not None),
        ("Cuenta conectada", connection is not None),
        ("IA en la nube (opcional)", state.get_ai_settings() is not None),
        ("Biblioteca descargada", bool(library and library.tracks)),
        ("Playlists definidas", bool(state.get_targets())),
    ]
    with st.sidebar:
        st.caption("Estado")
        for label, ok in checks:
            st.markdown(f"{'✅' if ok else '⬜'} {label}")
        if connection:
            st.caption(f"Cuenta: **{connection[1].display_name}**")
        st.caption("Tus claves y datos se guardan solo en este ordenador.")


def main() -> None:
    st.set_page_config(page_title="Spotify AI Sorter", page_icon="🎧", layout="wide")
    if shutdown.goodbye_if_closing():
        return

    # Until the Spotify app is configured the app opens on step 1, then on step 2.
    # The AI key is optional: the local classifiers work without it.
    ready = load_credentials() is not None
    pages = {
        "setup": st.Page(
            setup_wizard.render,
            title="1 · Configuración",
            icon="⚙️",
            url_path="configuracion",
            default=not ready,
        ),
        "library": st.Page(
            library_sync.render,
            title="2 · Biblioteca",
            icon="📥",
            url_path="biblioteca",
            default=ready,
        ),
        "classify": st.Page(
            playlist_builder.render, title="3 · Playlists", icon="🤖", url_path="playlists"
        ),
        "review": st.Page(
            review_table.render, title="4 · Revisar y subir", icon="✅", url_path="revisar"
        ),
        "duplicates": st.Page(
            duplicates_finder.render,
            title="Canciones repetidas",
            icon="🔍",
            url_path="repetidas",
        ),
        "compare": st.Page(
            playlist_compare.render,
            title="Comparar playlists",
            icon="⚖️",
            url_path="comparar",
        ),
    }
    st.session_state[state.PAGES] = pages

    steps = [pages[k] for k in ("setup", "library", "classify", "review")]
    navigation = st.navigation(
        {"Pasos": steps, "Herramientas": [pages["duplicates"], pages["compare"]]},
        position="sidebar",
        expanded=True,
    )
    _sidebar_status()
    shutdown.exit_button()
    navigation.run()


main()
