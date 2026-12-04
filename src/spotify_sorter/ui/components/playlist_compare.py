"""Tool: compare two playlists (or a playlist and Liked Songs).

Reading is all it does, except for the optional "copy to B" action, which adds the
songs missing from playlist B after a dry run and an explicit confirmation.
"""

from __future__ import annotations

import pandas as pd
import spotipy
import streamlit as st

from spotify_sorter.spotify.compare import ComparisonReport, compare_collections
from spotify_sorter.spotify.duplicates import Confidence
from spotify_sorter.spotify.library import fetch_collection
from spotify_sorter.spotify.models import LIKED_SOURCE, Track
from spotify_sorter.spotify.uploader import PlaylistResult, add_to_playlist
from spotify_sorter.ui import state
from spotify_sorter.ui.components.collections import (
    CONFIDENCE_LABELS,
    READABLE_NOTE,
    SPOTIFY_ERRORS,
    artists,
    duration,
    forget_playlists,
    readable_playlists,
    refresh_playlists_button,
    show_spotify_error,
    source_options,
    track_link,
)

REPORT = "compare_report"
REPORT_VERSION = "compare_report_version"
COPY_RESULT = "compare_copy_result"
TABS = "compare_tab"
COPY = "Copiar"
LINK = st.column_config.LinkColumn(display_text="▶ Spotify")


def render() -> None:
    st.title("⚖️ Comparar playlists")
    st.write(
        "Elige dos colecciones y verás qué canciones **están en las dos**, cuáles **pueden "
        "estar** (otra versión, remaster, título con coletillas…) y cuáles están solo en una. "
        "Solo cambia tu Spotify si tú lo pides: puedes copiar a B las canciones que le faltan."
    )
    connection = state.get_spotify()
    if connection is None:
        st.info("Conecta tu cuenta de Spotify en el Paso 1.")
        return
    sp, user = connection

    options = source_options(readable_playlists(sp, user.id))
    if len(options) < 2:
        st.info("Necesitas al menos una playlist tuya o colaborativa con canciones.")
        return
    ids = list(options)
    _forget_missing(options)
    col1, col2 = st.columns(2)
    left = col1.selectbox("Colección A", ids, index=0, format_func=options.get, key="compare_left")
    right = col2.selectbox(
        "Colección B", ids, index=1, format_func=options.get, key="compare_right"
    )
    st.caption(READABLE_NOTE)
    refresh_playlists_button("compare_refresh")
    include_possible = st.checkbox(
        "Incluir posibles coincidencias (directos, remixes, títulos casi iguales)", value=True
    )

    if left == right:
        st.warning("Elige dos colecciones distintas.")
    elif st.button("⚖️ Comparar", type="primary"):
        report = _compare(sp, (left, options[left]), (right, options[right]), include_possible)
        if report is not None:
            st.session_state[REPORT] = report.model_copy(
                update={"left_id": left, "right_id": right}
            )
            st.session_state[REPORT_VERSION] = st.session_state.get(REPORT_VERSION, 0) + 1
            st.session_state.pop(COPY_RESULT, None)

    report = st.session_state.get(REPORT)
    if report is None and (result := st.session_state.get(COPY_RESULT)):
        _show_copy_result(result)  # after a real copy the comparison is gone
    if report is not None:
        _show(sp, report)


def _forget_missing(options: dict[str, str]) -> None:
    """Drop a saved comparison whose playlists no longer exist in Spotify."""
    report: ComparisonReport | None = st.session_state.get(REPORT)
    if report is None or {report.left_id, report.right_id} <= options.keys():
        return
    st.session_state.pop(REPORT, None)
    st.session_state.pop(COPY_RESULT, None)
    st.info(
        "Una de las playlists de la última comparación ya no está en tu Spotify, "
        "así que la he quitado. Elige otras y pulsa «Comparar»."
    )


def _compare(sp: spotipy.Spotify, left, right, include_possible: bool) -> ComparisonReport | None:
    bar = st.progress(0.0, text="Empezando…")
    collections = []
    try:
        for n, (source_id, name) in enumerate((left, right)):

            def on_progress(done: int, total: int, n=n, name=name) -> None:
                part = done / total if total else 1.0
                bar.progress((n + part) / 2, text=f"Leyendo «{name}»… {done}/{total}")

            collections.append(fetch_collection(sp, source_id, on_progress=on_progress))
    except SPOTIFY_ERRORS as exc:
        bar.empty()
        show_spotify_error(exc)
        return None
    bar.empty()
    return compare_collections(
        collections[0], collections[1], left[1], right[1], include_possible=include_possible
    )


def _show(sp: spotipy.Spotify, report: ComparisonReport) -> None:
    st.divider()
    st.markdown(
        f"**A:** {report.left_name} ({report.left_total})  ·  "
        f"**B:** {report.right_name} ({report.right_total})"
    )
    cols = st.columns(5)
    for col, confidence in zip(cols, Confidence, strict=False):
        col.metric(f"En ambas · {CONFIDENCE_LABELS[confidence]}", report.count(confidence))
    cols[3].metric("Solo en A", len(report.only_left))
    cols[4].metric("Solo en B", len(report.only_right))

    both = _match_rows(report)
    only_a = _track_rows(report.only_left)
    only_b = _track_rows(report.only_right)
    tab_both, tab_a, tab_b = st.tabs(
        [
            f"En ambas ({len(report.matches)})",
            f"Solo en A ({len(only_a)})",
            f"Solo en B ({len(only_b)})",
        ],
        key=TABS,  # remembers the open tab when a button or checkbox reruns the page
        on_change="rerun",
    )
    with tab_both:
        if both:
            st.dataframe(
                pd.DataFrame(both),
                hide_index=True,
                width="stretch",
                column_config={"▶ A": LINK, "▶ B": LINK},
            )
            st.caption(
                "Una canción de A puede tener varias filas si en B hay varias versiones "
                "(por ejemplo, la de estudio y la en directo)."
            )
        else:
            st.info("No tienen ninguna canción en común.")
    with tab_a:
        if only_a and report.right_id != LIKED_SOURCE:
            _copy_section(sp, report)
        elif only_a:
            st.dataframe(
                pd.DataFrame(only_a), hide_index=True, width="stretch", column_config={"▶": LINK}
            )
            st.caption("Para copiar canciones, elige una playlist (no «Me gusta») como B.")
        else:
            st.info("Ninguna: todo lo de A ya está en B.")
    with tab_b:
        if only_b:
            st.dataframe(
                pd.DataFrame(only_b), hide_index=True, width="stretch", column_config={"▶": LINK}
            )
        else:
            st.info("Ninguna: todo lo de B ya está en A.")

    export = [{"Resultado": f"En ambas · {r['Confianza']}", **r} for r in both]
    export += [{"Resultado": "Solo en A", **r} for r in only_a]
    export += [{"Resultado": "Solo en B", **r} for r in only_b]
    st.download_button(
        "⬇️ Descargar comparación (CSV)",
        pd.DataFrame(export).to_csv(index=False).encode("utf-8"),
        file_name="comparacion_playlists.csv",
        mime="text/csv",
    )


def _match_rows(report: ComparisonReport) -> list[dict]:
    return [
        {
            "Confianza": CONFIDENCE_LABELS[other.confidence],
            "Canción en A": match.left.title,
            "Canción en B": other.track.title,
            "Artista": artists(match.left),
            "Duración A": duration(match.left),
            "Duración B": duration(other.track),
            "Motivo": other.reason,
            "▶ A": track_link(match.left),
            "▶ B": track_link(other.track),
        }
        for match in report.matches
        for other in match.right
    ]


def _sorted_rows(tracks: list[Track]) -> list[tuple[Track, dict]]:
    """Tracks sorted by artist and title, each with its table row."""
    return [
        (
            t,
            {
                "Canción": t.title,
                "Artista": artists(t),
                "Álbum": t.album,
                "Año": t.year,
                "Duración": duration(t),
                "▶": track_link(t),
            },
        )
        for t in sorted(tracks, key=lambda t: (t.artist.casefold(), t.title.casefold()))
    ]


def _track_rows(tracks: list[Track]) -> list[dict]:
    return [row for _, row in _sorted_rows(tracks)]


# ── Copy the missing songs to B ──────────────────────────────


def _copy_section(sp: spotipy.Spotify, report: ComparisonReport) -> None:
    """Editable list of A's songs missing in B, with dry run and confirmed copy."""
    version = st.session_state.get(REPORT_VERSION, 0)
    base_key = f"copy_base_{version}"
    if base_key not in st.session_state:  # stable editor input (see playlist_builder)
        rows = [{"uri": t.uri, COPY: True, **row} for t, row in _sorted_rows(report.only_left)]
        st.session_state[base_key] = pd.DataFrame(rows).set_index("uri")
    base = st.session_state[base_key]
    edited = st.data_editor(
        base,
        key=f"copy_{version}",
        hide_index=True,
        width="stretch",
        disabled=[c for c in base.columns if c != COPY],
        column_config={
            COPY: st.column_config.CheckboxColumn(COPY, width="small"),
            "▶": LINK,
        },
    )
    chosen = {uri for uri, row in edited.iterrows() if row[COPY]}
    uris = [t.uri for t in report.only_left if t.uri in chosen]  # keep A's order
    target = report.right_name
    st.markdown(f"**{len(uris)}** canciones marcadas para añadir a «{target}».")
    if result := st.session_state.get(COPY_RESULT):
        _show_copy_result(result)
    st.caption(
        "Se añaden al final de B, en el orden de A, y nunca se borra nada. Las que ya "
        "están en B, aunque sea en otra versión (🟡), no aparecen en esta lista."
    )
    col1, col2 = st.columns(2)
    if col1.button("🔍 Simular (no cambia nada)", disabled=not uris, width="stretch"):
        _copy(sp, report, uris, dry_run=True)
    confirmed = col2.checkbox(
        f"Entiendo que se añadirán canciones a «{target}»", key=f"copy_confirm_{version}"
    )
    if col2.button(
        f"✅ Añadir a «{target}»",
        type="primary",
        disabled=not (confirmed and uris),
        width="stretch",
        key="copy_to_b",
    ):
        _copy(sp, report, uris, dry_run=False)


def _copy(sp: spotipy.Spotify, report: ComparisonReport, uris: list[str], dry_run: bool) -> None:
    with st.spinner("Simulando…" if dry_run else f"Añadiendo a «{report.right_name}»…"):
        result = add_to_playlist(sp, report.right_id, report.right_name, uris, dry_run=dry_run)
    st.session_state[COPY_RESULT] = result
    if not dry_run and result.added:
        st.session_state.pop(REPORT, None)  # B changed: the comparison is out of date
        forget_playlists()  # and so did its song count
    st.rerun()


def _show_copy_result(result: PlaylistResult) -> None:
    if result.error:
        st.error(result.error)
    elif result.dry_run:
        st.info(
            f"**Simulación:** se añadirían **{result.added}** canciones a «{result.name}»"
            + (f" ({result.already_present} ya estaban)" if result.already_present else "")
            + ". No se ha cambiado nada."
        )
    else:
        st.success(
            f"¡Hecho! Se añadieron {result.added} canciones a «{result.name}». 🎉 "
            "Pulsa «Comparar» para ver la comparación actualizada."
        )
    if result.failed_uris:
        st.warning(f"Spotify rechazó {len(result.failed_uris)} canciones (no disponibles).")
