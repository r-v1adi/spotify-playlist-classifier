"""Tool: find repeated songs in Liked Songs and in the user's playlists, and remove the
copies the user chooses (after a dry run and an explicit confirmation)."""

from __future__ import annotations

import pandas as pd
import spotipy
import streamlit as st

from spotify_sorter.spotify.cleanup import RemovalPlan, RemovalResult, remove_all
from spotify_sorter.spotify.duplicates import CollectionReport, Confidence, analyze_collection
from spotify_sorter.spotify.library import fetch_entries
from spotify_sorter.spotify.models import LIKED_SOURCE, PlaylistInfo
from spotify_sorter.ui import state
from spotify_sorter.ui.components.collections import (
    CONFIDENCE_LABELS,
    LIKED_NAME,
    READABLE_NOTE,
    SPOTIFY_ERRORS,
    artists,
    duration,
    forget_playlists,
    readable_playlists,
    refresh_playlists_button,
    show_spotify_error,
    track_link,
)

REPORTS = "duplicates_reports"
VERSION = "duplicates_version"
RESULTS = "duplicates_removal_results"
DELETE = "Borrar"
# Groups whose extra copies are pre-selected for deletion (the first copy is kept).
PRESELECTED = {Confidence.EXACT, Confidence.VERY_LIKELY}


def render() -> None:
    st.title("🔍 Canciones repetidas")
    st.write(
        "Busca canciones repetidas en tus **Me gusta** y en tus playlists, también cuando el "
        "título cambia por coletillas como *Remastered 2011*, *feat.*, *Radio Edit* o "
        "*En directo*. Después **tú eliges** qué copias borrar; nada cambia en tu Spotify "
        "hasta que lo confirmes."
    )
    connection = state.get_spotify()
    if connection is None:
        st.info("Conecta tu cuenta de Spotify en el Paso 1.")
        return
    sp, user = connection

    playlists = readable_playlists(sp, user.id)
    include_liked = st.checkbox(LIKED_NAME, value=True)
    chosen = st.multiselect(
        "Playlists a revisar",
        options=[p.id for p in playlists],
        default=[p.id for p in playlists],
        format_func=lambda pid: next(
            f"{p.name} ({p.track_count})" for p in playlists if p.id == pid
        ),
        placeholder="Ninguna",
    )
    st.caption(READABLE_NOTE)
    refresh_playlists_button("duplicates_refresh")
    include_possible = st.checkbox(
        "Incluir posibles repetidas (directos, remixes, títulos casi iguales)", value=True
    )

    if st.button("🔍 Buscar repetidas", type="primary", disabled=not include_liked and not chosen):
        selected = [p for p in playlists if p.id in chosen]
        reports = _analyze(sp, include_liked, selected, include_possible)
        if reports is not None:
            st.session_state[REPORTS] = reports
            st.session_state[VERSION] = st.session_state.get(VERSION, 0) + 1
            st.session_state.pop(RESULTS, None)

    if results := st.session_state.get(RESULTS):
        _show_results(results)
    if reports := st.session_state.get(REPORTS):
        _show(sp, reports)


def _analyze(
    sp: spotipy.Spotify,
    include_liked: bool,
    playlists: list[PlaylistInfo],
    include_possible: bool,
) -> list[CollectionReport] | None:
    sources: list[tuple[str, str]] = [(LIKED_SOURCE, LIKED_NAME)] if include_liked else []
    sources += [(p.id, p.name) for p in playlists]
    bar = st.progress(0.0, text="Empezando…")
    reports = []
    try:
        for n, (source_id, name) in enumerate(sources):

            def on_progress(done: int, total: int, n=n, name=name) -> None:
                part = done / total if total else 1.0
                bar.progress((n + part) / len(sources), text=f"Leyendo «{name}»… {done}/{total}")

            entries = fetch_entries(sp, source_id, on_progress=on_progress)
            songs = [e for e in entries if e.track]
            reports.append(
                analyze_collection(
                    source_id,
                    name,
                    [e.track for e in songs],
                    include_possible,
                    positions=[e.position for e in songs],
                    entry_uris=[e.uri for e in entries],
                )
            )
    except SPOTIFY_ERRORS as exc:
        bar.empty()
        show_spotify_error(exc)
        return None
    bar.empty()
    return reports


# ── Results and selection ────────────────────────────────────


def _show(sp: spotipy.Spotify, reports: list[CollectionReport]) -> None:
    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Canciones revisadas", sum(r.total for r in reports))
    for col, confidence in zip((c2, c3, c4), Confidence, strict=True):
        col.metric(CONFIDENCE_LABELS[confidence], sum(r.count(confidence) for r in reports))

    with_groups = [r for r in reports if r.groups]
    if not with_groups:
        st.success("¡No hay canciones repetidas! 🎉")
        return

    st.markdown(
        "Marca en **Borrar** las copias que sobran. Ya vienen marcadas todas menos la primera "
        "en los grupos 🔴 y 🟠; en los 🟡 no se marca nada. **Si decides que un grupo no son "
        "la misma canción, desmarca todas sus filas** y no se borrará nada de él."
    )
    version = st.session_state.get(VERSION, 0)
    plans: list[RemovalPlan] = []
    all_rows: list[dict] = []
    for n, report in enumerate(with_groups):
        rows = _rows(report)
        all_rows += [{"Colección": report.name, **r} for r in rows]
        extra = sum(g.extra_copies for g in report.groups)
        with st.expander(
            f"**{report.name}**: {len(report.groups)} grupos ({extra} copias de más)",
            expanded=len(with_groups) == 1,
        ):
            selected = _selection_editor(rows, f"dup_{version}_{n}")
        plans.append(
            RemovalPlan(
                source_id=report.source_id,
                name=report.name,
                positions=selected,
                entry_uris=report.entry_uris,
            )
        )

    st.download_button(
        "⬇️ Descargar informe (CSV)",
        pd.DataFrame(all_rows).drop(columns=["pos", DELETE]).to_csv(index=False).encode("utf-8"),
        file_name="canciones_repetidas.csv",
        mime="text/csv",
    )
    _removal_section(sp, plans)


def _selection_editor(rows: list[dict], key: str) -> list[int]:
    """Editable table of one collection; returns the positions marked for deletion."""
    base_key = f"{key}_base"
    if base_key not in st.session_state:  # stable editor input (see playlist_builder)
        st.session_state[base_key] = pd.DataFrame(rows).set_index("pos")
    base = st.session_state[base_key]
    edited = st.data_editor(
        base,
        key=key,
        hide_index=True,
        width="stretch",
        disabled=[c for c in base.columns if c != DELETE],
        column_config={
            DELETE: st.column_config.CheckboxColumn(DELETE, width="small"),
            "Grupo": st.column_config.NumberColumn("Grupo", width="small"),
            "Abrir": st.column_config.LinkColumn("Abrir", display_text="▶ Spotify"),
        },
    )
    whole = [str(group) for group, marks in edited.groupby("Grupo")[DELETE] if marks.all()]
    if whole:
        st.warning(
            "Vas a borrar **todas** las copias del grupo "
            + ", ".join(whole)
            + ". Desmarca una si quieres conservar la canción."
        )
    return [int(pos) for pos, row in edited.iterrows() if row[DELETE]]


def _rows(report: CollectionReport) -> list[dict]:
    """One row per occurrence; ``pos`` is its real position in the collection."""
    rows = []
    for number, group in enumerate(report.groups, start=1):
        for k, (index, track) in enumerate(zip(group.indices, group.tracks, strict=True)):
            rows.append(
                {
                    "pos": report.position_of(index),
                    DELETE: group.confidence in PRESELECTED and k > 0,
                    "Grupo": number,
                    "Confianza": CONFIDENCE_LABELS[group.confidence],
                    "Canción": track.title,
                    "Artista": artists(track),
                    "Álbum": track.album,
                    "Año": track.year,
                    "Duración": duration(track),
                    "Motivo": "; ".join(group.reasons),
                    "Abrir": track_link(track),
                }
            )
    return rows


# ── Removal ──────────────────────────────────────────────────


def _removal_section(sp: spotipy.Spotify, plans: list[RemovalPlan]) -> None:
    st.subheader("Borrar las copias marcadas")
    plans = [p for p in plans if p.positions]
    total = sum(len(p.positions) for p in plans)
    if not total:
        st.info("No hay ninguna copia marcada para borrar.")
        return
    st.markdown(
        f"Se borrarán **{total}** canciones: "
        + ", ".join(f"{len(p.positions)} de «{p.name}»" for p in plans)
        + "."
    )
    st.caption(
        "Spotify borra todas las copias de una pista a la vez; si conservas alguna copia "
        "de esa misma pista, se vuelve a añadir en su sitio (solo cambia su fecha de "
        "añadido). Antes de borrar se comprueba que la playlist no haya cambiado."
    )
    col1, col2 = st.columns(2)
    if col1.button("🔍 Simular (no cambia nada)", width="stretch"):
        _remove(sp, plans, dry_run=True)
    confirmed = col2.checkbox("Entiendo que estas canciones se borrarán de mi Spotify")
    if col2.button(
        "🗑️ Borrar seleccionadas", type="primary", disabled=not confirmed, width="stretch"
    ):
        _remove(sp, plans, dry_run=False)


def _remove(sp: spotipy.Spotify, plans: list[RemovalPlan], dry_run: bool) -> None:
    with st.spinner("Simulando…" if dry_run else "Borrando…"):
        results = remove_all(sp, plans, dry_run=dry_run)
    st.session_state[RESULTS] = results
    if not dry_run:
        st.session_state.pop(REPORTS, None)  # the collections changed: analysis is stale
        forget_playlists()  # and so did their song counts
    st.rerun()


def _show_results(results: list[RemovalResult]) -> None:
    dry_run = results[0].dry_run
    for r in results:
        if r.error:
            st.error(f"«{r.name}»: {r.error}")
    # A playlist with lost_uris did delete its copies, so it still counts as done.
    done = [r for r in results if not r.error or r.lost_uris]
    removed = sum(r.removed for r in done)
    readded = sum(r.readded for r in done)
    verb = "se volverían" if dry_run else "se volvieron"
    kept = f" ({verb} a añadir {readded} copias que conservas)" if readded else ""
    if dry_run:
        st.info(
            f"**Simulación:** se borrarían **{removed}** canciones{kept}. No se ha cambiado nada."
        )
    elif removed:
        st.success(
            f"¡Hecho! Se borraron {removed} canciones{kept}. 🎉 Pulsa «Buscar repetidas» "
            "para revisar de nuevo."
        )
