"""Editable table to review and fix assignments before uploading to Spotify."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
import spotipy
import streamlit as st

from spotify_sorter.classifiers.base import ClassificationResult, TargetPlaylist
from spotify_sorter.spotify.models import Track
from spotify_sorter.spotify.uploader import PlaylistPlan, UploadReport, upload_playlists
from spotify_sorter.ui import state
from spotify_sorter.ui.components.collections import (
    SPOTIFY_ERRORS,
    forget_playlists,
    show_spotify_error,
)

INCLUDE, TITLE, ARTIST, YEAR, PLAYLISTS = "Incluir", "Canción", "Artista", "Año", "Playlists"
REVIEW_BASE = "review_base"
REVIEW_SIGNATURE = "review_signature"
REVIEW_VERSION = "review_version"
LAST_REPORT = "last_upload_report"
SPOTIFY_DESCRIPTION_LIMIT = 300


# ── Pure helpers (tested without Streamlit) ─────────────────


def build_review_frame(tracks: Sequence[Track], result: ClassificationResult) -> pd.DataFrame:
    """One row per classified song, indexed by Spotify URI. Assigned songs come first."""
    rows = []
    for track in {t.id: t for t in tracks}.values():
        if track.id not in result.assignments:
            continue
        playlists = list(result.assignments[track.id])
        rows.append(
            {
                "uri": track.uri,
                INCLUDE: bool(playlists),
                TITLE: track.title,
                ARTIST: track.artist,
                YEAR: track.year,
                PLAYLISTS: playlists,
            }
        )
    df = pd.DataFrame(rows, columns=["uri", INCLUDE, TITLE, ARTIST, YEAR, PLAYLISTS])
    df[YEAR] = df[YEAR].astype("Int64")
    df = df.sort_values([INCLUDE, ARTIST, TITLE], ascending=[False, True, True], key=_sort_key)
    return df.set_index("uri")


def _sort_key(column: pd.Series) -> pd.Series:
    return column.str.casefold() if column.dtype == object else column


def plans_from_frame(df: pd.DataFrame, targets: Sequence[TargetPlaylist]) -> list[PlaylistPlan]:
    """Turn the (edited) review table into one upload plan per target playlist."""
    plans = []
    for target in targets:
        uris = [
            uri
            for uri, row in df.iterrows()
            if row[INCLUDE] and target.name in (row[PLAYLISTS] or [])
        ]
        if uris:
            plans.append(
                PlaylistPlan(
                    name=target.name,
                    description=target.description[:SPOTIFY_DESCRIPTION_LIMIT],
                    track_uris=uris,
                )
            )
    return plans


def report_frame(report: UploadReport) -> pd.DataFrame:
    action_new = "Se creará" if report.dry_run else "Creada"
    action_upd = "Se actualizará" if report.dry_run else "Actualizada"
    return pd.DataFrame(
        [
            {
                "Playlist": r.name,
                "Acción": "❌ Error" if r.error else (action_new if r.created else action_upd),
                "Canciones nuevas": r.added,
                "Ya estaban": r.already_present,
                "Rechazadas por Spotify": len(r.failed_uris),
                "Detalle": r.error or "",
            }
            for r in report.results
        ]
    )


# ── UI ──────────────────────────────────────────────────────


def render() -> None:
    st.title("Paso 4 · Revisa y sube a Spotify")
    library = state.get_library()
    targets = state.get_targets()
    connection = state.get_spotify()
    if connection is None:
        st.info("Conecta tu cuenta de Spotify en el Paso 1.")
        return
    if library is None or not targets:
        st.info("Primero define tus playlists y clasifica tus canciones en el Paso 3.")
        return
    sp, user = connection

    result = state.get_result(targets)
    if result is None or not result.assignments:
        st.info(
            "Todavía no hay canciones clasificadas para estas playlists. "
            "Ve al Paso 3 y pulsa «Clasificar»."
        )
        return
    if pending := [t.name for t in targets if t.fingerprint not in result.playlists]:
        st.info(
            "Aún no has clasificado: "
            + ", ".join(f"«{n}»" for n in pending)
            + ". Puedes hacerlo en el Paso 3 sin perder lo de las demás."
        )
    unclassified = len({t.id for t in library.tracks} - result.assignments.keys())
    if unclassified:
        st.warning(
            f"{unclassified} canciones aún no están clasificadas y no aparecen aquí. "
            "Puedes clasificarlas en el Paso 3."
        )

    base = _review_base(library.tracks, targets, result)
    st.write(
        "Esto es lo que ha decidido la IA. **Cambia las playlists** de una canción haciendo "
        "doble clic en su celda, o **desmarca «Incluir»** para que no se suba. "
        "Usa la lupa de la tabla para buscar."
    )
    edited = st.data_editor(
        base,
        key=f"review_{st.session_state.get(REVIEW_VERSION, 0)}",
        hide_index=True,
        width="stretch",
        height=500,
        disabled=[TITLE, ARTIST, YEAR],
        column_config={
            INCLUDE: st.column_config.CheckboxColumn(INCLUDE, width="small"),
            TITLE: st.column_config.TextColumn(TITLE, width="medium"),
            ARTIST: st.column_config.TextColumn(ARTIST, width="medium"),
            YEAR: st.column_config.NumberColumn(YEAR, format="%d", width="small"),
            PLAYLISTS: st.column_config.MultiselectColumn(
                PLAYLISTS, options=[t.name for t in targets], width="large"
            ),
        },
    )
    if st.button("Deshacer mis cambios en la tabla"):
        st.session_state[REVIEW_VERSION] = st.session_state.get(REVIEW_VERSION, 0) + 1
        st.rerun()

    plans = plans_from_frame(edited, targets)
    _summary(plans, targets)
    _upload_section(sp, user.id, _choose_uploads(plans, targets, result))


def _choose_uploads(
    plans: list[PlaylistPlan], targets, result: ClassificationResult
) -> list[PlaylistPlan]:
    """Let the user upload only some playlists; the last classified are preselected."""
    names = [t.name for t in targets]
    recent = [t.name for t in targets if t.fingerprint in result.updated]
    chosen = st.multiselect(
        "Playlists que se subirán a Spotify",
        names,
        default=recent or names,
        key=f"upload_selection_{result.classified_at.timestamp()}",
        help="Las que no elijas no se tocan en Spotify. Por defecto, las que clasificaste "
        "la última vez.",
    )
    return [p for p in plans if p.name in chosen]


def _review_base(tracks, targets, result: ClassificationResult) -> pd.DataFrame:
    """Keep the editor input stable unless the classification itself changed."""
    signature = (
        tuple((t.name, t.description) for t in targets),
        result.method,
        result.classified_at,
        len(tracks),
    )
    if st.session_state.get(REVIEW_SIGNATURE) != signature:
        st.session_state[REVIEW_BASE] = build_review_frame(tracks, result)
        st.session_state[REVIEW_SIGNATURE] = signature
        st.session_state[REVIEW_VERSION] = st.session_state.get(REVIEW_VERSION, 0) + 1
    return st.session_state[REVIEW_BASE]


def _summary(plans: list[PlaylistPlan], targets) -> None:
    counts = {p.name: len(p.track_uris) for p in plans}
    st.subheader("Resumen")
    cols = st.columns(min(len(targets), 4) or 1)
    for i, target in enumerate(targets):
        cols[i % len(cols)].metric(target.name, f"{counts.get(target.name, 0)} canciones")


def _upload_section(sp: spotipy.Spotify, user_id: str, plans: list[PlaylistPlan]) -> None:
    st.subheader("Subir a Spotify")
    if not plans:
        st.info("No hay ninguna canción marcada para subir.")
        return
    st.caption(
        "Si ya tienes una playlist tuya con el mismo nombre, se reutiliza y solo se añaden "
        "las canciones que falten. **Nunca se borra nada** de tus playlists."
    )

    col1, col2 = st.columns(2)
    if col1.button("🔍 Simular (no cambia nada)", width="stretch"):
        _run_upload(sp, user_id, plans, dry_run=True)

    confirmed = col2.checkbox("Entiendo que se crearán o modificarán playlists en mi cuenta")
    if col2.button(
        "✅ Aplicar cambios en Spotify", type="primary", disabled=not confirmed, width="stretch"
    ):
        _run_upload(sp, user_id, plans, dry_run=False)

    report: UploadReport | None = st.session_state.get(LAST_REPORT)
    if report:
        if report.dry_run:
            st.info("**Simulación:** esto es lo que pasaría. No se ha cambiado nada.")
        elif report.has_errors:
            st.warning("Cambios aplicados, pero con algunos problemas (ver detalle).")
        else:
            st.success(f"¡Hecho! Se añadieron {report.total_added} canciones en Spotify. 🎉")
        st.dataframe(report_frame(report), hide_index=True, width="stretch")


def _run_upload(sp, user_id: str, plans: list[PlaylistPlan], dry_run: bool) -> None:
    bar = st.progress(0.0, text="Conectando con Spotify…")

    def on_progress(done: int, total: int, name: str) -> None:
        text = f"{'Simulando' if dry_run else 'Subiendo'} «{name}»…" if name else "Terminando…"
        bar.progress(done / total if total else 1.0, text=text)

    try:
        report = upload_playlists(sp, user_id, plans, dry_run=dry_run, on_progress=on_progress)
    except SPOTIFY_ERRORS as exc:
        bar.empty()
        show_spotify_error(exc)
        return
    bar.empty()
    st.session_state[LAST_REPORT] = report
    if not dry_run:
        forget_playlists()  # new playlists or new songs: reload the list next time
