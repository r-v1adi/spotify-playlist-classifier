"""Step 3: choose how to classify, define target playlists and classify the library."""

from __future__ import annotations

import hashlib
import math

import pandas as pd
import streamlit as st

from spotify_sorter.ai.base import AIError
from spotify_sorter.ai.classifier import (
    BATCH_DELAY_SECONDS,
    BATCH_SIZE,
    classification_saved,
    reset_classification,
    save_targets,
    suggest_playlists,
)
from spotify_sorter.ai.providers import create_provider
from spotify_sorter.classifiers.base import (
    BaseClassifier,
    ClassificationResult,
    TargetPlaylist,
    merge_results,
    save_result,
    unassigned_ids,
)
from spotify_sorter.classifiers.llm_cloud import LLMCloudClassifier
from spotify_sorter.classifiers.local_embeddings import (
    MODEL_DOWNLOAD_MB,
    EmbeddingCache,
    EmbeddingClassifier,
    EmbeddingsUnavailableError,
    embeddings_available,
    model_is_downloaded,
)
from spotify_sorter.classifiers.presets import preset_playlists
from spotify_sorter.classifiers.rule_based import RuleBasedClassifier, understands
from spotify_sorter.config import (
    AI_PROVIDERS,
    AISettings,
    model_options,
    saved_ai_keys,
    set_active_ai,
)
from spotify_sorter.ui import state
from spotify_sorter.ui.components.review_table import LAST_REPORT

EDITOR_VERSION = "targets_editor_version"
FLASH = "classify_flash"
MODE = "classifier_mode"
AI_PROVIDER_CHOICE = "ai_provider_choice"
AI_MODEL_CHOICE = "ai_model_choice"
AI_BATCH_SIZE = "ai_batch_size"
AI_BATCH_DELAY = "ai_batch_delay"
NAME, DESCRIPTION = "Nombre", "Descripción (qué canciones entran)"

MODES: dict[str, tuple[str, str]] = {
    "embeddings": (
        "🧠 Local inteligente",
        "Entiende tus descripciones. Funciona en tu ordenador, sin claves y sin enviar nada.",
    ),
    "rules": (
        "⚡ Local rápido",
        "Instantáneo. Usa los géneros de Spotify y el año de cada canción.",
    ),
    "llm": (
        "☁️ IA en la nube",
        "Gemini, OpenAI, Groq u OpenRouter con tu clave. La más precisa; necesita internet.",
    ),
}
METHOD_LABELS = {key: label for key, (label, _) in MODES.items()}


def default_mode() -> str:
    return "embeddings" if embeddings_available() else "rules"


def render() -> None:
    st.title("Paso 3 · Tus playlists")
    library = state.get_library()
    if library is None or not library.tracks:
        st.info("Primero descarga tu biblioteca en el Paso 2.")
        return
    ai_settings = state.get_ai_settings()

    mode = _mode_selector(ai_settings is not None)
    if mode == "llm" and ai_settings is not None:
        _cloud_ai_picker(ai_settings)

    st.subheader("¿Qué playlists quieres?")
    st.write(
        "Empezamos con 6 playlists recomendadas. Cámbialas, bórralas o añade las tuyas "
        "**describiendo con tus palabras** qué canciones deben entrar. "
        "Una canción puede acabar en varias playlists o en ninguna."
    )
    targets = _targets_editor()

    col1, col2 = st.columns(2)
    if col1.button("📋 Volver a las 6 recomendadas", disabled=targets == preset_playlists()):
        _replace_targets(preset_playlists())
    if col2.button(
        "✨ Sugerir 5 playlists con IA",
        disabled=ai_settings is None,
        help="Analiza una muestra de tu biblioteca. Necesita una clave de IA (Paso 1).",
    ):
        _suggest(library, ai_settings, targets)

    st.divider()
    if not targets:
        st.caption("Añade al menos una playlist con nombre y descripción para clasificar.")
        return

    previous = state.get_result(targets)
    selected = _selection(targets, previous)
    total = len({t.id for t in library.tracks})
    classifier = (
        _classifier_info(mode, library.tracks, selected, total, ai_settings) if selected else None
    )
    if message := st.session_state.pop(FLASH, None):
        getattr(st, message[0])(message[1])

    unassigned = unassigned_ids(library.tracks, previous) if previous else []
    count = f"{len(selected)} playlist" + ("s" if len(selected) != 1 else "")
    with st.container(horizontal=True):
        if st.button(f"🤖 Clasificar en {count}", type="primary", disabled=classifier is None):
            _classify(classifier, library.tracks, selected, previous)
        if mode == "llm" and st.button(
            f"🔁 Clasificar solo las {len(unassigned)} sin asignar"
            if unassigned
            else "🔁 Clasificar solo las sin asignar",
            disabled=classifier is None or not unassigned,
            help="Pregunta otra vez a la IA, para las playlists elegidas, solo por las "
            "canciones que no entraron en ninguna playlist (o que son nuevas). "
            "Útil tras cambiar de modelo.",
        ):
            _classify(classifier, library.tracks, selected, previous, unassigned)
        if previous and st.button("Revisar resultado →"):
            state.go_to("review")
        if classification_saved() and st.button("🗑️ Empezar de cero"):
            _reset_dialog()
    if previous:
        st.caption(
            f"Última clasificación: {_method_label(previous.method)}, "
            f"{previous.classified_at.astimezone():%d/%m/%Y %H:%M}."
        )


def _selection(
    targets: list[TargetPlaylist], previous: ClassificationResult | None
) -> list[TargetPlaylist]:
    """Which playlists to classify now. New or edited ones are preselected."""
    covered = set(previous.playlists) if previous else set()
    done = [t.name for t in targets if t.fingerprint in covered]
    new = [t.name for t in targets if t.fingerprint not in covered]
    # A new key whenever the playlists change, so the preselection is recomputed.
    signature = hashlib.sha256("".join(t.fingerprint for t in targets).encode()).hexdigest()
    chosen = st.multiselect(
        "Playlists a clasificar ahora",
        [t.name for t in targets],
        default=new if done and new else [t.name for t in targets],
        key=f"classify_selection_{signature[:12]}",
        help="Solo se recalculan las playlists elegidas. Lo ya clasificado en las demás "
        "se conserva tal cual.",
    )
    if done and new:
        st.caption(
            "✅ Ya clasificadas: "
            + ", ".join(f"«{n}»" for n in done)
            + " · 🆕 Sin clasificar: "
            + ", ".join(f"«{n}»" for n in new)
        )
    if not chosen:
        st.caption("Elige al menos una playlist para clasificar.")
    return [t for t in targets if t.name in chosen]


def _method_label(method: str) -> str:
    return " + ".join(METHOD_LABELS.get(m, m) for m in method.split("+"))


# ── Mode ─────────────────────────────────────────────────────


def _mode_selector(has_ai_key: bool) -> str:
    options = list(MODES)
    if MODE not in st.session_state:
        st.session_state[MODE] = default_mode()
    mode = st.radio(
        "¿Cómo quieres clasificar?",
        options,
        key=MODE,
        format_func=lambda m: MODES[m][0],
        captions=[MODES[m][1] for m in options],
        horizontal=True,
    )
    if mode == "embeddings" and not embeddings_available():
        st.warning(
            "El modo local inteligente no está instalado en este equipo. "
            "Usa el modo rápido, o vuelve a instalar con `uv run spotify-sorter`."
        )
    elif mode == "embeddings" and not model_is_downloaded():
        st.info(
            f"La primera vez se descargará el modelo de IA local (unos {MODEL_DOWNLOAD_MB} MB). "
            "Después funciona sin internet.",
            icon="📦",
        )
    elif mode == "llm" and not has_ai_key:
        st.info("Para usar la IA en la nube, añade tu clave en el Paso 1 (es opcional).")
    return mode


def _cloud_ai_picker(current: AISettings) -> None:
    """Provider and model dropdowns (providers with a stored key). Saves changes to .env."""
    keys = saved_ai_keys()
    # .env is the source of truth: the callbacks write it before the rerun.
    st.session_state[AI_PROVIDER_CHOICE] = current.provider
    st.session_state[AI_MODEL_CHOICE] = current.model
    models = model_options(current.provider)
    if current.model not in models:
        models.insert(0, current.model)

    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.selectbox(
            "Proveedor",
            list(keys),
            key=AI_PROVIDER_CHOICE,
            format_func=lambda p: AI_PROVIDERS[p].label,
            on_change=_on_provider_change,
            help="Solo aparecen los proveedores con clave guardada. Añade más en el Paso 1.",
        )
        st.selectbox(
            "Modelo",
            models,
            key=AI_MODEL_CHOICE,
            accept_new_options=True,
            on_change=_on_model_change,
            help="Elige uno de la lista o escribe el nombre exacto de otro modelo: se guardará "
            "en la lista para la próxima vez.",
        )


def _on_provider_change() -> None:
    provider = st.session_state[AI_PROVIDER_CHOICE]
    set_active_ai(provider, AI_PROVIDERS[provider].models[0])


def _on_model_change() -> None:
    model = (st.session_state[AI_MODEL_CHOICE] or "").strip()
    if model:
        set_active_ai(st.session_state[AI_PROVIDER_CHOICE], model)


def _send_settings() -> tuple[int, float]:
    """Batch size and pause between batches (advanced, kept for the session)."""
    st.session_state.setdefault(AI_BATCH_SIZE, BATCH_SIZE)
    st.session_state.setdefault(AI_BATCH_DELAY, BATCH_DELAY_SECONDS)
    with st.expander("Ajustes de envío a la IA"):
        st.number_input(
            "Canciones por petición",
            min_value=10,
            max_value=500,
            step=10,
            key=AI_BATCH_SIZE,
            help="Más canciones por petición = menos peticiones, pero respuestas más largas.",
        )
        st.number_input(
            "Pausa entre peticiones (segundos)",
            min_value=0.0,
            max_value=120.0,
            step=0.5,
            format="%.1f",
            key=AI_BATCH_DELAY,
            help="6,5 s respeta el límite gratuito de Gemini (unas 10 peticiones por minuto). "
            "Con un plan de pago puedes bajarla a 0.",
        )
    return int(st.session_state[AI_BATCH_SIZE]), float(st.session_state[AI_BATCH_DELAY])


def _classifier_info(mode, tracks, targets, total, ai_settings) -> BaseClassifier | None:
    """Show what the chosen mode will do; return its classifier (None if not usable)."""
    if mode == "llm":
        if ai_settings is None:
            return None
        batch_size, delay = _send_settings()
        classifier = LLMCloudClassifier.from_settings(
            ai_settings, state.get_cache(), batch_size=batch_size, delay_seconds=delay
        )
        pending = classifier.pending(tracks, targets)
        estimate = ""
        if pending:
            requests = math.ceil(pending / batch_size)
            minutes = math.ceil((requests - 1) * delay / 60)
            wait = f", unos {minutes} min con las pausas" if minutes else ""
            noun = "petición" if requests == 1 else "peticiones"
            estimate = f" (≈ {requests} {noun} a la IA{wait})"
        st.markdown(
            f"**{total}** canciones · **{total - pending}** ya clasificadas (guardadas) · "
            f"**{pending}** por clasificar{estimate}"
        )
        return classifier

    no_genres = sum(not t.genres for t in {t.id: t for t in tracks}.values())
    st.markdown(f"**{total}** canciones listas para clasificar en tu ordenador.")
    if mode == "rules":
        if not_understood := [t.name for t in targets if not understands(t)]:
            st.warning(
                "El modo rápido no reconoce ningún género, ambiente ni década en: "
                + ", ".join(f"«{n}»" for n in not_understood)
                + ". Prueba el modo local inteligente o menciona géneros (p. ej. «rock», "
                "«reggaetón», «años 80»)."
            )
        if no_genres:
            st.caption(
                f"{no_genres} canciones no tienen géneros en Spotify: el modo rápido solo "
                "puede colocarlas en playlists por año (como «Clásicos Throwback»)."
            )
        return RuleBasedClassifier()
    if not embeddings_available():
        return None
    return EmbeddingClassifier(encoder=state.get_encoder(), cache=EmbeddingCache())


# ── Targets editor ───────────────────────────────────────────


def _targets_editor() -> list[TargetPlaylist]:
    """Editable table of target playlists. Returns the valid rows and saves changes."""
    current = state.get_targets()
    version = st.session_state.get(EDITOR_VERSION, 0)
    # The editor's input must stay identical between reruns (edits live in its own
    # state); it is rebuilt only when the version changes (suggestions, presets).
    base_key = f"targets_base_{version}"
    if base_key not in st.session_state:
        st.session_state[base_key] = pd.DataFrame(
            [{NAME: t.name, DESCRIPTION: t.description} for t in current],
            columns=[NAME, DESCRIPTION],
        )
    edited = st.data_editor(
        st.session_state[base_key],
        key=f"targets_{version}",
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_config={
            NAME: st.column_config.TextColumn(NAME, width="medium", max_chars=100),
            DESCRIPTION: st.column_config.TextColumn(DESCRIPTION, width="large", max_chars=300),
        },
    )

    # Keep the keywords and rules of presets (and earlier targets) the user kept.
    extras = {t.name.casefold(): t for t in current}
    targets: list[TargetPlaylist] = []
    seen: set[str] = set()
    problems: list[str] = []
    for row in edited.to_dict("records"):
        name, desc = (row.get(NAME) or "").strip(), (row.get(DESCRIPTION) or "").strip()
        if not name and not desc:
            continue
        if not name or not desc:
            problems.append(f"«{name or desc[:30]}» necesita nombre y descripción.")
            continue
        if name.casefold() in seen:
            problems.append(f"El nombre «{name}» está repetido.")
            continue
        seen.add(name.casefold())
        target = TargetPlaylist(name=name, description=desc)
        if (kept := extras.get(name.casefold())) is not None:
            target = target.model_copy(update={"keywords": kept.keywords, "rules": kept.rules})
        targets.append(target)
    for problem in problems:
        st.warning(problem)

    if targets != current:
        state.set_targets(targets)
        save_targets(targets)
    return targets


@st.dialog("¿Empezar de cero?")
def _reset_dialog() -> None:
    st.write(
        "Se borrará la clasificación de **todas** tus playlists y lo que la IA ya había "
        "decidido, así que tendrá que volver a analizar tus canciones."
    )
    st.caption("No se toca tu biblioteca, ni tus claves, ni nada de lo que ya subiste a Spotify.")
    also_targets = st.checkbox(
        "Volver también a las 6 playlists recomendadas (se borran las que has definido)"
    )
    with st.container(horizontal=True):
        if st.button("Sí, borrar", type="primary"):
            reset_classification()
            st.session_state.pop(LAST_REPORT, None)  # Paso 4 upload summary
            st.session_state[FLASH] = (
                "success",
                "Clasificación borrada. Ya puedes clasificar de nuevo desde cero.",
            )
            if also_targets:
                _replace_targets(preset_playlists())
            st.rerun()
        if st.button("Cancelar"):
            st.rerun()


def _replace_targets(targets: list[TargetPlaylist]) -> None:
    state.set_targets(targets)
    save_targets(targets)
    st.session_state[EDITOR_VERSION] = st.session_state.get(EDITOR_VERSION, 0) + 1
    st.rerun()


def _suggest(library, ai_settings, targets: list[TargetPlaylist]) -> None:
    existing = [t.name for t in targets] + [p.name for p in library.playlists if p.is_owned]
    with st.spinner("La IA está escuchando tu biblioteca…"):
        try:
            ideas = suggest_playlists(
                create_provider(ai_settings), library.tracks, existing_names=existing
            )
        except AIError as exc:
            st.error(str(exc))
            return
    _replace_targets(targets + ideas)


# ── Classification ───────────────────────────────────────────


def _classify(
    classifier: BaseClassifier,
    tracks,
    selected: list[TargetPlaylist],
    previous: ClassificationResult | None,
    only_ids: list[str] | None = None,
) -> None:
    """Classify into ``selected`` (all songs, or just ``only_ids`` with the cloud AI).

    The run is merged into ``previous``: other playlists keep their songs.
    """
    if isinstance(classifier, EmbeddingClassifier):
        with st.spinner("Preparando el modelo local… (la primera vez tarda unos minutos)"):
            try:
                classifier.encoder.load()
            except EmbeddingsUnavailableError as exc:
                st.error(str(exc))
                return

    bar = st.progress(0.0, text="Preparando…")

    def on_progress(done: int, total: int) -> None:
        bar.progress(done / total if total else 1.0, text=f"Clasificando… {done}/{total}")

    targets = state.get_targets()
    try:
        if only_ids is not None and isinstance(classifier, LLMCloudClassifier):
            run = classifier.classify(tracks, selected, on_progress, only_ids=only_ids)
        else:
            run = classifier.classify(tracks, selected, on_progress=on_progress)
    except (AIError, EmbeddingsUnavailableError) as exc:
        bar.empty()
        if isinstance(classifier, LLMCloudClassifier):
            wanted = set(only_ids) if only_ids is not None else None
            sent = [t for t in tracks if wanted is None or t.id in wanted]
            partial = classifier.partial_result(sent, selected)
            if partial.assignments:
                save_result(merge_results(previous, partial, selected), targets)
            st.error(f"{exc} Lo ya clasificado se ha guardado; puedes continuar luego.")
        else:
            st.error(str(exc))
        return
    bar.empty()
    result = merge_results(previous, run, selected)
    save_result(result, targets)
    st.session_state[FLASH] = _finished_message(run, selected, len(selected) < len(targets))
    st.rerun()


def _finished_message(
    run: ClassificationResult, selected: list[TargetPlaylist], partial: bool = False
) -> tuple[str, str]:
    if run.failed_ids:
        return (
            "warning",
            f"{len(run.failed_ids)} canciones no se pudieron clasificar. Pulsa de nuevo "
            "«Clasificar» para reintentarlo solo con ellas.",
        )
    counts = ", ".join(f"«{t.name}» {len(run.tracks_for(t.name))}" for t in selected)
    return (
        "success",
        f"¡Clasificación terminada! Canciones por playlist: {counts}. "
        + ("El resto de playlists no se ha tocado. " if partial else "")
        + "Ya puedes revisarla.",
    )
