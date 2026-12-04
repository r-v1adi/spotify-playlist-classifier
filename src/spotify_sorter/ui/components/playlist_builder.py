"""Step 3: choose how to classify, define target playlists and classify the library."""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from spotify_sorter.ai.base import AIError
from spotify_sorter.ai.classifier import (
    BATCH_DELAY_SECONDS,
    BATCH_SIZE,
    merge_results,
    save_targets,
    suggest_playlists,
    unassigned_ids,
)
from spotify_sorter.ai.providers import create_provider
from spotify_sorter.classifiers.base import (
    BaseClassifier,
    ClassificationResult,
    TargetPlaylist,
    save_result,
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

    total = len({t.id for t in library.tracks})
    classifier = _classifier_info(mode, library.tracks, targets, total, ai_settings)
    if message := st.session_state.pop(FLASH, None):
        getattr(st, message[0])(message[1])

    previous = state.get_result(targets)
    unassigned = unassigned_ids(library.tracks, previous) if previous else []
    with st.container(horizontal=True):
        if st.button("🤖 Clasificar canciones", type="primary", disabled=classifier is None):
            _classify(classifier, library.tracks, targets)
        if mode == "llm" and st.button(
            f"🔁 Clasificar solo las {len(unassigned)} sin asignar"
            if unassigned
            else "🔁 Clasificar solo las sin asignar",
            disabled=classifier is None or not unassigned,
            help="Pregunta otra vez a la IA solo por las canciones que no entraron en "
            "ninguna playlist (o que son nuevas). Útil tras cambiar de modelo.",
        ):
            _classify(classifier, library.tracks, targets, previous, unassigned)
        if previous and st.button("Revisar resultado →"):
            state.go_to("review")
    if previous:
        st.caption(
            f"Última clasificación: {_method_label(previous.method)}, "
            f"{previous.classified_at.astimezone():%d/%m/%Y %H:%M}."
        )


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
    targets: list[TargetPlaylist],
    previous: ClassificationResult | None = None,
    only_ids: list[str] | None = None,
) -> None:
    """Classify everything, or with ``only_ids`` just those songs merged into ``previous``."""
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

    subset = only_ids is not None and previous is not None
    try:
        if subset and isinstance(classifier, LLMCloudClassifier):
            result = merge_results(
                previous, classifier.classify(tracks, targets, on_progress, only_ids=only_ids)
            )
        else:
            result = classifier.classify(tracks, targets, on_progress=on_progress)
    except (AIError, EmbeddingsUnavailableError) as exc:
        bar.empty()
        if isinstance(classifier, LLMCloudClassifier):
            if subset:
                wanted = set(only_ids)
                partial = classifier.partial_result([t for t in tracks if t.id in wanted], targets)
                save_result(merge_results(previous, partial), targets)
            else:
                partial = classifier.partial_result(tracks, targets)
                if partial.assignments:
                    save_result(partial, targets)
            st.error(f"{exc} Lo ya clasificado se ha guardado; puedes continuar luego.")
        else:
            st.error(str(exc))
        return
    bar.empty()
    save_result(result, targets)
    st.session_state[FLASH] = _finished_message(result)
    st.rerun()


def _finished_message(result: ClassificationResult) -> tuple[str, str]:
    if result.failed_ids:
        return (
            "warning",
            f"{len(result.failed_ids)} canciones no se pudieron clasificar. Pulsa de nuevo "
            "«Clasificar» para reintentarlo solo con ellas.",
        )
    placed = sum(bool(names) for names in result.assignments.values())
    return (
        "success",
        f"¡Clasificación terminada! {placed} de {len(result.assignments)} canciones tienen "
        "al menos una playlist. Ya puedes revisarla.",
    )
