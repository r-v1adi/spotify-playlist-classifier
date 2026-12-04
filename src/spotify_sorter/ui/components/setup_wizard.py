"""Step-by-step guide to create a Spotify Dashboard app and (optionally) an AI API key."""

from __future__ import annotations

import webbrowser

import streamlit as st
from pydantic import SecretStr, ValidationError

from spotify_sorter.ai.base import AIError
from spotify_sorter.ai.providers import create_provider, verify_provider
from spotify_sorter.auth.spotify_auth import (
    DEFAULT_REDIRECT_URI,
    SpotifyAuthError,
    SpotifyCredentials,
    build_auth_manager,
    get_spotify_client,
    load_credentials,
    login_with_browser,
    logout,
    save_credentials,
    validate_app_credentials,
    verify_connection,
)
from spotify_sorter.config import (
    AI_PROVIDERS,
    DEFAULT_AI_MODELS,
    AISettings,
    custom_models,
    delete_ai_key,
    forget_model,
    model_options,
    save_ai_settings,
    saved_ai_keys,
)
from spotify_sorter.ui import state

DASHBOARD_URL = "https://developer.spotify.com/dashboard"

AI_GUIDES = {
    "gemini": {
        "label": "Google Gemini (recomendado: tiene uso gratuito)",
        "url": "https://aistudio.google.com/apikey",
        "steps": [
            "Entra en **Google AI Studio** con tu cuenta de Google.",
            "Pulsa **Create API key** (Crear clave de API).",
            "Copia la clave que aparece (empieza por `AIza…`) y pégala aquí abajo.",
        ],
    },
    "openai": {
        "label": "OpenAI (de pago: necesitas saldo en tu cuenta)",
        "url": "https://platform.openai.com/api-keys",
        "steps": [
            "Entra en **platform.openai.com** e inicia sesión.",
            "Pulsa **Create new secret key**, ponle un nombre y créala.",
            "Copia la clave (empieza por `sk-…`) y pégala aquí abajo. Solo se muestra una vez.",
        ],
    },
    "groq": {
        "label": "Groq (muy rápido, con uso gratuito limitado)",
        "url": "https://console.groq.com/keys",
        "steps": [
            "Entra en **console.groq.com** e inicia sesión.",
            "Ve a **API Keys** y pulsa **Create API Key**.",
            "Copia la clave (empieza por `gsk_…`) y pégala aquí abajo. Solo se muestra una vez.",
        ],
    },
    "openrouter": {
        "label": "OpenRouter (muchos modelos con una sola clave)",
        "url": "https://openrouter.ai/settings/keys",
        "steps": [
            "Entra en **openrouter.ai** e inicia sesión.",
            "Ve a **Keys** y pulsa **Create API Key**.",
            "Copia la clave (empieza por `sk-or-…`) y pégala aquí abajo. "
            "La mayoría de modelos necesitan saldo en tu cuenta.",
        ],
    },
}


def _mask(secret: str) -> str:
    return f"••••{secret[-4:]}" if len(secret) > 8 else "••••"


def render() -> None:
    st.title("Paso 1 · Configuración")
    st.write(
        "Solo necesitas dos cosas: una **app de Spotify** tuya (es gratis y tarda 3 minutos) "
        "y **conectar tu cuenta**. La clasificación funciona en tu ordenador sin ninguna "
        "clave; la IA en la nube es opcional. Todo se guarda solo en tu ordenador."
    )

    credentials = load_credentials()
    connected = state.get_spotify()
    ai_settings = state.get_ai_settings()

    c1, c2, c3 = st.columns(3)
    c1.metric("App de Spotify", "✅ Lista" if credentials else "⬜ Pendiente")
    c2.metric("Cuenta conectada", "✅ Sí" if connected else "⬜ No")
    c3.metric("IA en la nube", "✅ Lista" if ai_settings else "➖ Opcional")

    _spotify_app_section(credentials)
    _spotify_login_section(credentials, connected)
    _ai_section(ai_settings)

    if credentials and connected:
        st.success("¡Todo listo! Ya puedes descargar tu biblioteca.")
        if st.button("Ir al Paso 2 →", type="primary"):
            state.go_to("library")


# ── 1. Spotify Developer app ────────────────────────────────


def _spotify_app_section(credentials: SpotifyCredentials | None) -> None:
    with st.expander("**1. Crea tu app de Spotify**", expanded=credentials is None):
        st.warning(
            "Spotify exige que la cuenta que crea la app tenga **Spotify Premium** "
            "(norma de febrero de 2026). Si no lo tienes, pide a alguien con Premium que "
            "cree la app y te añada como usuario (ver el punto 7).",
            icon="⚠️",
        )
        st.markdown("1. Abre el panel de desarrolladores de Spotify e inicia sesión:")
        st.link_button("Abrir developer.spotify.com/dashboard ↗", DASHBOARD_URL)
        st.markdown(
            "2. Si es tu primera vez, acepta los términos de desarrollador.\n"
            "3. Pulsa **Create app**.\n"
            "4. Rellena **App name** (por ejemplo *Mi organizador*) y **App description** "
            "(cualquier texto).\n"
            "5. En **Redirect URIs** pega esta dirección **exacta** y pulsa **Add**. "
            "Usa el botón de copiar de la derecha:"
        )
        st.code(DEFAULT_REDIRECT_URI, language=None)
        st.caption(
            "Ojo: tiene que ser `127.0.0.1`, no `localhost`. Spotify ya no acepta `localhost`."
        )
        st.markdown(
            "6. En *Which API/SDKs are you planning to use?* marca **Web API**, acepta los "
            "términos y pulsa **Save**.\n"
            "7. *(Solo si la app es de otra persona)* En **Settings → User Management** el "
            "dueño debe añadir tu nombre y el email de tu cuenta de Spotify.\n"
            "8. Dentro de tu app pulsa **Settings**. Copia el **Client ID** y, tras pulsar "
            "**View client secret**, copia también el **Client Secret**."
        )

        with st.form("spotify_app"):
            client_id = st.text_input(
                "Client ID",
                value=credentials.client_id if credentials else "",
                placeholder="32 letras y números",
            )
            secret_help = (
                f"Ya hay uno guardado ({_mask(credentials.client_secret.get_secret_value())}). "
                "Déjalo vacío para mantenerlo."
                if credentials
                else None
            )
            client_secret = st.text_input("Client Secret", type="password", help=secret_help)
            submitted = st.form_submit_button("Validar y guardar", type="primary")

        if submitted:
            secret = client_secret.strip() or (
                credentials.client_secret.get_secret_value() if credentials else ""
            )
            try:
                new = SpotifyCredentials(client_id=client_id, client_secret=SecretStr(secret))
            except ValidationError:
                st.error("Rellena el Client ID y el Client Secret.")
                return
            with st.spinner("Comprobando con Spotify…"):
                try:
                    validate_app_credentials(new)
                except SpotifyAuthError as exc:
                    st.error(str(exc))
                    return
            save_credentials(new)
            if credentials and credentials.client_id != new.client_id:
                logout()
                state.forget_spotify()
            st.toast("¡Credenciales correctas y guardadas!", icon="✅")
            st.rerun()


# ── 2. Spotify account login ────────────────────────────────


def _spotify_login_section(credentials: SpotifyCredentials | None, connected) -> None:
    with st.expander(
        "**2. Conecta tu cuenta de Spotify**", expanded=bool(credentials) and not connected
    ):
        if credentials is None:
            st.info("Primero completa el punto 1.")
            return
        if connected:
            _, user = connected
            st.success(f"Conectado como **{user.display_name}**.")
            if st.button("Cerrar sesión de Spotify"):
                logout()
                state.forget_spotify()
                st.rerun()
            return

        st.write(
            "Al pulsar el botón se abrirá Spotify para que autorices la app. Cuando aceptes, "
            "vuelve a esta pestaña."
        )
        if not st.button("Conectar con Spotify", type="primary"):
            return

        link_slot = st.empty()

        def show_link(url: str) -> None:
            link_slot.link_button("Si no se abrió solo, pulsa aquí para autorizar ↗", url)
            webbrowser.open(url)

        manager = build_auth_manager(credentials)
        with st.spinner("Esperando a que autorices en Spotify… (tienes 3 minutos)"):
            try:
                login_with_browser(manager, show_link)
                sp = get_spotify_client(manager)
                user = verify_connection(sp)
            except SpotifyAuthError as exc:
                link_slot.empty()
                st.error(str(exc))
                return
        state.set_spotify(sp, user)
        st.rerun()


# ── 3. AI provider ──────────────────────────────────────────


def _ai_section(current: AISettings | None) -> None:
    with st.expander("**3. (Opcional) IA en la nube: Gemini, OpenAI, Groq u OpenRouter**"):
        st.write(
            "No hace falta: la app clasifica tus canciones en tu ordenador. Si quieres la "
            "máxima precisión o que la IA te sugiera playlists, añade aquí una o varias "
            "claves; luego eliges cuál usar en el Paso 3. La IA en la nube solo recibe el "
            "título, artista, año y géneros de cada canción."
        )
        saved = saved_ai_keys()
        lines = []
        for name, key in saved.items():
            masked = _mask(key.get_secret_value())
            line = f"- **{AI_PROVIDERS[name].label}**: clave guardada ({masked})"
            if current and current.provider == name:
                line += f" · en uso con `{current.model}`"
            lines.append(line)
        if lines:
            st.markdown("\n".join(lines))

        names = list(AI_PROVIDERS)
        provider = st.selectbox(
            "Proveedor",
            names,
            index=names.index(current.provider) if current else 0,
            format_func=lambda p: AI_GUIDES[p]["label"],
            key="setup_ai_provider",
        )
        guide = AI_GUIDES[provider]
        st.link_button(f"Conseguir mi clave ↗ ({guide['url'].split('//')[1]})", guide["url"])
        st.markdown("\n".join(f"{i}. {step}" for i, step in enumerate(guide["steps"], 1)))

        stored = saved.get(provider)
        models = model_options(provider)
        if current and current.provider == provider and current.model not in models:
            models.insert(0, current.model)
        with st.form(f"ai_settings_{provider}"):
            key_help = (
                f"Ya hay una guardada ({_mask(stored.get_secret_value())}). "
                "Déjala vacía para mantenerla."
                if stored
                else None
            )
            api_key = st.text_input("API Key", type="password", help=key_help)
            model = st.selectbox(
                "Modelo",
                models,
                index=models.index(current.model)
                if current and current.provider == provider
                else 0,
                accept_new_options=True,
                help="Elige uno de la lista o escribe el nombre exacto de otro modelo: se "
                "guardará en la lista para la próxima vez.",
            )
            submitted = st.form_submit_button("Probar y guardar", type="primary")

        if added := custom_models(provider):
            st.caption("Modelos que has añadido tú (pulsa uno para quitarlo de la lista):")
            with st.container(horizontal=True):
                for name in added:
                    if st.button(
                        name, icon=":material/close:", key=f"forget_model_{provider}_{name}"
                    ):
                        forget_model(provider, name)
                        st.rerun()

        if stored and st.button(f"Borrar la clave de {AI_PROVIDERS[provider].label}"):
            delete_ai_key(provider)
            st.toast("Clave borrada de tu ordenador.", icon="🗑️")
            st.rerun()

        if not submitted:
            return
        key = api_key.strip() or (stored.get_secret_value() if stored else "")
        if not key:
            st.error("Pega tu API Key.")
            return
        settings = AISettings(
            provider=provider,
            api_key=SecretStr(key),
            model=(model or "").strip() or DEFAULT_AI_MODELS[provider],
        )
        with st.spinner("Probando la clave…"):
            try:
                verify_provider(create_provider(settings))
            except AIError as exc:
                st.error(str(exc))
                return
        save_ai_settings(settings)
        st.toast(
            f"¡{AI_PROVIDERS[provider].label} responde correctamente! Guardado y en uso.",
            icon="✅",
        )
        st.rerun()
