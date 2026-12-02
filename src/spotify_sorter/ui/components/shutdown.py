"""The "exit" button: stops the local server, so nobody needs Ctrl+C in the terminal."""

from __future__ import annotations

import os
import signal
import sys
import threading

import streamlit as st

CLOSING = "app_closing"
STOP_DELAY = 1.5
"""Seconds before stopping, so the goodbye message reaches the browser first."""


def exit_button() -> None:
    """Sidebar control that asks for confirmation and then closes the app."""
    with st.sidebar.popover("⏻ Salir y cerrar la app", width="stretch"):
        st.write("¿Cerrar la app? Tus datos y tu configuración quedan guardados.")
        if st.button("Sí, cerrar", type="primary", key="confirm_exit"):
            st.session_state[CLOSING] = True
            st.rerun()


def goodbye_if_closing() -> bool:
    """Show the goodbye page and stop the server if the user chose to exit."""
    if not st.session_state.get(CLOSING):
        return False
    st.title("👋 La app se ha cerrado")
    st.success(
        "Ya puedes cerrar esta pestaña del navegador. Para volver a usarla, haz doble clic "
        "en «iniciar» dentro de la carpeta del programa."
    )
    st.caption(
        "Si el navegador muestra un aviso de conexión, es normal: la app ya no está abierta."
    )
    threading.Timer(STOP_DELAY, stop_server).start()
    return True


def stop_server() -> None:
    """End this process: gracefully on Mac/Linux, at once on Windows (exit code 0)."""
    if sys.platform != "win32":
        os.kill(os.getpid(), signal.SIGTERM)  # Streamlit shuts down cleanly on SIGTERM
        threading.Timer(5.0, os._exit, args=(0,)).start()  # fallback if it hangs
    else:
        os._exit(0)
