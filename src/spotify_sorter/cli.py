"""``spotify-sorter`` command: launches the Streamlit app on this computer only.

If the app is already running (e.g. the launcher was double-clicked twice), the
browser is opened on it instead of starting a second copy.
"""

from __future__ import annotations

import sys
import urllib.request
import webbrowser
from pathlib import Path

HOST = "127.0.0.1"
PORT = 8501
APP_URL = f"http://{HOST}:{PORT}"


def already_running(url: str = APP_URL, timeout: float = 1.0) -> bool:
    """True if a Streamlit server answers its health check at ``url``."""
    try:
        with urllib.request.urlopen(f"{url}/_stcore/health", timeout=timeout) as response:
            return response.status == 200 and response.read().strip() == b"ok"
    except OSError:
        return False


def main() -> None:
    if already_running():
        print(f"La app ya está abierta. Abriendo {APP_URL} en tu navegador…")
        webbrowser.open(APP_URL)
        return

    from streamlit.web import cli as streamlit_cli

    app = Path(__file__).resolve().parent / "ui" / "app.py"
    sys.argv = [
        "streamlit",
        "run",
        str(app),
        # Only reachable from this computer: the app handles API keys and tokens.
        f"--server.address={HOST}",
        f"--server.port={PORT}",
        "--browser.gatherUsageStats=false",
        "--server.showEmailPrompt=false",  # never block a first run waiting for input
        "--server.headless=false",
    ]
    sys.exit(streamlit_cli.main())


if __name__ == "__main__":
    main()
