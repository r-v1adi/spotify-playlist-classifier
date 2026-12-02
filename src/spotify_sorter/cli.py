"""``spotify-sorter`` command: launches the Streamlit app on this computer only."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    from streamlit.web import cli as streamlit_cli

    app = Path(__file__).resolve().parent / "ui" / "app.py"
    sys.argv = [
        "streamlit",
        "run",
        str(app),
        # Only reachable from this computer: the app handles API keys and tokens.
        "--server.address=127.0.0.1",
        "--browser.gatherUsageStats=false",
        "--server.showEmailPrompt=false",  # never block a first run waiting for input
        "--server.headless=false",
    ]
    sys.exit(streamlit_cli.main())


if __name__ == "__main__":
    main()
