"""Exit button and launcher helpers."""

import threading

from streamlit.testing.v1 import AppTest

from spotify_sorter import cli
from spotify_sorter.ui.components import shutdown


def test_exit_button_shows_goodbye_and_stops(app_home, monkeypatch):
    stopped = threading.Event()
    monkeypatch.setattr(shutdown, "stop_server", stopped.set)
    monkeypatch.setattr(shutdown, "STOP_DELAY", 0.01)

    at = AppTest.from_file("../src/spotify_sorter/ui/app.py", default_timeout=30).run()
    assert not at.exception and not stopped.is_set()
    at.button(key="confirm_exit").click().run()
    assert not at.exception
    assert at.title[0].value == "👋 La app se ha cerrado"
    assert stopped.wait(5)


def test_already_running_is_false_when_nothing_listens():
    assert not cli.already_running("http://127.0.0.1:9", timeout=0.2)


def test_second_launch_only_opens_browser(monkeypatch):
    opened = []
    monkeypatch.setattr(cli, "already_running", lambda: True)
    monkeypatch.setattr(cli.webbrowser, "open", opened.append)
    cli.main()  # must return instead of starting another server
    assert opened == [cli.APP_URL]
