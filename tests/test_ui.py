"""UI smoke tests with Streamlit's AppTest (no network: Spotify and AI are faked)."""

import json
import os

import pytest
from fake_encoder import FakeEncoder
from fake_spotify import FakeSpotify, make_track
from streamlit.testing.v1 import AppTest

from spotify_sorter import config
from spotify_sorter.ai.base import AIProvider
from spotify_sorter.ai.classifier import ClassificationCache, save_targets
from spotify_sorter.auth.spotify_auth import SpotifyUser
from spotify_sorter.classifiers.base import ClassificationResult, TargetPlaylist, load_result
from spotify_sorter.classifiers.base import save_result as store_result
from spotify_sorter.classifiers.presets import PRESETS
from spotify_sorter.spotify.models import Library, Track
from spotify_sorter.ui import state
from spotify_sorter.ui.components.review_table import (
    INCLUDE,
    PLAYLISTS,
    build_review_frame,
    plans_from_frame,
)

CHILL = TargetPlaylist(name="Chill", description="Calm songs")
GYM = TargetPlaylist(name="Gym", description="Energy")


def tracks(n=4):
    return [
        Track.from_spotify(make_track(f"t{i}x", f"Song {i}", f"Art{i}"), "liked") for i in range(n)
    ]


def test_review_frame_and_plans():
    lib = tracks(3)
    result = ClassificationResult(
        assignments={lib[0].id: ["Chill", "Gym"], lib[1].id: [], lib[2].id: ["Gym"]}
    )
    df = build_review_frame(lib, result)
    assert list(df[INCLUDE]) == [True, True, False]  # assigned first, then unassigned
    plans = {p.name: p.track_uris for p in plans_from_frame(df, [CHILL, GYM])}
    assert plans == {"Chill": [lib[0].uri], "Gym": [lib[0].uri, lib[2].uri]}

    df.loc[lib[0].uri, INCLUDE] = False  # user unticks a song
    df.at[lib[1].uri, PLAYLISTS] = ["Chill"]  # and reassigns another
    df.loc[lib[1].uri, INCLUDE] = True
    plans = {p.name: p.track_uris for p in plans_from_frame(df, [CHILL, GYM])}
    assert plans == {"Chill": [lib[1].uri], "Gym": [lib[2].uri]}


def _run(page: str, session: dict | None = None) -> AppTest:
    def script(page_name):
        import streamlit as st

        from spotify_sorter.ui.components import (
            library_sync,
            playlist_builder,
            playlist_compare,
            review_table,
            setup_wizard,
        )

        st.session_state.setdefault("pages", {})
        {
            "setup": setup_wizard,
            "library": library_sync,
            "classify": playlist_builder,
            "review": review_table,
            "compare": playlist_compare,
        }[page_name].render()

    at = AppTest.from_function(script, kwargs={"page_name": page}, default_timeout=10)
    for key, value in (session or {}).items():
        at.session_state[key] = value
    return at.run()


@pytest.fixture
def configured(app_home, monkeypatch):
    """A fully configured home: credentials, AI key, library, targets, cache and result."""
    config.write_env(
        {
            "SPOTIPY_CLIENT_ID": "id",
            "SPOTIPY_CLIENT_SECRET": "secret",
            "AI_PROVIDER": "gemini",
            "GEMINI_API_KEY": "key",
        }
    )
    lib = tracks()
    Library(user_id="me", tracks=lib).save(config.LIBRARY_PATH)
    save_targets([CHILL, GYM])
    cache = ClassificationCache()
    for i, t in enumerate(lib):
        cache.set(t.id, CHILL, i % 2 == 0)
        cache.set(t.id, GYM, i == 1)
    cache.save()
    store_result(
        ClassificationResult(
            assignments={t.id: [p.name for p in (CHILL, GYM) if cache.get(t.id, p)] for t in lib},
            method="llm",
        ),
        [CHILL, GYM],
    )
    sp = FakeSpotify([])
    monkeypatch.setattr(state, "get_spotify", lambda: (sp, SpotifyUser(id="me", display_name="Yo")))
    yield sp
    for key in ("SPOTIPY_CLIENT_ID", "SPOTIPY_CLIENT_SECRET", "AI_PROVIDER", "GEMINI_API_KEY"):
        monkeypatch.delenv(key, raising=False)


def test_setup_lists_every_stored_ai_key(configured):
    config.write_env({"OPENROUTER_API_KEY": "sk-or-123456789"})
    at = _run("setup")
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Google Gemini" in text and "en uso" in text and "OpenRouter" in text
    assert "gemini-3.5-flash-lite" in at.selectbox[1].options
    os.environ.pop("OPENROUTER_API_KEY", None)


def test_setup_page_guides_a_new_user(app_home, monkeypatch):
    monkeypatch.setattr(state, "get_spotify", lambda: None)
    at = _run("setup")
    assert not at.exception
    assert "Paso 1" in at.title[0].value
    assert any(c.value == "http://127.0.0.1:8888/callback" for c in at.code)
    assert [m.value for m in at.metric] == ["⬜ Pendiente", "⬜ No", "➖ Opcional"]


def test_setup_is_complete_without_ai_key(app_home, monkeypatch):
    config.write_env({"SPOTIPY_CLIENT_ID": "id", "SPOTIPY_CLIENT_SECRET": "secret"})
    sp = FakeSpotify([])
    monkeypatch.setattr(state, "get_spotify", lambda: (sp, SpotifyUser(id="me", display_name="Yo")))
    at = _run("setup")
    assert any("Todo listo" in s.value for s in at.success)


def test_setup_rejects_empty_credentials(app_home, monkeypatch):
    monkeypatch.setattr(state, "get_spotify", lambda: None)
    at = _run("setup")
    at.text_input[0].set_value("")
    at.get("form_submit_button")[0].click().run()
    assert any("Client ID" in e.value for e in at.error)


def test_pages_render_when_configured(configured):
    for page in ("library", "classify", "review"):
        at = _run(page)
        assert not at.exception, (page, at.exception)


def test_classify_page_cloud_mode_reports_everything_cached(configured):
    at = _run("classify", {"classifier_mode": "llm"})
    assert not at.exception
    assert any("0** por clasificar" in m.value for m in at.markdown)


@pytest.fixture
def local_only(app_home, monkeypatch):
    """Spotify connected and a library downloaded, but no AI key and no saved playlists."""
    config.write_env({"SPOTIPY_CLIENT_ID": "id", "SPOTIPY_CLIENT_SECRET": "secret"})
    lib = tracks()
    lib[0].genres = ["reggaeton"]
    lib[1].genres = ["lo-fi beats"]
    Library(user_id="me", tracks=lib).save(config.LIBRARY_PATH)
    sp = FakeSpotify([])
    monkeypatch.setattr(state, "get_spotify", lambda: (sp, SpotifyUser(id="me", display_name="Yo")))
    encoder = FakeEncoder()
    monkeypatch.setattr(state, "get_encoder", lambda: encoder)
    return lib, encoder


def test_local_mode_is_default_and_starts_with_presets(local_only):
    at = _run("classify")
    assert not at.exception
    assert at.radio[0].value == "embeddings"
    assert list(at.dataframe[0].value["Nombre"]) == [p.name for p in PRESETS]
    suggest = next(b for b in at.button if "Sugerir" in b.label)
    assert suggest.disabled  # needs a cloud AI key


@pytest.mark.parametrize("mode", ["rules", "embeddings"])
def test_local_classification_then_review(local_only, mode):
    lib, encoder = local_only
    at = _run("classify", {"classifier_mode": mode})
    next(b for b in at.button if "Clasificar" in b.label).click().run()
    assert not at.exception
    assert any("Clasificación terminada" in s.value for s in at.success)
    result = load_result(list(PRESETS))
    assert result is not None and result.method == mode
    assert "Fiesta / Urbano" in result.assignments[lib[0].id]
    if mode == "embeddings":
        assert encoder.loaded

    review = _run("review")
    assert not review.exception
    assert any("Simular" in b.label for b in review.button)


def test_review_dry_run_writes_nothing(configured):
    at = _run("review")
    assert not at.exception
    simulate = next(b for b in at.button if "Simular" in b.label)
    simulate.click().run()
    assert not at.exception
    assert configured.writes == []
    assert any("Simulación" in i.value for i in at.info)
    apply = next(b for b in at.button if "Aplicar" in b.label)
    assert apply.disabled  # needs the confirmation checkbox


def test_review_apply_after_confirmation(configured):
    at = _run("review")
    next(c for c in at.checkbox if "Entiendo" in c.label).check().run()
    next(b for b in at.button if "Aplicar" in b.label).click().run()
    assert not at.exception
    created = [w[1] for w in configured.writes if w[0] == "create"]
    assert created == ["Chill", "Gym"]
    assert any("Hecho" in s.value for s in at.success)


@pytest.fixture
def two_playlists(app_home, monkeypatch):
    """Spotify with two playlists: B lacks one of A's songs."""
    a, b, c = (make_track(f"c{i}x", f"Song {i}", f"Art{i}") for i in range(3))
    sp = FakeSpotify(
        [a],
        playlists={
            "pA": {"name": "Lista A", "items": [a, b, c]},
            "pB": {"name": "Lista B", "items": [a]},
        },
    )
    monkeypatch.setattr(state, "get_spotify", lambda: (sp, SpotifyUser(id="me", display_name="Yo")))
    return sp


def _compare(at: AppTest) -> AppTest:
    at.selectbox(key="compare_left").set_value("pA")
    at.selectbox(key="compare_right").set_value("pB").run()
    next(b for b in at.button if "Comparar" in b.label).click().run()
    assert not at.exception
    return at


def test_compare_keeps_the_open_tab_on_confirm_and_simulate(two_playlists):
    at = _compare(_run("compare"))
    tab_a = next(t.label for t in at.tabs if t.label.startswith("Solo en A"))
    at.session_state["compare_tab"] = tab_a
    at.run()
    next(c for c in at.checkbox if "Entiendo" in c.label).check().run()
    assert at.session_state["compare_tab"] == tab_a
    next(b for b in at.button if "Simular" in b.label).click().run()
    assert not at.exception
    assert at.session_state["compare_tab"] == tab_a
    assert any("Simulación" in i.value for i in at.info)
    assert two_playlists.writes == []


def test_compare_forgets_deleted_playlists(two_playlists):
    at = _compare(_run("compare"))
    assert at.session_state["compare_report"] is not None
    del two_playlists.playlists["pB"]  # deleted in Spotify
    next(b for b in at.button if "Actualizar" in b.label).click().run()
    assert not at.exception
    assert not any("Lista B" in o for o in at.selectbox(key="compare_left").options)
    assert "compare_report" not in at.session_state
    assert any("ya no está" in i.value for i in at.info)


def test_cloud_mode_has_provider_and_model_pickers(configured):
    config.write_env({"GROQ_API_KEY": "gsk"})
    at = _run("classify", {"classifier_mode": "llm"})
    assert not at.exception
    provider = at.selectbox(key="ai_provider_choice")
    model = at.selectbox(key="ai_model_choice")
    assert provider.value == "gemini" and set(provider.options) >= {"Google Gemini", "Groq"}
    assert "gemini-4-hydrogen" in model.options

    model.set_value("gemini-3.8-flash").run()
    assert config.load_ai_settings().model == "gemini-3.8-flash"
    config.set_active_ai("gemini", "my-tuned-gemini")  # as if typed (AppTest can't type)
    at.run()
    assert at.selectbox(key="ai_model_choice").value == "my-tuned-gemini"
    at.selectbox(key="ai_model_choice").set_value("gemini-3.8-flash").run()
    assert "my-tuned-gemini" in at.selectbox(key="ai_model_choice").options  # kept
    at.selectbox(key="ai_provider_choice").set_value("groq").run()
    assert not at.exception
    active = config.load_ai_settings()
    assert (active.provider, active.model) == ("groq", "openai/gpt-oss-120b")
    assert at.selectbox(key="ai_model_choice").value == "openai/gpt-oss-120b"
    for key in ("GROQ_API_KEY", "AI_MODEL", "GEMINI_CUSTOM_MODELS"):
        os.environ.pop(key, None)


def test_classify_only_unassigned_songs(configured, monkeypatch):
    from spotify_sorter.classifiers import llm_cloud

    sent = []

    class Everything(AIProvider):
        name, model = "Fake", "fake"

        def generate(self, system, prompt, schema):
            songs = json.loads(prompt.split("SONGS:\n")[1])
            sent.append([s["title"] for s in songs])
            answer = [{"i": s["i"], "playlists": ["Gym"]} for s in songs]
            return schema.model_validate({"assignments": answer})

    monkeypatch.setattr(llm_cloud, "create_provider", lambda settings: Everything())
    at = _run("classify", {"classifier_mode": "llm"})
    button = next(b for b in at.button if "sin asignar" in b.label)
    assert "1 sin asignar" in button.label and not button.disabled
    button.click().run()
    assert not at.exception
    assert sent == [["Song 3"]]  # only the song with no playlist
    lib = tracks()
    result = load_result([CHILL, GYM])
    assert result.assignments[lib[3].id] == ["Gym"]
    assert result.assignments[lib[0].id] == ["Chill"]  # untouched


def test_classify_only_the_chosen_playlists_keeps_the_rest(local_only):
    lib, _ = local_only
    reggaeton = TargetPlaylist(name="Perreo", description="Reggaetón y música urbana")
    lofi = TargetPlaylist(name="Estudio", description="Lo-fi tranquilo para estudiar")
    save_targets([reggaeton])
    at = _run("classify", {"classifier_mode": "rules"})
    next(b for b in at.button if "Clasificar en" in b.label).click().run()
    first = load_result([reggaeton])
    assert first.assignments[lib[0].id] == ["Perreo"]

    # Pretend the user hand-tuned the stored result, then adds a new playlist.
    first.assignments[lib[2].id] = ["Perreo"]
    store_result(first, [reggaeton])
    save_targets([reggaeton, lofi])
    at = _run("classify", {"classifier_mode": "rules"})
    selection = at.multiselect[0]
    assert selection.value == ["Estudio"]  # only the new one is preselected
    assert any("Sin clasificar" in c.value for c in at.caption)
    next(b for b in at.button if "Clasificar en 1 playlist" in b.label).click().run()
    assert not at.exception
    assert any("no se ha tocado" in s.value for s in at.success)

    result = load_result([reggaeton, lofi])
    assert result.assignments[lib[2].id] == ["Perreo"]  # kept, not recomputed
    assert "Estudio" in result.assignments[lib[1].id]
    assert result.updated == [lofi.fingerprint]

    review = _run("review")
    assert not review.exception
    assert review.multiselect[0].value == ["Estudio"]  # upload only the new one


@pytest.mark.parametrize("also_targets", [False, True])
def test_start_from_scratch(configured, also_targets):
    at = _run("classify", {"classifier_mode": "llm"})
    next(b for b in at.button if "Empezar de cero" in b.label).click().run()
    if also_targets:
        next(c for c in at.checkbox if "recomendadas" in c.label).check().run()
    next(b for b in at.button if b.label == "Sí, borrar").click().run()
    assert not at.exception
    assert not config.RESULT_PATH.exists() and not config.CLASSIFICATION_CACHE_PATH.exists()
    assert config.LIBRARY_PATH.exists()  # the library is kept
    assert any("Clasificación borrada" in s.value for s in at.success)
    assert not any("Empezar de cero" in b.label for b in at.button)
    expected = [p.name for p in PRESETS] if also_targets else ["Chill", "Gym"]
    assert list(at.dataframe[0].value["Nombre"]) == expected
