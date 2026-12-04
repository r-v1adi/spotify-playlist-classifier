import os
from types import SimpleNamespace

import httpx2
import openai
import pytest
from google.genai import errors as genai_errors
from pydantic import BaseModel

from spotify_sorter.ai.base import AIError
from spotify_sorter.ai.providers import GeminiProvider, OpenAIProvider, create_provider
from spotify_sorter.config import (
    AI_PROVIDERS,
    AISettings,
    custom_models,
    delete_ai_key,
    forget_model,
    load_ai_settings,
    model_options,
    save_ai_settings,
    saved_ai_keys,
    set_active_ai,
)


class Answer(BaseModel):
    value: int


def gemini_with(behaviour):
    models = SimpleNamespace(generate_content=behaviour)
    return GeminiProvider("key", "gemini-test", client=SimpleNamespace(models=models))


def openai_with(behaviour):
    responses = SimpleNamespace(parse=behaviour)
    return OpenAIProvider("key", "gpt-test", client=SimpleNamespace(responses=responses))


def test_gemini_returns_parsed_model_and_sends_schema():
    seen = {}

    def generate_content(model, contents, config):
        seen.update(model=model, config=config)
        return SimpleNamespace(parsed=Answer(value=1), text='{"value":1}')

    assert gemini_with(generate_content).generate("sys", "hi", Answer) == Answer(value=1)
    assert seen["model"] == "gemini-test"
    assert seen["config"].response_schema is Answer
    assert seen["config"].system_instruction == "sys"


def test_gemini_falls_back_to_text_and_flags_bad_json():
    ok = gemini_with(lambda **_: SimpleNamespace(parsed=None, text='{"value":2}'))
    assert ok.generate("s", "p", Answer).value == 2
    bad = gemini_with(lambda **_: SimpleNamespace(parsed=None, text="oops"))
    with pytest.raises(AIError) as exc:
        bad.generate("s", "p", Answer)
    assert exc.value.retryable


@pytest.mark.parametrize(
    ("code", "retryable"), [(401, False), (404, False), (429, True), (503, True)]
)
def test_gemini_status_errors(code, retryable):
    def fail(**_):
        raise genai_errors.APIError(code, {"error": {"message": "x", "status": "X"}})

    with pytest.raises(AIError) as exc:
        gemini_with(fail).generate("s", "p", Answer)
    assert exc.value.retryable is retryable


def test_gemini_network_error_is_retryable():
    def fail(**_):
        raise httpx2.ConnectError("down")

    with pytest.raises(AIError) as exc:
        gemini_with(fail).generate("s", "p", Answer)
    assert exc.value.retryable


def test_openai_uses_responses_parse():
    seen = {}

    def parse(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(output_parsed=Answer(value=3))

    assert openai_with(parse).generate("sys", "hi", Answer).value == 3
    assert seen == {
        "model": "gpt-test",
        "instructions": "sys",
        "input": "hi",
        "text_format": Answer,
    }


def test_openai_errors():
    request = httpx2.Request("POST", "https://api.openai.com/v1/responses")

    def auth_fail(**_):
        raise openai.AuthenticationError(
            "no", response=httpx2.Response(401, request=request), body=None
        )

    def network_fail(**_):
        raise openai.APIConnectionError(request=request)

    with pytest.raises(AIError) as exc:
        openai_with(auth_fail).generate("s", "p", Answer)
    assert not exc.value.retryable and "API Key" in str(exc.value)
    with pytest.raises(AIError) as exc:
        openai_with(network_fail).generate("s", "p", Answer)
    assert exc.value.retryable
    with pytest.raises(AIError):
        openai_with(lambda **_: SimpleNamespace(output_parsed=None)).generate("s", "p", Answer)


AI_ENV = (
    "AI_PROVIDER",
    "AI_MODEL",
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "GROQ_API_KEY",
    "OPENROUTER_API_KEY",
    "GEMINI_CUSTOM_MODELS",
    "GROQ_CUSTOM_MODELS",
)


@pytest.fixture
def clean_ai_env(monkeypatch):
    for key in AI_ENV:
        monkeypatch.delenv(key, raising=False)
    yield
    for key in AI_ENV:
        os.environ.pop(key, None)


def test_load_ai_settings(tmp_path, clean_ai_env, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("")
    assert load_ai_settings(env) is None
    env.write_text("AI_PROVIDER=openai\nGEMINI_API_KEY=g\n")
    fallback = load_ai_settings(env)  # OpenAI chosen but only a Gemini key stored
    assert (fallback.provider, fallback.model) == ("gemini", "gemini-3.5-flash-lite")

    env.write_text("AI_PROVIDER=openai\nOPENAI_API_KEY=sk-test\n")
    settings = load_ai_settings(env)
    assert (settings.provider, settings.model) == ("openai", "gpt-5-mini")
    assert "sk-test" not in repr(settings)

    monkeypatch.setenv("AI_MODEL", "custom")
    assert load_ai_settings(env).model == "custom"


def test_create_provider_picks_class():
    settings = AISettings(provider="gemini", api_key="k", model="m")
    assert isinstance(create_provider(settings), GeminiProvider)
    settings = AISettings(provider="openai", api_key="k", model="m")
    assert isinstance(create_provider(settings), OpenAIProvider)


def test_several_keys_are_kept(tmp_path, clean_ai_env):
    env = tmp_path / ".env"
    save_ai_settings(AISettings(provider="gemini", api_key="g-key", model="gemini-3.8-flash"), env)
    save_ai_settings(
        AISettings(provider="groq", api_key="gsk-key", model="openai/gpt-oss-20b"), env
    )
    assert set(saved_ai_keys(env)) == {"gemini", "groq"}
    active = load_ai_settings(env)
    assert (active.provider, active.model) == ("groq", "openai/gpt-oss-20b")

    set_active_ai("gemini", "gemini-4-hydrogen", env)
    active = load_ai_settings(env)
    assert (active.provider, active.model) == ("gemini", "gemini-4-hydrogen")
    assert active.api_key.get_secret_value() == "g-key"

    delete_ai_key("gemini", env)  # the active one: switch to the remaining key
    assert set(saved_ai_keys(env)) == {"groq"}
    assert "GEMINI_API_KEY" not in env.read_text()
    assert load_ai_settings(env).provider == "groq"
    delete_ai_key("groq", env)
    assert load_ai_settings(env) is None


def test_compatible_provider_uses_chat_completions():
    seen = {}

    def parse(**kwargs):
        seen.update(kwargs)
        message = SimpleNamespace(parsed=Answer(value=4))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse)))
    provider = OpenAIProvider(
        "key", "llama", client=client, base_url="https://example.test/v1", name="Groq"
    )
    assert provider.generate("sys", "hi", Answer).value == 4
    assert seen["response_format"] is Answer
    assert seen["messages"][0] == {"role": "system", "content": "sys"}

    empty = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(parse=lambda **_: SimpleNamespace(choices=[]))
        )
    )
    with pytest.raises(AIError, match="Groq"):
        OpenAIProvider("k", "m", client=empty, base_url="https://x", name="Groq").generate(
            "s", "p", Answer
        )


@pytest.mark.parametrize(
    ("provider", "url"),
    [("groq", "api.groq.com"), ("openrouter", "openrouter.ai")],
)
def test_create_provider_for_compatible_services(provider, url):
    built = create_provider(AISettings(provider=provider, api_key="k", model="m"))
    assert isinstance(built, OpenAIProvider)
    assert url in str(built._client.base_url)


def test_typed_models_are_remembered_per_provider(tmp_path, clean_ai_env):
    env = tmp_path / ".env"
    save_ai_settings(AISettings(provider="gemini", api_key="g", model="gemini-exp-1"), env)
    set_active_ai("gemini", "gemini-3.8-flash", env)  # a preset: not added again
    set_active_ai("gemini", "gemini-exp-2", env)
    set_active_ai("gemini", "gemini-exp-1", env)  # already remembered: no duplicate
    assert custom_models("gemini", env) == ["gemini-exp-1", "gemini-exp-2"]
    assert model_options("gemini", env)[-2:] == ["gemini-exp-1", "gemini-exp-2"]
    assert model_options("groq", env) == list(AI_PROVIDERS["groq"].models)

    forget_model("gemini", "gemini-exp-1", env)  # the active one: back to the default
    assert custom_models("gemini", env) == ["gemini-exp-2"]
    assert load_ai_settings(env).model == "gemini-3.5-flash-lite"
    forget_model("gemini", "gemini-exp-2", env)
    assert "GEMINI_CUSTOM_MODELS" not in env.read_text()
