from types import SimpleNamespace

import httpx2
import openai
import pytest
from google.genai import errors as genai_errors
from pydantic import BaseModel

from spotify_sorter.ai.base import AIError
from spotify_sorter.ai.providers import GeminiProvider, OpenAIProvider, create_provider
from spotify_sorter.config import AISettings, load_ai_settings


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


def test_load_ai_settings(tmp_path, monkeypatch):
    for key in ("AI_PROVIDER", "GEMINI_API_KEY", "OPENAI_API_KEY", "AI_MODEL"):
        monkeypatch.delenv(key, raising=False)
    env = tmp_path / ".env"
    env.write_text("AI_PROVIDER=openai\nGEMINI_API_KEY=g\n")
    assert load_ai_settings(env) is None  # OpenAI chosen but no OpenAI key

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
