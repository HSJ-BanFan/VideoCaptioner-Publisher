from argparse import Namespace
from types import SimpleNamespace

import pytest

from videocaptioner.cli.main import _load_config
from videocaptioner.core.llm import client


def test_configured_timeout_keeps_default_and_honors_environment(monkeypatch):
    monkeypatch.delenv("VIDEOCAPTIONER_LLM_TIMEOUT", raising=False)
    monkeypatch.setattr(client, "_configured_timeout_s", 90.0, raising=False)
    assert client._default_request_timeout() == 90.0
    client.configure_llm_timeout(180)
    assert client._default_request_timeout() == 180.0
    monkeypatch.setenv("VIDEOCAPTIONER_LLM_TIMEOUT", "120")
    assert client._default_request_timeout() == 120.0


@pytest.mark.parametrize("limit", [2.5, 0.2])
def test_explicit_request_timeout_cannot_exceed_active_guard(monkeypatch, limit):
    captured = []
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kwargs: captured.append(kwargs) or SimpleNamespace(choices=[])
    )))
    monkeypatch.setattr(client, "get_llm_client", lambda: sdk)
    monkeypatch.setattr(client, "log_llm_response", lambda *a, **kw: None)
    with client.llm_http_attempt_guard(lambda: limit):
        client._call_llm_api([], "unchanged/model", timeout=180)
    assert captured[0]["timeout"] == limit
    assert captured[0]["model"] == "unchanged/model"


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_invalid_configured_timeout_is_rejected(timeout):
    with pytest.raises(ValueError):
        client.configure_llm_timeout(timeout)


def test_toml_timeout_reaches_the_client(monkeypatch, tmp_path):
    monkeypatch.delenv("VIDEOCAPTIONER_LLM_TIMEOUT", raising=False)
    monkeypatch.setattr(client, "_configured_timeout_s", 90.0)
    config = tmp_path / "config.toml"
    config.write_text("[llm]\ntimeout = 150.0\n", encoding="utf-8")
    _load_config(Namespace(command="subtitle", config=str(config)))
    assert client._default_request_timeout() == 150.0
