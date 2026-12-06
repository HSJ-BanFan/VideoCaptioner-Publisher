"""Offline temperature compatibility checks through the OpenAI HTTP adapter."""

import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from videocaptioner.core.llm import client as llm_client

MODEL = "anycodex/gpt-6.1-sol"
MESSAGES = [{"role": "user", "content": "Split this sentence."}]
UNSUPPORTED_TEMPERATURE = (
    "anycodex: upstream retries failed: Unsupported parameter: "
    "'temperature' is not supported with this model."
)
SUCCESS = {
    "id": "chatcmpl-offline",
    "object": "chat.completion",
    "created": 0,
    "model": MODEL,
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}
    ],
}


def _error(message):
    return {"error": {"message": message, "type": "api_error", "param": None, "code": None}}


@pytest.fixture
def gateway(monkeypatch):
    replies = []
    requests = []
    waits = []

    def respond(request):
        requests.append(json.loads(request.content))
        status, body = replies.pop(0)
        return httpx.Response(status, json=body)

    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.invalid/v1")
    monkeypatch.setenv("VIDEOCAPTIONER_LLM_TIMEOUT", "90")
    monkeypatch.setenv("VIDEOCAPTIONER_LLM_RATE_LIMIT_ATTEMPTS", "3")
    monkeypatch.setattr(llm_client, "_temperature_unsupported", set())
    monkeypatch.setattr(llm_client, "get_llm_cache", lambda: None)
    monkeypatch.setattr(llm_client, "is_cache_enabled", lambda: False)
    monkeypatch.setattr(llm_client, "log_llm_error", lambda *args, **kwargs: None)
    monkeypatch.setattr(llm_client, "log_llm_response", lambda *args, **kwargs: None)
    monkeypatch.setattr(llm_client.time, "sleep", waits.append)

    with openai.OpenAI(
        api_key="offline-test",
        base_url="https://gateway.invalid/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    ) as client:
        monkeypatch.setattr(llm_client, "get_llm_client", lambda: client)
        yield SimpleNamespace(replies=replies, requests=requests, waits=waits)


@pytest.mark.parametrize("status", [400, 503])
def test_gateway_unsupported_temperature_retries_and_remembers(gateway, status):
    gateway.replies.extend(
        [
            (status, _error(UNSUPPORTED_TEMPERATURE)),
            (200, SUCCESS),
            (200, SUCCESS),
        ]
    )

    with llm_client.llm_budget_scope(max_attempts=3) as budget:
        response = llm_client.call_llm(MESSAGES, model=MODEL, temperature=0.1)
        assert response.choices[0].message.content == "OK"
        assert budget.attempts_used == 2

        response = llm_client.call_llm(MESSAGES, model=MODEL, temperature=0.1)
        assert response.choices[0].message.content == "OK"
        assert budget.attempts_used == 3

        with pytest.raises(llm_client.LLMBudgetExceededError):
            llm_client.call_llm(MESSAGES, model=MODEL, temperature=0.1)

    assert len(gateway.requests) == 3
    assert gateway.requests[0]["temperature"] == 0.1
    assert all("temperature" not in request for request in gateway.requests[1:])
    assert gateway.waits == []


@pytest.mark.parametrize(
    "status,message",
    [
        (500, "Internal server error"),
        (503, "Service unavailable"),
        (503, "Unsupported parameter: 'top_p' is not supported with this model."),
    ],
)
def test_unrelated_server_error_propagates_without_compatibility_retry(gateway, status, message):
    gateway.replies.extend([(status, _error(message)), (200, SUCCESS)])

    with llm_client.llm_budget_scope(max_attempts=2) as budget:
        with pytest.raises(openai.InternalServerError) as raised:
            llm_client.call_llm(MESSAGES, model=MODEL, temperature=0.1)
        assert raised.value.status_code == status
        assert budget.attempts_used == 1
        assert len(gateway.requests) == 1

        response = llm_client.call_llm(MESSAGES, model=MODEL, temperature=0.1)
        assert response.choices[0].message.content == "OK"

    assert all(request["temperature"] == 0.1 for request in gateway.requests)
    assert gateway.waits == []


def test_gateway_compatibility_retry_respects_shared_attempt_budget(gateway):
    gateway.replies.append((503, _error(UNSUPPORTED_TEMPERATURE)))

    with llm_client.llm_budget_scope(max_attempts=1) as budget:
        with pytest.raises(llm_client.LLMBudgetExceededError):
            llm_client.call_llm(MESSAGES, model=MODEL, temperature=0.1)
        assert budget.attempts_used == 1

    assert len(gateway.requests) == 1
    assert gateway.waits == []


def test_gateway_compatibility_retry_is_bounded_to_one(gateway):
    gateway.replies.extend([(503, _error(UNSUPPORTED_TEMPERATURE))] * 2)

    with llm_client.llm_budget_scope(max_attempts=3) as budget:
        with pytest.raises(openai.InternalServerError):
            llm_client.call_llm(MESSAGES, model=MODEL, temperature=0.1)
        assert budget.attempts_used == 2

    assert len(gateway.requests) == 2
    assert gateway.requests[0]["temperature"] == 0.1
    assert "temperature" not in gateway.requests[1]
    assert gateway.waits == []


def test_rate_limit_retry_keeps_temperature_and_attempt_bound(gateway):
    gateway.replies.extend([(429, _error(UNSUPPORTED_TEMPERATURE))] * 3)

    with llm_client.llm_budget_scope(max_attempts=5) as budget:
        with pytest.raises(openai.RateLimitError):
            llm_client.call_llm(MESSAGES, model=MODEL, temperature=0.1)
        assert budget.attempts_used == 3
        assert budget.rate_limit_waits == 2

    assert len(gateway.requests) == 3
    assert all(request["temperature"] == 0.1 for request in gateway.requests)
    assert gateway.waits == [3.0, 6.0]
