"""Unified LLM client for the application."""

import contextvars
import math
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, List, Optional, Set, Tuple
from urllib.parse import urlparse, urlunparse

import openai
from openai import OpenAI

from videocaptioner.core.utils.cache import generate_cache_key, get_llm_cache, is_cache_enabled
from videocaptioner.core.utils.logger import setup_logger

from .request_logger import (
    bind_llm_call_id,
    create_logging_http_client,
    log_llm_error,
    log_llm_response,
)

_global_client: Optional[OpenAI] = None
_global_client_key: Optional[Tuple[str, str, float]] = None
_client_lock = threading.Lock()
_compat_lock = threading.Lock()
_temperature_unsupported: Set[Tuple[str, str]] = set()

logger = setup_logger("llm_client")

DEFAULT_REQUEST_TIMEOUT_S = 90.0
DEFAULT_RATE_LIMIT_ATTEMPTS = 3
_configured_timeout_s = DEFAULT_REQUEST_TIMEOUT_S


def configure_llm_timeout(timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S) -> None:
    """Set the process's request default; the existing environment override takes priority."""
    global _configured_timeout_s
    value = float(timeout_s)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("LLM request timeout must be positive and finite")
    _configured_timeout_s = value


class LLMBudgetExceededError(RuntimeError):
    """Raised when the shared LLM attempt budget or deadline is exhausted."""


@dataclass
class LLMBudget:
    """Thread-safe shared attempt and wall-clock deadline budget."""

    max_attempts: Optional[int] = None
    deadline_monotonic: Optional[float] = None
    attempts_used: int = 0
    rate_limit_waits: int = 0

    def __post_init__(self) -> None:
        self._lock = threading.Lock()

    def remaining_seconds(self) -> Optional[float]:
        if self.deadline_monotonic is None:
            return None
        return self.deadline_monotonic - time.monotonic()

    def acquire_attempt(self) -> float:
        """Reserve one HTTP attempt and return bounded timeout in seconds."""
        with self._lock:
            rem = self.remaining_seconds()
            if rem is not None and rem <= 0:
                raise LLMBudgetExceededError("LLM wall-clock deadline exceeded")
            if self.max_attempts is not None and self.attempts_used >= self.max_attempts:
                raise LLMBudgetExceededError(
                    f"LLM attempt budget exhausted ({self.attempts_used}/{self.max_attempts})"
                )
            self.attempts_used += 1
            base_timeout = _default_request_timeout()
            return min(base_timeout, rem) if rem is not None else base_timeout

    def record_wait(self, requested_sleep_s: float) -> float:
        """Return bounded sleep duration within deadline, or raise if deadline passes."""
        with self._lock:
            rem = self.remaining_seconds()
            if rem is not None:
                if rem <= requested_sleep_s:
                    raise LLMBudgetExceededError(
                        "LLM deadline insufficient for rate-limit backoff"
                    )
            self.rate_limit_waits += 1
            return requested_sleep_s


_active_budget: contextvars.ContextVar[Optional[LLMBudget]] = contextvars.ContextVar(
    "llm_active_budget", default=None
)


@contextmanager
def llm_budget_scope(
    max_attempts: Optional[int] = None,
    deadline_seconds: Optional[float] = None,
) -> Iterator[LLMBudget]:
    """Run LLM calls under a shared HTTP attempt limit and monotonic deadline."""
    deadline = (
        time.monotonic() + deadline_seconds if deadline_seconds is not None else None
    )
    budget = LLMBudget(max_attempts=max_attempts, deadline_monotonic=deadline)
    token = _active_budget.set(budget)
    try:
        yield budget
    finally:
        _active_budget.reset(token)


def get_active_llm_budget() -> Optional[LLMBudget]:
    return _active_budget.get()


@dataclass(frozen=True)
class _LLMAttemptGuard:
    """ContextVar-scoped guard/observer bound to real SDK HTTP dispatch attempts."""

    acquire_attempt: Callable[[], Optional[float]]
    release_attempt: Optional[Callable[[], None]] = None
    check_wait: Optional[Callable[[float], None]] = None


_active_attempt_guards: contextvars.ContextVar[Tuple[_LLMAttemptGuard, ...]] = (
    contextvars.ContextVar("llm_active_attempt_guards", default=())
)


@contextmanager
def llm_http_attempt_guard(
    acquire_attempt: Callable[[], Optional[float]],
    *,
    release_attempt: Optional[Callable[[], None]] = None,
    check_wait: Optional[Callable[[float], None]] = None,
) -> Iterator[None]:
    """Register a ContextVar-scoped guard invoked before every real SDK HTTP dispatch.

    Never invoked on `call_llm()` cache hits. Invoked before the primary request,
    temperature-compatibility retry, and every rate-limit retry inside `_call_llm_api()`.
    """
    guard = _LLMAttemptGuard(
        acquire_attempt=acquire_attempt,
        release_attempt=release_attempt,
        check_wait=check_wait,
    )
    current = _active_attempt_guards.get()
    token = _active_attempt_guards.set((*current, guard))
    try:
        yield
    finally:
        _active_attempt_guards.reset(token)


def _default_request_timeout() -> float:
    value = float(os.getenv("VIDEOCAPTIONER_LLM_TIMEOUT", str(_configured_timeout_s)))
    if not math.isfinite(value) or value <= 0:
        raise ValueError("LLM request timeout must be positive and finite")
    return value


def _acquire_http_attempt(
    budget: Optional[LLMBudget],
    guards: Tuple[_LLMAttemptGuard, ...],
) -> float:
    """Reserve one real SDK HTTP attempt across active guards and shared budget.

    Rolls back already-acquired guards if a later guard or the shared budget rejects
    the attempt so counters never drift ahead of dispatched HTTP requests.
    """
    acquired: List[_LLMAttemptGuard] = []
    bounded_timeout = _default_request_timeout()
    try:
        for guard in guards:
            guard_timeout = guard.acquire_attempt()
            acquired.append(guard)
            if guard_timeout is not None:
                if guard_timeout <= 0:
                    raise LLMBudgetExceededError("LLM attempt guard deadline exceeded")
                bounded_timeout = min(bounded_timeout, guard_timeout)
        if budget is not None:
            budget_timeout = budget.acquire_attempt()
            bounded_timeout = min(bounded_timeout, budget_timeout)
        return bounded_timeout
    except Exception:
        for guard in reversed(acquired):
            if guard.release_attempt is not None:
                guard.release_attempt()
        raise


def normalize_base_url(base_url: str) -> str:
    """Normalize API base URL by ensuring /v1 suffix when needed."""
    url = base_url.strip()
    if not url:
        return ""
    parsed = urlparse(url)
    path = parsed.path.rstrip("/")

    if not path:
        path = "/v1"

    normalized = urlunparse(
        (
            parsed.scheme,
            parsed.netloc,
            path,
            parsed.params,
            parsed.query,
            parsed.fragment,
        )
    )

    return normalized


def _current_endpoint_url() -> str:
    return normalize_base_url(os.getenv("OPENAI_BASE_URL", "").strip())


def get_llm_client() -> OpenAI:
    """Get global LLM client instance (refreshes when endpoint/key/timeout changes)."""
    global _global_client, _global_client_key

    base_url = _current_endpoint_url()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    timeout_s = _default_request_timeout()
    desired_key = (base_url, api_key, timeout_s)

    if _global_client is None or _global_client_key != desired_key:
        with _client_lock:
            if _global_client is None or _global_client_key != desired_key:
                if not base_url or not api_key:
                    raise ValueError(
                        "OPENAI_BASE_URL and OPENAI_API_KEY environment variables must be set"
                    )

                _global_client = OpenAI(
                    base_url=base_url,
                    api_key=api_key,
                    max_retries=0,
                    timeout=timeout_s,
                    http_client=create_logging_http_client(),
                )
                _global_client_key = desired_key

    return _global_client


def _is_valid_chat_response(response: Any) -> bool:
    return bool(
        response
        and hasattr(response, "choices")
        and response.choices
        and len(response.choices) > 0
        and hasattr(response.choices[0], "message")
        and isinstance(response.choices[0].message.content, str)
        and response.choices[0].message.content.strip()
    )


def _is_temperature_unsupported_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "temperature" in msg and (
        "unsupported" in msg or "does not support" in msg or "not supported" in msg
    )


def _call_llm_api(
    messages: List[dict],
    model: str,
    temperature: Optional[float] = 1,
    **kwargs: Any,
) -> Any:
    """Invoke LLM API with shared budget enforcement, bounded rate-limit retry, and parameter compatibility."""
    budget = _active_budget.get()
    guards = _active_attempt_guards.get()
    max_rl_attempts = int(
        os.getenv("VIDEOCAPTIONER_LLM_RATE_LIMIT_ATTEMPTS", str(DEFAULT_RATE_LIMIT_ATTEMPTS))
    )
    endpoint_url = _current_endpoint_url()

    for rl_attempt in range(max(1, max_rl_attempts)):
        timeout_s = _acquire_http_attempt(budget, guards)
        client = get_llm_client()
        compat_key = (endpoint_url, model)
        with _compat_lock:
            omit_temp = temperature is None or compat_key in _temperature_unsupported

        req_kwargs = dict(kwargs)
        explicit_timeout = req_kwargs.get("timeout")
        if explicit_timeout is not None:
            requested = float(explicit_timeout)
            if not math.isfinite(requested) or requested <= 0:
                raise ValueError("LLM request timeout must be positive and finite")
            timeout_s = min(timeout_s, requested)
        req_kwargs["timeout"] = timeout_s
        if not omit_temp:
            req_kwargs["temperature"] = temperature

        with bind_llm_call_id() as call_id:
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,  # pyright: ignore[reportArgumentType]
                    **req_kwargs,
                )
                log_llm_response(response, call_id=call_id)
                return response
            except (openai.BadRequestError, openai.InternalServerError) as exc:
                log_llm_error(exc, call_id=call_id)
                if not omit_temp and _is_temperature_unsupported_error(exc):
                    with _compat_lock:
                        _temperature_unsupported.add(compat_key)
                    logger.info(
                        f"Endpoint rejected temperature for model '{model}'; retrying without temperature."
                    )
                    # Retry once without temperature (counts against shared budget & HTTP guards)
                    retry_timeout = _acquire_http_attempt(budget, guards)
                    req_kwargs.pop("temperature", None)
                    req_kwargs["timeout"] = min(timeout_s, retry_timeout)
                    with bind_llm_call_id() as retry_call_id:
                        try:
                            response = client.chat.completions.create(
                                model=model,
                                messages=messages,  # pyright: ignore[reportArgumentType]
                                **req_kwargs,
                            )
                            log_llm_response(response, call_id=retry_call_id)
                            return response
                        except Exception as retry_exc:
                            log_llm_error(retry_exc, call_id=retry_call_id)
                            raise
                raise
            except openai.RateLimitError as exc:
                log_llm_error(exc, call_id=call_id)
                if rl_attempt >= max_rl_attempts - 1:
                    raise
                backoff_s = min(30.0, 3.0 * (2**rl_attempt))
                for guard in guards:
                    if guard.check_wait is not None:
                        guard.check_wait(backoff_s)
                if budget is not None:
                    backoff_s = budget.record_wait(backoff_s)
                logger.warning(
                    f"Rate limit encountered (attempt {rl_attempt + 1}/{max_rl_attempts}), sleeping {backoff_s:.1f}s..."
                )
                time.sleep(backoff_s)
            except Exception as exc:
                log_llm_error(exc, call_id=call_id)
                raise

    raise RuntimeError("Exhausted rate-limit attempts")


def _llm_cache_key(
    endpoint_url: str,
    messages: List[dict],
    model: str,
    temperature: Optional[float],
    kwargs: dict,
) -> str:
    payload = {
        "v": "llm_cache_v2",
        "endpoint": endpoint_url,
        "model": model,
        "temperature": temperature,
        "messages": messages,
        "kwargs": kwargs,
    }
    return f"call_llm:{generate_cache_key(payload)}"


def call_llm(
    messages: List[dict],
    model: str,
    temperature: Optional[float] = 1,
    **kwargs: Any,
) -> Any:
    """Call LLM API with endpoint-isolated caching and replay validation."""
    llm_cache = get_llm_cache()
    endpoint_url = _current_endpoint_url()
    cache_key = _llm_cache_key(endpoint_url, messages, model, temperature, kwargs)

    if is_cache_enabled():
        try:
            cached = llm_cache.get(cache_key, default=None)
        except Exception:
            cached = None
            llm_cache.delete(cache_key)
        if cached is not None:
            if _is_valid_chat_response(cached):
                return cached
            llm_cache.delete(cache_key)

    response = _call_llm_api(messages, model, temperature, **kwargs)
    if not _is_valid_chat_response(response):
        raise ValueError("Invalid OpenAI API response: empty choices or content")

    if is_cache_enabled():
        llm_cache.set(cache_key, response, expire=3600)

    return response
