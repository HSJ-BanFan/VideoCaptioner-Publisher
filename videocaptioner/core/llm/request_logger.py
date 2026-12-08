import contextvars
import json
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, Iterator, Optional

import httpx

from videocaptioner.config import LOG_PATH
from videocaptioner.core.llm.context import get_task_context

LLM_LOG_FILE = LOG_PATH / "llm_requests.jsonl"
MAX_LOG_SIZE = 10 * 1024 * 1024  # 10MB


_log_lock = threading.Lock()
_pending_lock = threading.Lock()
_pending_requests: Dict[str, Dict[str, Any]] = {}
_request_id_to_call_id: Dict[int, str] = {}
_current_call_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "llm_call_id", default=None
)


@contextmanager
def bind_llm_call_id(call_id: Optional[str] = None) -> Iterator[str]:
    """Bind a deterministic correlation ID for one LLM API attempt."""
    cid = call_id or uuid.uuid4().hex[:12]
    token = _current_call_id.set(cid)
    try:
        yield cid
    finally:
        _current_call_id.reset(token)


# ==================== 日志写入 ====================


def _rotate_if_needed() -> None:
    """日志文件过大时轮转"""
    if not LLM_LOG_FILE.exists():
        return
    if LLM_LOG_FILE.stat().st_size < MAX_LOG_SIZE:
        return

    backup = LLM_LOG_FILE.with_suffix(".jsonl.old")
    if backup.exists():
        backup.unlink()
    LLM_LOG_FILE.rename(backup)


def _write_log(entry: Dict[str, Any]) -> None:
    """写入日志"""
    try:
        LOG_PATH.mkdir(parents=True, exist_ok=True)
        with _log_lock:
            _rotate_if_needed()
            with open(LLM_LOG_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


# ==================== HTTPX Hooks ====================


def _on_request(request: httpx.Request) -> None:
    """请求发送前: 按当前调用 ID 暂存请求信息"""
    if "/chat/completions" not in str(request.url):
        return

    try:
        request_body = json.loads(request.content.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        request_body = {"raw": request.content.decode("utf-8", errors="replace")}

    call_id = _current_call_id.get() or f"req_{id(request)}"
    with _pending_lock:
        _request_id_to_call_id[id(request)] = call_id
        _pending_requests[call_id] = {
            "call_id": call_id,
            "start_monotonic": time.monotonic(),
            "url": str(request.url),
            "request": request_body,
        }


def _on_response(response: httpx.Response) -> None:
    """响应接收后: 按精确请求关联记录状态码和单调时钟耗时"""
    request = response.request
    with _pending_lock:
        call_id = _request_id_to_call_id.pop(id(request), None)
        if call_id is None:
            call_id = _current_call_id.get()
        pending = _pending_requests.get(call_id) if call_id else None
        if not pending:
            return
        pending["status"] = response.status_code
        pending["duration_ms"] = int(
            (time.monotonic() - pending["start_monotonic"]) * 1000
        )
        pending["completed"] = True


# ==================== 公开 API ====================


def create_logging_http_client() -> httpx.Client:
    """创建带日志记录的 HTTPX 客户端"""
    return httpx.Client(
        event_hooks={
            "request": [_on_request],
            "response": [_on_response],
        }
    )


def _pop_pending(call_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    target_id = call_id or _current_call_id.get()
    with _pending_lock:
        if target_id is not None:
            return _pending_requests.pop(target_id, None)
        if not _pending_requests:
            return None
        for key, pending in _pending_requests.items():
            if pending.get("completed"):
                return _pending_requests.pop(key)
        first_key = next(iter(_pending_requests))
        return _pending_requests.pop(first_key)


def log_llm_response(response: Any, call_id: Optional[str] = None) -> None:
    """记录完整的请求+响应（按精确 call_id 关联）"""
    pending = _pop_pending(call_id)
    if not pending:
        return

    response_data = {}
    if response and hasattr(response, "model_dump"):
        response_data = response.model_dump()

    ctx = get_task_context()
    log_entry = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "call_id": pending.get("call_id", call_id or ""),
        "task_id": ctx.task_id if ctx else "",
        "file_name": ctx.file_name if ctx else "",
        "stage": ctx.stage if ctx else "",
        "url": pending.get("url", ""),
        "status": pending.get("status", 200),
        "duration_ms": pending.get(
            "duration_ms",
            int((time.monotonic() - pending["start_monotonic"]) * 1000),
        ),
        "request": pending.get("request", {}),
        "response": response_data,
    }
    _write_log(log_entry)


def log_llm_error(error: Exception, call_id: Optional[str] = None) -> None:
    """记录失败的请求尝试并清理暂存状态"""
    pending = _pop_pending(call_id)
    ctx = get_task_context()
    duration_ms = (
        int((time.monotonic() - pending["start_monotonic"]) * 1000)
        if pending and "start_monotonic" in pending
        else 0
    )
    status = getattr(error, "status_code", None) or (
        pending.get("status", 0) if pending else 0
    )
    log_entry = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "call_id": (pending.get("call_id") if pending else None) or call_id or "",
        "task_id": ctx.task_id if ctx else "",
        "file_name": ctx.file_name if ctx else "",
        "stage": ctx.stage if ctx else "",
        "url": pending.get("url", "") if pending else "",
        "status": status,
        "duration_ms": duration_ms,
        "request": pending.get("request", {}) if pending else {},
        "error_type": type(error).__name__,
        "error": str(error)[:500],
    }
    _write_log(log_entry)
