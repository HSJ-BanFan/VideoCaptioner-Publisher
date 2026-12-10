"""publish command — CLI-only, agent-first Bilibili upload workflow."""

from __future__ import annotations

import json
import shutil
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

from videocaptioner.cli import exit_codes as EXIT
from videocaptioner.cli.config import get
from videocaptioner.core.publish import (
    init_publish_plan,
    reconcile_workspace,
    status_workspace,
    upload_workspace,
    validate_workspace,
)


def _emit_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))


def _parse_int_list(raw: str | None) -> list[int] | None:
    if not raw or not raw.strip():
        return None
    items: list[int] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        value = int(cleaned)
        if value <= 0:
            raise ValueError(f"Expected positive integer TID, got '{cleaned}'.")
        items.append(value)
    return items or None


def _parse_tags(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    return [part.strip() for part in raw.split(",") if part.strip()]


def _has_executable(executable: str) -> bool:
    candidate = Path(executable).expanduser()
    if candidate.is_file():
        return True
    return shutil.which(executable) is not None


def _exit_code_for_result(result: dict[str, Any]) -> int:
    if result.get("ok"):
        return EXIT.SUCCESS
    status = str(result.get("status") or "")
    if status in {"missing_plan", "no_receipt"}:
        return EXIT.FILE_NOT_FOUND
    if status in {"missing_binary"}:
        return EXIT.DEPENDENCY_MISSING
    if status in {"invalid", "invalid_json", "corrupt_receipt", "blocked", "account_mismatch"}:
        return EXIT.USAGE_ERROR
    if status in {"fenced", "uncertain", "awaiting_human", "locked"}:
        return EXIT.RUNTIME_ERROR
    return EXIT.GENERAL_ERROR


def run(args: Namespace, config: dict[str, Any]) -> int:
    action = getattr(args, "publish_action", None)
    if not action:
        _emit_json(
            {
                "ok": False,
                "command": "publish",
                "status": "usage_error",
                "error": "Missing publish subcommand. Choose one of: init, validate, upload, reconcile, status, followup.",
                "next_action": "Run 'videocaptioner publish --help' to see available actions.",
            }
        )
        return EXIT.USAGE_ERROR

    try:
        if action == "init":
            return _run_init(args, config)
        if action == "validate":
            return _run_validate(args)
        if action == "upload":
            return _run_upload(args, config)
        if action == "reconcile":
            return _run_reconcile(args, config)
        if action == "status":
            return _run_status(args)
        if action == "followup":
            from videocaptioner.core.publish.followup import followup_workspace

            result = followup_workspace(
                args.target, cookie_file=get(config, "publish.bilibili.cookie_file", "") or None,
                exec_followup=bool(args.exec), confirm_public=bool(args.confirm_public),
                budget_seconds=args.budget_seconds,
            )
            _emit_json(result)
            return _exit_code_for_result(result)
    except FileNotFoundError as exc:
        _emit_json(
            {
                "ok": False,
                "command": f"publish {action}",
                "status": "file_not_found",
                "error": str(exc),
            }
        )
        return EXIT.FILE_NOT_FOUND
    except ValueError as exc:
        _emit_json(
            {
                "ok": False,
                "command": f"publish {action}",
                "status": "usage_error",
                "error": str(exc),
            }
        )
        return EXIT.USAGE_ERROR
    except Exception as exc:
        print(f"publish {action} failed unexpectedly: {type(exc).__name__}", file=sys.stderr)
        _emit_json(
            {
                "ok": False,
                "command": f"publish {action}",
                "status": "runtime_error",
                "error": f"Unexpected {type(exc).__name__} during publish {action}.",
            }
        )
        return EXIT.RUNTIME_ERROR

    _emit_json(
        {
            "ok": False,
            "command": "publish",
            "status": "usage_error",
            "error": f"Unknown publish action: {action}",
        }
    )
    return EXIT.USAGE_ERROR


def _run_init(args: Namespace, config: dict[str, Any]) -> int:
    default_tid = int(get(config, "publish.bilibili.default_tid", 171))
    tid = args.tid if getattr(args, "tid", None) is not None else default_tid
    result = init_publish_plan(
        args.video,
        output_dir=getattr(args, "output", None),
        plan_path=getattr(args, "plan", None),
        metadata_file=getattr(args, "metadata_file", None),
        cover=getattr(args, "cover", None),
        title=getattr(args, "title", None),
        desc=getattr(args, "desc", None),
        source=getattr(args, "source", None),
        copyright_type=getattr(args, "copyright", None),
        tid=tid,
        tags=_parse_tags(getattr(args, "tags", None)),
        force=bool(getattr(args, "force", False)),
    )
    _emit_json(result)
    return _exit_code_for_result(result)


def _run_validate(args: Namespace) -> int:
    allowed_tids = _parse_int_list(getattr(args, "allowed_tids", None))
    result = validate_workspace(args.target, allowed_tids=allowed_tids)
    _emit_json(result)
    return _exit_code_for_result(result)


def _run_upload(args: Namespace, config: dict[str, Any]) -> int:
    exec_upload = bool(getattr(args, "exec", False))
    confirm_public = bool(getattr(args, "confirm_public", False))
    allow_retry = bool(getattr(args, "allow_retry", False))
    cookie_file = get(config, "publish.bilibili.cookie_file", "") or None
    executable = str(get(config, "publish.bilibili.executable", "biliup") or "biliup")
    proxy = get(config, "publish.bilibili.proxy", "") or None
    line = get(config, "publish.bilibili.line", "") or None
    limit_raw = get(config, "publish.bilibili.limit", None)
    limit = int(limit_raw) if limit_raw not in (None, "") else None
    allowed_tids = _parse_int_list(getattr(args, "allowed_tids", None))

    if exec_upload and not _has_executable(executable):
        result = {
            "ok": False,
            "command": "publish upload",
            "status": "missing_binary",
            "error": f"biliup executable '{executable}' was not found on PATH.",
            "next_action": "Install biliup-cli (https://github.com/biliup/biliup-rs) and ensure it is on PATH or pass --biliup-bin.",
        }
        _emit_json(result)
        return EXIT.DEPENDENCY_MISSING

    result = upload_workspace(
        args.target,
        cookie_file=cookie_file,
        exec_upload=exec_upload,
        confirm_public=confirm_public,
        allow_retry=allow_retry,
        line=line,
        limit=limit,
        proxy=proxy,
        executable=executable,
        allowed_tids=allowed_tids,
    )
    _emit_json(result)
    return _exit_code_for_result(result)


def _run_reconcile(args: Namespace, config: dict[str, Any]) -> int:
    dry_run = bool(getattr(args, "dry_run", False))
    force_account = bool(getattr(args, "force_account", False))
    cookie_file = get(config, "publish.bilibili.cookie_file", "") or None
    executable = str(get(config, "publish.bilibili.executable", "biliup") or "biliup")
    proxy = get(config, "publish.bilibili.proxy", "") or None

    if not dry_run and not _has_executable(executable):
        result = {
            "ok": False,
            "command": "publish reconcile",
            "status": "missing_binary",
            "error": f"biliup executable '{executable}' was not found on PATH.",
            "next_action": "Install biliup-cli and ensure it is on PATH or pass --biliup-bin.",
        }
        _emit_json(result)
        return EXIT.DEPENDENCY_MISSING

    result = reconcile_workspace(
        args.target,
        cookie_file=cookie_file,
        dry_run=dry_run,
        force_account=force_account,
        proxy=proxy,
        executable=executable,
    )
    _emit_json(result)
    return _exit_code_for_result(result)


def _run_status(args: Namespace) -> int:
    result = status_workspace(args.target)
    _emit_json(result)
    return _exit_code_for_result(result)
