"""Agent-first Bilibili publishing workflow: init, validate, upload, reconcile, status."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from videocaptioner.core.sidecar import find_cover_file, find_metadata_file

from .biliup_adapter import (
    BiliupCliPublisher,
    HumanVerificationRequiredError,
    PublishAttemptResult,
    _extract_identifiers,
)
from .storage import (
    atomic_save_json,
    content_digest,
    file_sha256,
    read_json_object,
    reference_digest,
    workspace_lock,
)
from .validators import (
    VIDEO_SUFFIXES,
    extract_video_paths,
    redact_sensitive_data,
    validate_publish_plan,
)

PLAN_FILENAME = "publish_plan.json"
RECEIPT_FILENAME = "publish_receipt.json"
LOCK_FILENAME = ".publish.lock"
_TRACKING_QUERY_KEYS = frozenset({"si", "t", "feature", "fbclid", "gclid"})


def resolve_workspace(plan_or_dir: str | Path) -> tuple[Path, Path, Path, Path]:
    """Resolve (workspace_dir, plan_path, receipt_path, lock_path) from a file or dir."""
    target = Path(plan_or_dir).expanduser().resolve()
    if target.is_dir():
        workspace_dir = target
        plan_path = workspace_dir / PLAN_FILENAME
        receipt_path = workspace_dir / RECEIPT_FILENAME
    else:
        workspace_dir = target.parent
        plan_path = target
        if target.name == PLAN_FILENAME:
            receipt_path = workspace_dir / RECEIPT_FILENAME
        else:
            receipt_path = workspace_dir / f"{target.stem}.receipt.json"
    lock_path = workspace_dir / LOCK_FILENAME
    return workspace_dir, plan_path, receipt_path, lock_path


def _portable_asset_ref(asset_path: Path, workspace_dir: Path) -> str:
    """Prefer workspace-relative POSIX paths when on the same drive to keep plans portable."""
    resolved_asset = asset_path.expanduser().resolve()
    resolved_ws = workspace_dir.expanduser().resolve()
    try:
        rel = os.path.relpath(resolved_asset, resolved_ws)
    except ValueError:
        return str(resolved_asset)
    return Path(rel).as_posix()


def _clean_source_url(url: str) -> str:
    """Strip common tracking query parameters when scaffolding from yt-dlp metadata."""
    url = url.strip()
    if not url:
        return ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return url
    filtered = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_QUERY_KEYS and not k.lower().startswith("utm_")
    ]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(filtered), ""))


def _load_receipt_optional(receipt_path: Path) -> dict[str, Any] | None:
    if not receipt_path.is_file():
        return None
    return read_json_object(receipt_path)


def _compute_videos_digest(video_paths: Sequence[Path]) -> str:
    if len(video_paths) == 1:
        return file_sha256(video_paths[0])
    parts = [{"name": path.name, "sha256": file_sha256(path)} for path in video_paths]
    return content_digest(parts)


def _summarize_receipt(
    receipt: dict[str, Any] | None,
    *,
    current_plan_digest: str | None = None,
    current_video_sha256: str | None = None,
) -> dict[str, Any]:
    if not receipt:
        return {"exists": False, "status": "none"}
    summary: dict[str, Any] = {
        "exists": True,
        "status": receipt.get("status", "unknown"),
        "attempt_count": receipt.get("attempt_count", 0),
        "bvid": receipt.get("bvid"),
        "aid": receipt.get("aid"),
        "is_only_self": receipt.get("is_only_self"),
        "attempt_title": receipt.get("attempt_title"),
        "remote_state": receipt.get("remote_state"),
        "account_ref_sha256": receipt.get("account_ref_sha256"),
    }
    if current_plan_digest is not None and receipt.get("plan_digest"):
        summary["plan_changed_since_attempt"] = receipt.get("plan_digest") != current_plan_digest
    if current_video_sha256 is not None and receipt.get("video_sha256"):
        summary["video_changed_since_attempt"] = receipt.get("video_sha256") != current_video_sha256
    return redact_sensitive_data(summary)


def _sanitize_receipt_for_disk(receipt: dict[str, Any], *, secrets: Sequence[str] = ()) -> dict[str, Any]:
    return redact_sensitive_data(receipt, secrets)


def init_publish_plan(
    video_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    plan_path: str | Path | None = None,
    metadata_file: str | Path | None = None,
    cover: str | Path | None = None,
    title: str | None = None,
    desc: str | None = None,
    source: str | None = None,
    copyright_type: int | None = None,
    tid: int = 171,
    tags: Sequence[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Scaffold an editable publish_plan.json directly from a finished video file."""
    video = Path(video_path).expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Video file not found: {video}")
    if video.suffix.lower() not in VIDEO_SUFFIXES:
        raise ValueError(f"Unsupported video file suffix: {video.suffix}")

    if plan_path is not None:
        target_plan = Path(plan_path).expanduser().resolve()
        workspace_dir = target_plan.parent
    elif output_dir is not None:
        workspace_dir = Path(output_dir).expanduser().resolve()
        target_plan = workspace_dir / PLAN_FILENAME
    else:
        workspace_dir = video.parent / f"{video.stem}.publish"
        target_plan = workspace_dir / PLAN_FILENAME

    workspace_dir.mkdir(parents=True, exist_ok=True)

    if target_plan.exists() and not force:
        existing = read_json_object(target_plan)
        validation = validate_publish_plan(existing, workspace_dir=workspace_dir, check_files=True)
        return {
            "ok": True,
            "command": "publish init",
            "status": "preserved",
            "written": False,
            "preserved": True,
            "workspace": str(workspace_dir),
            "plan_path": str(target_plan),
            "plan_valid": validation.ok,
            "violations": [item.__dict__ for item in validation.violations],
            "warnings": [item.__dict__ for item in validation.warnings],
            "next_action": "Review or edit publish_plan.json, then run 'videocaptioner publish validate'.",
        }

    meta: dict[str, Any] = {}
    meta_path = (Path(metadata_file).expanduser().resolve()
                 if metadata_file is not None else find_metadata_file(video))
    if meta_path is not None:
        if not meta_path.is_file():
            raise FileNotFoundError(f"Metadata file not found: {meta_path}")
        meta = read_json_object(meta_path)

    meta_title = str(meta.get("title") or "").strip()
    resolved_title = (title or meta_title or video.stem).strip()[:80]
    raw_source = source if source is not None else str(meta.get("webpage_url") or meta.get("original_url") or meta.get("url") or "")
    resolved_source = source.strip() if source is not None else _clean_source_url(raw_source)

    if copyright_type is None:
        resolved_copyright = 2 if resolved_source else 1
    else:
        resolved_copyright = int(copyright_type)

    if desc is not None:
        resolved_desc = desc
    elif resolved_copyright == 2:
        uploader = str(meta.get("uploader") or meta.get("channel") or "").strip()
        author_part = f"（原作者：{uploader}）" if uploader else ""
        source_part = resolved_source or "原视频链接"
        resolved_desc = f"【转载声明】本视频转载自 {source_part}{author_part}，中文翻译与配音。"
    else:
        resolved_desc = ""

    raw_tags = [t.strip() for t in (tags or ["中文配音"]) if t and t.strip()]
    resolved_tags: list[str] = []
    seen_tags: set[str] = set()
    for tag in raw_tags or ["中文配音"]:
        if tag.casefold() not in seen_tags:
            seen_tags.add(tag.casefold())
            resolved_tags.append(tag)
    cover_ref: str | None = None
    cover_path = find_cover_file(video) if cover is None else None
    if cover is not None and str(cover).strip():
        cover_path = Path(cover).expanduser().resolve()
    if cover_path is not None:
        if not cover_path.is_file():
            raise FileNotFoundError(f"Cover image not found: {cover_path}")
        cover_ref = _portable_asset_ref(cover_path, workspace_dir)

    plan: dict[str, Any] = {
        "schema_version": 1,
        "title": resolved_title,
        "desc": resolved_desc[:2000],
        "source": resolved_source,
        "copyright": resolved_copyright,
        "tid": int(tid),
        "tid_v2": None,
        "human_type2": None,
        "tags": resolved_tags[:10],
        "dynamic": "",
        "no_reprint": 0,
        "dtime": None,
        "is_only_self": 1,
        "video_path": _portable_asset_ref(video, workspace_dir),
        "cover": cover_ref,
    }
    atomic_save_json(target_plan, plan)
    validation = validate_publish_plan(plan, workspace_dir=workspace_dir, check_files=True)
    return {
        "ok": True,
        "command": "publish init",
        "status": "initialized",
        "written": True,
        "preserved": False,
        "workspace": str(workspace_dir),
        "plan_path": str(target_plan),
        "plan_digest": content_digest(plan),
        "video_sha256": file_sha256(video),
        "plan_valid": validation.ok,
        "violations": [item.__dict__ for item in validation.violations],
        "warnings": [item.__dict__ for item in validation.warnings],
        "next_action": (
            "Review publish_plan.json and run 'videocaptioner publish validate' followed by dry-run upload."
            if validation.ok
            else "Edit the flagged fields in publish_plan.json, then run 'videocaptioner publish validate'."
        ),
    }


def validate_workspace(
    plan_or_dir: str | Path,
    *,
    allowed_tids: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Validate publish_plan.json, referenced media files, and receipt fence status offline."""
    workspace_dir, plan_path, receipt_path, _ = resolve_workspace(plan_or_dir)
    if not plan_path.is_file():
        return {
            "ok": False,
            "command": "publish validate",
            "status": "missing_plan",
            "plan_path": str(plan_path),
            "violations": [
                {
                    "code": "plan_not_found",
                    "field": "plan_path",
                    "message": "Publish plan JSON file was not found.",
                }
            ],
            "warnings": [],
            "next_action": "Run 'videocaptioner publish init <video>' to create publish_plan.json.",
        }

    try:
        plan = read_json_object(plan_path)
    except (OSError, ValueError) as exc:
        return {
            "ok": False,
            "command": "publish validate",
            "status": "invalid_json",
            "plan_path": str(plan_path),
            "violations": [
                {
                    "code": "plan_unreadable",
                    "field": "plan_path",
                    "message": f"Publish plan could not be parsed as a JSON object ({type(exc).__name__}).",
                }
            ],
            "warnings": [],
            "next_action": "Fix the JSON syntax in publish_plan.json and rerun validate.",
        }

    validation = validate_publish_plan(
        plan,
        workspace_dir=workspace_dir,
        allowed_tids=allowed_tids,
        check_files=True,
    )
    plan_digest = content_digest(plan)
    video_sha256: str | None = None
    if validation.ok:
        videos = extract_video_paths(plan, workspace_dir=workspace_dir)
        if videos:
            video_sha256 = _compute_videos_digest(videos)

    receipt: dict[str, Any] | None = None
    receipt_error = False
    try:
        receipt = _load_receipt_optional(receipt_path)
    except (OSError, ValueError):
        receipt_error = True
        validation.add("receipt_unreadable", "publish_receipt", "Existing publish receipt JSON is corrupted.")

    receipt_summary = _summarize_receipt(
        receipt,
        current_plan_digest=plan_digest,
        current_video_sha256=video_sha256,
    )
    if receipt and receipt.get("status") in {"uncertain", "awaiting_human", "running"}:
        validation.add(
            "upload_fenced",
            "publish_receipt",
            f"Previous upload attempt is '{receipt.get('status')}'; reconcile remotely before retrying.",
            warning=True,
        )
    if receipt_summary.get("plan_changed_since_attempt"):
        validation.add(
            "plan_edited_after_attempt",
            "publish_plan",
            "Publish plan has been edited since the recorded upload attempt.",
            warning=True,
        )
    if receipt_summary.get("video_changed_since_attempt"):
        validation.add(
            "video_changed_after_attempt",
            "video_path",
            "Video file content changed since the recorded upload attempt.",
            warning=True,
        )

    return {
        "ok": validation.ok and not receipt_error,
        "command": "publish validate",
        "status": "valid" if (validation.ok and not receipt_error) else "invalid",
        "workspace": str(workspace_dir),
        "plan_path": str(plan_path),
        "plan_digest": plan_digest,
        "video_sha256": video_sha256,
        "violations": [item.__dict__ for item in validation.violations],
        "warnings": [item.__dict__ for item in validation.warnings],
        "receipt": receipt_summary,
        "next_action": (
            "Run 'videocaptioner publish upload <plan>' for a dry-run preview, then add --exec to upload privately (or --exec --confirm-public for public)."
            if (validation.ok and not receipt_error)
            else "Fix all violations in publish_plan.json and rerun 'videocaptioner publish validate'."
        ),
    }


def status_workspace(plan_or_dir: str | Path) -> dict[str, Any]:
    """Inspect publish workspace and receipt state completely offline."""
    workspace_dir, plan_path, receipt_path, _ = resolve_workspace(plan_or_dir)
    plan_digest: str | None = None
    video_sha256: str | None = None
    plan_exists = plan_path.is_file()
    if plan_exists:
        try:
            plan = read_json_object(plan_path)
            plan_digest = content_digest(plan)
            videos = extract_video_paths(plan, workspace_dir=workspace_dir)
            if videos and all(path.is_file() for path in videos):
                video_sha256 = _compute_videos_digest(videos)
        except (OSError, ValueError):
            pass

    receipt: dict[str, Any] | None = None
    if receipt_path.is_file():
        try:
            receipt = read_json_object(receipt_path)
        except (OSError, ValueError):
            return {
                "ok": False,
                "command": "publish status",
                "status": "corrupt_receipt",
                "workspace": str(workspace_dir),
                "plan_path": str(plan_path),
                "receipt_path": str(receipt_path),
                "next_action": "Inspect and repair the corrupted publish_receipt.json before any upload.",
            }

    receipt_summary = _summarize_receipt(
        receipt,
        current_plan_digest=plan_digest,
        current_video_sha256=video_sha256,
    )
    return {
        "ok": True,
        "command": "publish status",
        "status": receipt_summary["status"],
        "workspace": str(workspace_dir),
        "plan_path": str(plan_path),
        "plan_exists": plan_exists,
        "receipt_path": str(receipt_path),
        "plan_digest": plan_digest,
        "video_sha256": video_sha256,
        "receipt": redact_sensitive_data(receipt) if receipt else None,
        "receipt_summary": receipt_summary,
    }


def upload_workspace(
    plan_or_dir: str | Path,
    *,
    cookie_file: str | Path | None = None,
    exec_upload: bool = False,
    confirm_public: bool = False,
    allow_retry: bool = False,
    line: str | None = None,
    limit: int | None = None,
    proxy: str | None = None,
    executable: str = "biliup",
    publisher: BiliupCliPublisher | None = None,
    allowed_tids: Iterable[int] | None = None,
    clock: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Dry-run or execute a gated Bilibili upload with atomic write-ahead receipt and locking."""
    for flag_name, flag_val in (
        ("exec_upload", exec_upload),
        ("confirm_public", confirm_public),
        ("allow_retry", allow_retry),
    ):
        if not isinstance(flag_val, bool):
            raise ValueError(f"{flag_name} must be a boolean.")

    workspace_dir, plan_path, receipt_path, lock_path = resolve_workspace(plan_or_dir)
    is_only_self = 0 if confirm_public else 1

    validation = validate_workspace(plan_path, allowed_tids=allowed_tids)
    base: dict[str, Any] = {
        "command": "publish upload",
        "workspace": str(workspace_dir),
        "plan_path": str(plan_path),
        "receipt_path": str(receipt_path),
        "is_only_self": is_only_self,
        "warnings": list(validation.get("warnings", [])),
        "violations": list(validation.get("violations", [])),
    }

    existing_receipt: dict[str, Any] | None = None
    if receipt_path.is_file():
        try:
            existing_receipt = read_json_object(receipt_path)
        except (OSError, ValueError):
            return base | {
                "ok": False,
                "status": "blocked",
                "next_action": "Existing publish receipt is corrupted; inspect before retrying.",
            }

    if existing_receipt and existing_receipt.get("status") == "succeeded":
        return base | {
            "ok": True,
            "status": "already_succeeded",
            "is_only_self": existing_receipt.get("is_only_self", is_only_self),
            "receipt": redact_sensitive_data(existing_receipt),
            "next_action": "Release already uploaded; will not upload a duplicate.",
        }

    if existing_receipt and existing_receipt.get("status") in {"uncertain", "awaiting_human", "running"} and not allow_retry:
        return base | {
            "ok": False,
            "status": "fenced",
            "receipt": redact_sensitive_data(existing_receipt),
            "next_action": (
                "Previous upload attempt is fenced as uncertain/awaiting_human. Run 'videocaptioner publish reconcile' first. "
                "Only after verifying in Bilibili Creator Center that no upload landed, rerun with --exec --allow-retry."
            ),
        }

    if not validation["ok"]:
        return base | {
            "ok": False,
            "status": "blocked",
            "next_action": validation["next_action"],
        }

    adapter = publisher if publisher is not None else BiliupCliPublisher(executable=executable, proxy=proxy)

    if not exec_upload:
        plan = read_json_object(plan_path)
        preview_cookie = str(cookie_file) if cookie_file else "COOKIE_FILE_REQUIRED_FOR_EXEC"
        dry_result = adapter.upload(
            plan,
            cookie_file=preview_cookie,
            workspace_dir=workspace_dir,
            is_only_self=is_only_self,
            dry_run=True,
            line=line,
            limit=limit,
            check_files=True,
        )
        return base | {
            "ok": True,
            "status": "dry_run",
            "plan_digest": validation.get("plan_digest"),
            "video_sha256": validation.get("video_sha256"),
            "command_preview": dry_result.command,
            "next_action": (
                "Dry-run only; no remote upload was performed. Add --exec to upload privately (is_only_self=1), "
                "and separately add --confirm-public if public visibility (is_only_self=0) is explicitly authorized."
            ),
        }

    if not cookie_file or not str(cookie_file).strip():
        return base | {
            "ok": False,
            "status": "blocked",
            "violations": base["violations"]
            + [
                {
                    "code": "cookie_file_missing",
                    "field": "cookie_file",
                    "message": "Live upload requires an external cookie_file reference.",
                }
            ],
            "next_action": "Pass --cookie-file <path> or configure publish.bilibili.cookie_file / VIDEOCAPTIONER_BILI_COOKIE_FILE.",
        }

    cookie_path = Path(cookie_file).expanduser().resolve()
    if not cookie_path.is_file():
        return base | {
            "ok": False,
            "status": "blocked",
            "violations": base["violations"]
            + [
                {
                    "code": "cookie_file_not_found",
                    "field": "cookie_file",
                    "message": "Configured external cookie file does not exist.",
                }
            ],
            "next_action": "Log in with 'biliup login' and point --cookie-file to the saved cookies JSON.",
        }

    account_ref_sha256 = reference_digest(cookie_path)

    try:
        with workspace_lock(lock_path):
            # Re-check receipt and plan inside the exclusive lock to avoid races/mid-flight edits.
            locked_receipt = _load_receipt_optional(receipt_path)
            if locked_receipt and locked_receipt.get("status") == "succeeded":
                return base | {
                    "ok": True,
                    "status": "already_succeeded",
                    "is_only_self": locked_receipt.get("is_only_self", is_only_self),
                    "receipt": redact_sensitive_data(locked_receipt),
                    "next_action": "Release already uploaded; will not upload a duplicate.",
                }
            if (
                locked_receipt
                and locked_receipt.get("status") in {"uncertain", "awaiting_human", "running"}
                and not allow_retry
            ):
                return base | {
                    "ok": False,
                    "status": "fenced",
                    "receipt": redact_sensitive_data(locked_receipt),
                    "next_action": (
                        "Previous upload attempt is fenced as uncertain/awaiting_human. Reconcile first or pass --allow-retry "
                        "only after confirming in Creator Center that no upload landed."
                    ),
                }

            locked_validation = validate_workspace(plan_path, allowed_tids=allowed_tids)
            if not locked_validation["ok"]:
                return base | {
                    "ok": False,
                    "status": "blocked",
                    "violations": locked_validation["violations"],
                    "warnings": locked_validation["warnings"],
                    "next_action": locked_validation["next_action"],
                }

            plan = read_json_object(plan_path)
            videos = extract_video_paths(plan, workspace_dir=workspace_dir)
            plan_digest = content_digest(plan)
            video_sha256 = _compute_videos_digest(videos)
            started_unix = float(clock())
            prev_attempts = int((locked_receipt or {}).get("attempt_count", 0))
            history = list((locked_receipt or {}).get("history", []))
            if locked_receipt:
                history.append(
                    {
                        "attempt": prev_attempts,
                        "status": locked_receipt.get("status"),
                        "started_unix": locked_receipt.get("attempt_started_unix"),
                        "remote_state": locked_receipt.get("remote_state"),
                        "plan_digest": locked_receipt.get("plan_digest"),
                    }
                )

            attempt_receipt: dict[str, Any] = {
                "schema_version": 1,
                "status": "uncertain",
                "attempt_count": prev_attempts + 1,
                "attempt_title": plan["title"],
                "attempt_source": plan.get("source", ""),
                "attempt_started_unix": started_unix,
                "is_only_self": is_only_self,
                "tid": plan["tid"],
                "human_type2": plan.get("human_type2"),
                "plan_digest": plan_digest,
                "video_sha256": video_sha256,
                "video_files": [path.name for path in videos],
                "account_ref_sha256": account_ref_sha256,
                "retry_authorized": allow_retry,
                "aid": None,
                "bvid": None,
                "remote_state": "in_flight",
                "reason": "Write-ahead receipt recorded before invoking biliup upload.",
                "history": history[-20:],
            }
            # Atomic write-ahead fence BEFORE starting any remote write.
            try:
                atomic_save_json(
                    receipt_path,
                    _sanitize_receipt_for_disk(attempt_receipt, secrets=(str(cookie_path),)),
                )
            except OSError:
                return base | {
                    "ok": False,
                    "status": "blocked",
                    "next_action": "Failed to write pre-upload receipt fence; remote upload was not started.",
                }

            human_pause: dict[str, Any] | None = None
            try:
                result = adapter.upload(
                    plan,
                    cookie_file=cookie_path,
                    workspace_dir=workspace_dir,
                    is_only_self=is_only_self,
                    dry_run=False,
                    line=line,
                    limit=limit,
                    check_files=True,
                )
            except HumanVerificationRequiredError as exc:
                result = PublishAttemptResult(
                    status="awaiting_human",
                    reason=exc.reason,
                    remote_state="challenge",
                )
                human_pause = {
                    "code": exc.code,
                    "reason": exc.reason,
                    "next_action": exc.next_action,
                }
            except Exception:
                result = PublishAttemptResult(
                    status="uncertain",
                    reason="Upload failed with an unexpected error; reconcile before retrying.",
                    remote_state="error",
                )

            final_status = result.status if result.status in {"succeeded", "awaiting_human", "uncertain"} else "uncertain"
            verified_ids = _extract_identifiers({"aid": result.aid, "bvid": result.bvid})
            if final_status == "succeeded" and verified_ids is None:
                final_status = "uncertain"
                result.reason = "Upload returned success without verified aid and bvid; reconcile before retrying."

            attempt_receipt.update(
                {
                    "status": final_status,
                    "aid": verified_ids[0] if (final_status == "succeeded" and verified_ids) else None,
                    "bvid": verified_ids[1] if (final_status == "succeeded" and verified_ids) else None,
                    "remote_state": result.remote_state or ("uploaded" if final_status == "succeeded" else "unverified"),
                    "reason": result.reason or ("Upload succeeded with verified identifiers." if final_status == "succeeded" else ""),
                    "updated_unix": float(clock()),
                }
            )
            if human_pause is not None:
                attempt_receipt["human_pause"] = human_pause

            saved_receipt = _sanitize_receipt_for_disk(attempt_receipt, secrets=(str(cookie_path),))
            try:
                atomic_save_json(receipt_path, saved_receipt)
            except OSError:
                return base | {
                    "ok": False,
                    "status": "uncertain",
                    "plan_digest": plan_digest,
                    "video_sha256": video_sha256,
                    "command_preview": result.command,
                    "receipt": _sanitize_receipt_for_disk(
                        _load_receipt_optional(receipt_path) or attempt_receipt,
                        secrets=(str(cookie_path),),
                    ),
                    "next_action": (
                        "Post-upload receipt save failed; the pre-upload uncertain fence remains on disk. "
                        "Run 'videocaptioner publish reconcile' after fixing workspace write permissions."
                    ),
                }

            next_actions = {
                "succeeded": "Upload verified with aid/bvid. Inspect the video in Bilibili Creator Center.",
                "uncertain": (
                    "Upload outcome is uncertain and fenced. Run 'videocaptioner publish reconcile' to check remote state "
                    "before authorizing any retry."
                ),
                "awaiting_human": (
                    human_pause["next_action"]
                    if human_pause
                    else "Resolve login/captcha in a normal browser session, refresh cookies, then run 'videocaptioner publish reconcile'."
                ),
            }
            return base | {
                "ok": final_status == "succeeded",
                "status": final_status,
                "plan_digest": plan_digest,
                "video_sha256": video_sha256,
                "command_preview": result.command,
                "receipt": saved_receipt,
                "next_action": next_actions[final_status],
            }
    except (BlockingIOError, PermissionError, OSError):
        return base | {
            "ok": False,
            "status": "locked",
            "next_action": "Another publish process holds the workspace lock or the directory is not writable; inspect local status before retrying.",
        }


def reconcile_workspace(
    plan_or_dir: str | Path,
    *,
    cookie_file: str | Path | None = None,
    dry_run: bool = False,
    force_account: bool = False,
    proxy: str | None = None,
    executable: str = "biliup",
    publisher: BiliupCliPublisher | None = None,
    clock: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Reconcile an uncertain/awaiting_human receipt against remote Bilibili readback."""
    workspace_dir, plan_path, receipt_path, lock_path = resolve_workspace(plan_or_dir)
    base: dict[str, Any] = {
        "command": "publish reconcile",
        "workspace": str(workspace_dir),
        "plan_path": str(plan_path),
        "receipt_path": str(receipt_path),
    }
    if not receipt_path.is_file():
        return base | {
            "ok": False,
            "status": "no_receipt",
            "next_action": "No publish_receipt.json exists in this workspace; nothing to reconcile.",
        }

    try:
        receipt = read_json_object(receipt_path)
    except (OSError, ValueError):
        return base | {
            "ok": False,
            "status": "corrupt_receipt",
            "next_action": "Existing publish_receipt.json is unreadable; inspect manually.",
        }

    if receipt.get("status") == "succeeded":
        return base | {
            "ok": True,
            "status": "succeeded",
            "receipt": redact_sensitive_data(receipt),
            "next_action": "Receipt already records a verified upload.",
        }

    expected_title = str(receipt.get("attempt_title") or "").strip()
    if not expected_title:
        return base | {
            "ok": False,
            "status": "blocked",
            "receipt": redact_sensitive_data(receipt),
            "next_action": "Receipt is missing attempt_title; inspect Bilibili Creator Center manually.",
        }

    if dry_run:
        return base | {
            "ok": True,
            "status": "dry_run",
            "query": {
                "expected_title": expected_title,
                "source_url": receipt.get("attempt_source") or None,
                "since_unix": receipt.get("attempt_started_unix"),
                "account_ref_sha256": receipt.get("account_ref_sha256"),
            },
            "receipt": redact_sensitive_data(receipt),
            "next_action": "Dry-run only; rerun without --dry-run to query remote Bilibili archive state.",
        }

    if not cookie_file or not str(cookie_file).strip():
        return base | {
            "ok": False,
            "status": "blocked",
            "next_action": "Pass --cookie-file <path> or configure publish.bilibili.cookie_file to reconcile remotely.",
        }
    cookie_path = Path(cookie_file).expanduser().resolve()
    if not cookie_path.is_file():
        return base | {
            "ok": False,
            "status": "blocked",
            "next_action": "Configured external cookie file does not exist.",
        }

    current_account_ref = reference_digest(cookie_path)
    recorded_account_ref = receipt.get("account_ref_sha256")
    if recorded_account_ref and recorded_account_ref != current_account_ref and not force_account:
        return base | {
            "ok": False,
            "status": "account_mismatch",
            "receipt": redact_sensitive_data(receipt),
            "next_action": (
                "The supplied cookie file does not match the account reference used for the original attempt. "
                "Use the original cookie file or pass --force-account if the cookie file was intentionally moved."
            ),
        }

    adapter = publisher if publisher is not None else BiliupCliPublisher(executable=executable, proxy=proxy)

    try:
        with workspace_lock(lock_path):
            locked_receipt = read_json_object(receipt_path)
            if locked_receipt.get("status") == "succeeded":
                return base | {
                    "ok": True,
                    "status": "succeeded",
                    "receipt": redact_sensitive_data(locked_receipt),
                    "next_action": "Receipt already records a verified upload.",
                }

            expected_source = str(locked_receipt.get("attempt_source") or "") or None
            attempt_started = locked_receipt.get("attempt_started_unix")
            since_unix: float | None = (
                float(attempt_started)
                if (isinstance(attempt_started, (int, float)) and not isinstance(attempt_started, bool))
                else None
            )
            if not expected_source and since_unix is None:
                return base | {
                    "ok": False,
                    "status": "blocked",
                    "receipt": redact_sensitive_data(locked_receipt),
                    "next_action": "Receipt lacks both attempt_started_unix and attempt_source; verify manually in Bilibili Creator Center.",
                }

            human_pause: dict[str, Any] | None = None
            try:
                recovered = adapter.reconcile(
                    expected_title=str(locked_receipt.get("attempt_title") or expected_title),
                    cookie_file=cookie_path,
                    source_url=expected_source,
                    since_unix=since_unix,
                )
            except HumanVerificationRequiredError as exc:
                recovered = PublishAttemptResult(
                    status="awaiting_human",
                    reason=exc.reason,
                    remote_state="challenge",
                )
                human_pause = {
                    "code": exc.code,
                    "reason": exc.reason,
                    "next_action": exc.next_action,
                }
            except Exception:
                recovered = PublishAttemptResult(
                    status="uncertain",
                    reason="Remote reconciliation failed unexpectedly; fence remains closed.",
                    remote_state="readback_failed",
                )

            verified_ids = _extract_identifiers({"aid": recovered.aid, "bvid": recovered.bvid})
            now = float(clock())
            if recovered.status == "succeeded" and verified_ids is not None:
                locked_receipt.update(
                    {
                        "status": "succeeded",
                        "aid": verified_ids[0],
                        "bvid": verified_ids[1],
                        "remote_state": recovered.remote_state or "found_unique",
                        "matched_count": recovered.matched_count,
                        "reason": recovered.reason,
                        "reconciled_unix": now,
                        "updated_unix": now,
                    }
                )
                locked_receipt.pop("human_pause", None)
                saved = _sanitize_receipt_for_disk(locked_receipt, secrets=(str(cookie_path),))
                try:
                    atomic_save_json(receipt_path, saved)
                except OSError:
                    return base | {
                        "ok": False,
                        "status": "uncertain",
                        "receipt": saved,
                        "next_action": (
                            "Remote upload was found, but updating publish_receipt.json failed. "
                            "Fix workspace write permissions and rerun reconcile; do not re-upload."
                        ),
                    }
                return base | {
                    "ok": True,
                    "status": "succeeded",
                    "receipt": saved,
                    "next_action": "Upload recovered from remote readback and recorded in publish_receipt.json. Do not re-upload.",
                }

            next_status = "awaiting_human" if recovered.status == "awaiting_human" else "uncertain"
            locked_receipt.update(
                {
                    "status": next_status,
                    "remote_state": recovered.remote_state or "unverified",
                    "matched_count": recovered.matched_count,
                    "reason": recovered.reason,
                    "last_reconcile_unix": now,
                    "updated_unix": now,
                }
            )
            if human_pause is not None:
                locked_receipt["human_pause"] = human_pause
            saved = _sanitize_receipt_for_disk(locked_receipt, secrets=(str(cookie_path),))
            try:
                atomic_save_json(receipt_path, saved)
            except OSError:
                return base | {
                    "ok": False,
                    "status": "uncertain",
                    "remote_state": recovered.remote_state,
                    "matched_count": recovered.matched_count,
                    "receipt": saved,
                    "next_action": (
                        "Updating publish_receipt.json failed; the previous fence remains on disk. "
                        "Inspect workspace write permissions before retrying."
                    ),
                }

            if next_status == "awaiting_human":
                next_action = (
                    human_pause["next_action"]
                    if human_pause
                    else "Resolve login/captcha in a browser session, refresh cookies, and rerun reconcile."
                )
            elif recovered.remote_state == "not_found":
                next_action = (
                    "No matching archive was found remotely, but remote listings can lag. Verify manually in Bilibili Creator Center; "
                    "only if confirmed absent, rerun 'videocaptioner publish upload <plan> --exec --allow-retry'."
                )
            else:
                next_action = (
                    "Remote reconciliation was ambiguous or failed; upload fence remains closed. Inspect Bilibili Creator Center manually."
                )

            return base | {
                "ok": False,
                "status": next_status,
                "remote_state": recovered.remote_state,
                "matched_count": recovered.matched_count,
                "receipt": saved,
                "next_action": next_action,
            }
    except (BlockingIOError, PermissionError, OSError):
        return base | {
            "ok": False,
            "status": "locked",
            "next_action": "Another publish process holds the workspace lock; wait for it to finish and retry reconcile.",
        }
