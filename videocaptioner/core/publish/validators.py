"""Offline validation and secret/path redaction for Bilibili publish plans."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from videocaptioner.core.sidecar import COVER_SUFFIXES as SIDECAR_COVER_SUFFIXES
from videocaptioner.core.source_url import TRACKING_QUERY_KEYS

MAX_COVER_BYTES = 5_000_000
VIDEO_SUFFIXES = frozenset({".mp4", ".mkv", ".flv", ".mov", ".webm"})
COVER_SUFFIXES = frozenset(SIDECAR_COVER_SUFFIXES)
_ASSET_FIELDS = frozenset({"video_path", "video_paths", "cover"})

_CREDENTIAL_KEY = re.compile(
    r"cookie|token|secret|password|authorization|api.?key|csrf|voucher",
    re.IGNORECASE,
)
_SENSITIVE_VALUE = re.compile(
    r"(?i)(?:(?<![a-z0-9])[a-z]:[\\/]|\\\\[^\s\\]+\\|/(?:Users|home|root|etc)/|"
    r"~[\\/]|127\.0\.0\.1|(?<![a-z0-9])sk-[A-Za-z0-9_-]{8,}|Bearer\s+\S+|"
    r"SESSDATA|bili_jct|DedeUserID|cookies\.json|"
    r"(?:token|password|api_key|cookie|secret)\s*[\"']?\s*[:=]|"
    r"https?://[^\s/]*@)"
)
_PLACEHOLDER = re.compile(r"\{\{.*?\}\}|(?<![A-Za-z])(?:TODO|TBD)(?![A-Za-z])|\[REDACTED\]", re.DOTALL)
_SURROGATE = re.compile(r"[\ud800-\udfff]")


@dataclass(frozen=True)
class ValidationItem:
    code: str
    field: str
    message: str


@dataclass
class ValidationResult:
    ok: bool = True
    violations: list[ValidationItem] = field(default_factory=list)
    warnings: list[ValidationItem] = field(default_factory=list)

    def add(self, code: str, field_name: str, message: str, *, warning: bool = False) -> None:
        target = self.warnings if warning else self.violations
        target.append(ValidationItem(code=code, field=field_name, message=message))
        self.ok = not self.violations

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def contains_sensitive_data(value: str) -> bool:
    """Return True if text appears to contain secrets, cookies, or local paths."""
    return bool(_SENSITIVE_VALUE.search(value))


def is_credential_key(key: str) -> bool:
    """Return True if a mapping key names a credential, token, or voucher field."""
    return bool(_CREDENTIAL_KEY.search(key))


def contains_credential_or_sensitive(value: Any) -> bool:
    """Recursively detect credential keys, tokens, vouchers, or local paths in any payload."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            if is_credential_key(str(key)) or contains_credential_or_sensitive(item):
                return True
        return False
    if isinstance(value, (list, tuple, set)):
        return any(contains_credential_or_sensitive(item) for item in value)
    if isinstance(value, Path):
        return True
    if isinstance(value, str):
        return contains_sensitive_data(value)
    return False


def redact_sensitive_data(value: Any, secrets: Sequence[str] = ()) -> Any:
    """Recursively scrub credentials, local paths, and explicit secret values."""
    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if _CREDENTIAL_KEY.search(key_str) and key_str not in {"account_ref_sha256"}:
                sanitized[key_str] = "[REDACTED]"
            else:
                sanitized[key_str] = redact_sensitive_data(item, secrets)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [redact_sensitive_data(item, secrets) for item in value]
    if isinstance(value, Path):
        return redact_sensitive_data(str(value), secrets)
    if isinstance(value, str):
        cleaned = value
        for secret in sorted((s for s in secrets if s), key=len, reverse=True):
            cleaned = cleaned.replace(secret, "[REDACTED]")
        if contains_sensitive_data(cleaned):
            return "[REDACTED]"
        return _SURROGATE.sub("[invalid Unicode]", cleaned)
    return value


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _resolve_asset(raw: Any, workspace_dir: Path | None) -> Path:
    if not isinstance(raw, (str, Path)) or not str(raw).strip():
        raise ValueError("Asset path must be a non-empty string.")
    path = Path(str(raw).strip()).expanduser()
    if not path.is_absolute() and workspace_dir is not None:
        path = workspace_dir / path
    return path.resolve()


def extract_video_paths(plan: Mapping[str, Any], workspace_dir: Path | None = None) -> list[Path]:
    """Return resolved video paths from either video_paths or video_path."""
    raw = plan.get("video_paths")
    if raw is None:
        raw = plan.get("video_path")
    if isinstance(raw, (str, Path)):
        items: Sequence[Any] = [raw]
    elif isinstance(raw, (list, tuple)):
        items = raw
    else:
        return []
    return [_resolve_asset(item, workspace_dir) for item in items]


def _scan_public_fields(result: ValidationResult, value: Any, field_name: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_str = str(key)
            next_field = f"{field_name}.{key_str}" if field_name else key_str
            if _CREDENTIAL_KEY.search(key_str):
                result.add("sensitive_data", next_field, "Publish plan must not contain credential fields.")
                continue
            if key_str in _ASSET_FIELDS:
                continue
            _scan_public_fields(result, item, next_field)
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _scan_public_fields(result, item, f"{field_name}[{idx}]")
    elif isinstance(value, str):
        if contains_sensitive_data(value):
            result.add("sensitive_data", field_name, "Public field contains a credential marker or local path.")
        if _PLACEHOLDER.search(value):
            result.add("unresolved_placeholder", field_name, "Replace placeholder markers before uploading.")


def validate_publish_plan(
    plan: Any,
    *,
    workspace_dir: Path | None = None,
    allowed_tids: Iterable[int] | None = None,
    check_files: bool = True,
) -> ValidationResult:
    """Validate a Bilibili publish plan deterministically offline."""
    result = ValidationResult()
    if not isinstance(plan, Mapping):
        result.add("plan_type", "plan", "Publish plan must be a JSON object.")
        return result

    schema_version = plan.get("schema_version")
    if not _is_strict_int(schema_version) or schema_version != 1:
        result.add("schema_version", "schema_version", "Publish plan requires integer schema_version = 1.")

    _scan_public_fields(result, plan, "")

    for name, limit in (("title", 80), ("desc", 2000), ("dynamic", 233)):
        value = plan.get(name, "")
        if not isinstance(value, str):
            result.add("text_type", name, f"{name} must be a string.")
        elif name == "title" and not value.strip():
            result.add("required", "title", "Title is required.")
        elif len(value) > limit:
            result.add("text_length", name, f"{name} must be at most {limit} characters (got {len(value)}).")

    title = plan.get("title", "")
    if isinstance(title, str) and len(title) > 38:
        result.add(
            "mobile_truncation",
            "title",
            "Titles longer than 38 characters may truncate on mobile clients.",
            warning=True,
        )

    tags = plan.get("tags", [])
    if not isinstance(tags, (list, tuple)) or not 1 <= len(tags) <= 10:
        result.add("tag_count", "tags", "Provide 1 to 10 tags as a list.")
    else:
        seen_tags: set[str] = set()
        for idx, tag in enumerate(tags):
            if not isinstance(tag, str) or not tag.strip():
                result.add("tag_empty", f"tags[{idx}]", "Tags must be non-empty strings.")
                continue
            normalized_tag = tag.strip()
            if len(normalized_tag) > 20 or "," in normalized_tag or "，" in normalized_tag:
                result.add(
                    "tag_format",
                    f"tags[{idx}]",
                    "Tags must be at most 20 characters and contain no commas.",
                )
            dedup_key = normalized_tag.casefold()
            if dedup_key in seen_tags:
                result.add(
                    "tag_duplicate",
                    f"tags[{idx}]",
                    f"Duplicate tag '{normalized_tag}' after whitespace/case normalization.",
                )
            else:
                seen_tags.add(dedup_key)

    copyright_type = plan.get("copyright", 1)
    if not _is_strict_int(copyright_type) or copyright_type not in (1, 2):
        result.add("copyright", "copyright", "copyright must be integer 1 (original) or 2 (reprint).")

    desc = plan.get("desc", "")
    if copyright_type == 2:
        source = plan.get("source", "")
        valid_source = False
        if isinstance(source, str) and source and source == source.strip() and not re.search(r"\s", source):
            try:
                parsed = urlsplit(source)
                valid_source = (
                    parsed.scheme in ("http", "https")
                    and bool(parsed.hostname)
                    and not parsed.username
                    and not parsed.password
                )
                if valid_source and any(
                    k.lower() in TRACKING_QUERY_KEYS or k.lower().startswith("utm_")
                    for k, _ in parse_qsl(parsed.query)
                ):
                    result.add(
                        "source_tracking",
                        "source",
                        "Remove tracking or playback query parameters from the source URL.",
                        warning=True,
                    )
            except ValueError:
                valid_source = False
        if not valid_source:
            result.add(
                "source_url",
                "source",
                "Reprints (copyright=2) require a clean HTTP(S) source URL without embedded credentials.",
            )
        if not isinstance(desc, str) or "【转载声明】" not in desc:
            result.add(
                "reprint_declaration",
                "desc",
                "Reprints (copyright=2) require '【转载声明】' in desc.",
            )

    tid = plan.get("tid")
    if isinstance(tid, bool) or not isinstance(tid, int) or tid <= 0:
        result.add("tid_invalid", "tid", "tid must be a positive integer.")
    elif allowed_tids is not None:
        allowed_set = {int(item) for item in allowed_tids}
        if tid not in allowed_set:
            result.add("tid_not_allowed", "tid", f"tid {tid} is not in the configured allowlist.")

    for opt_int_field in ("tid_v2", "human_type2", "dtime"):
        value = plan.get(opt_int_field)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
            result.add(f"{opt_int_field}_invalid", opt_int_field, f"{opt_int_field} must be a positive integer or null.")

    no_reprint = plan.get("no_reprint", 0)
    if not _is_strict_int(no_reprint) or no_reprint not in (0, 1):
        result.add("no_reprint_invalid", "no_reprint", "no_reprint must be integer 0 or 1.")

    is_only_self = plan.get("is_only_self", 1)
    if not _is_strict_int(is_only_self) or is_only_self not in (0, 1):
        result.add("visibility_invalid", "is_only_self", "is_only_self must be integer 0 or 1.")

    # Validate video assets
    raw_videos = plan.get("video_paths") if plan.get("video_paths") is not None else plan.get("video_path")
    if isinstance(raw_videos, (str, Path)):
        video_list: list[Any] = [raw_videos]
    elif isinstance(raw_videos, (list, tuple)):
        video_list = list(raw_videos)
    else:
        video_list = []

    if not video_list:
        result.add("video_missing", "video_path", "At least one local video path is required.")
    else:
        for idx, item in enumerate(video_list):
            field_name = "video_path" if len(video_list) == 1 else f"video_paths[{idx}]"
            try:
                path = _resolve_asset(item, workspace_dir)
            except ValueError as exc:
                result.add("video_invalid", field_name, str(exc))
                continue
            if _CREDENTIAL_KEY.search(path.name):
                result.add("sensitive_data", field_name, "Credential files cannot be referenced as video assets.")
                continue
            if path.suffix.lower() not in VIDEO_SUFFIXES:
                result.add(
                    "video_format",
                    field_name,
                    f"Unsupported video suffix '{path.suffix}'. Supported: {', '.join(sorted(VIDEO_SUFFIXES))}.",
                )
            elif check_files:
                if not path.is_file():
                    result.add("video_not_found", field_name, "Referenced video file does not exist.")
                elif path.stat().st_size <= 0:
                    result.add("video_empty", field_name, "Referenced video file is empty.")

    # Validate optional cover image
    cover = plan.get("cover")
    if cover is not None and cover != "":
        try:
            cover_path = _resolve_asset(cover, workspace_dir)
        except ValueError as exc:
            result.add("cover_invalid", "cover", str(exc))
        else:
            if _CREDENTIAL_KEY.search(cover_path.name):
                result.add("sensitive_data", "cover", "Credential files cannot be referenced as cover images.")
            elif cover_path.suffix.lower() not in COVER_SUFFIXES:
                result.add(
                    "cover_format",
                    "cover",
                    f"Unsupported cover suffix '{cover_path.suffix}'. Supported: {', '.join(sorted(COVER_SUFFIXES))}.",
                )
            elif check_files:
                if not cover_path.is_file():
                    result.add("cover_not_found", "cover", "Referenced cover image does not exist.")
                else:
                    size = cover_path.stat().st_size
                    if size <= 0:
                        result.add("cover_empty", "cover", "Referenced cover image is empty.")
                    elif size > MAX_COVER_BYTES:
                        result.add("cover_too_large", "cover", f"Cover image exceeds {MAX_COVER_BYTES} bytes.")

    return result
