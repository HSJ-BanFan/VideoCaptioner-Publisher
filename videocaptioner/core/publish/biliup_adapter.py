"""biliup-cli 1.3.x adapter with strict visibility gate and safe reconciliation."""

from __future__ import annotations

import html
import json
import random
import re
import subprocess
import time
import unicodedata
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .validators import (
    contains_credential_or_sensitive,
    contains_sensitive_data,
    extract_video_paths,
    redact_sensitive_data,
    validate_publish_plan,
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_BVID_RE = re.compile(r"^BV1[1-9A-HJ-NP-Za-km-z]{9}$")
_TSV_ROW_RE = re.compile(r"^BV1[1-9A-HJ-NP-Za-km-z]{9}\t[^\t]*\t")
_CHALLENGE_RE = re.compile(
    r"(?<!\d)(?:-352|-101|21007)(?!\d)|v_voucher|captcha|challenge|geetest|验证码|验证登录|风控",
    re.IGNORECASE,
)
_RATE_LIMIT_RE = re.compile(r"(?<!\d)-702(?!\d)")
_CHALLENGE_KEYS = frozenset(
    {"v_voucher", "voucher", "challenge", "captcha", "geetest", "need_verify", "verify_url"}
)
_ALLOWED_EXTRA_FIELDS = frozenset({"is_only_self", "human_type2"})


class BiliPublishError(RuntimeError):
    """Sanitized Bilibili/biliup error that never leaks raw credentials or stdout."""

    def __init__(self, code: Any, reason: str = "Bilibili publish operation failed.") -> None:
        self.code = code
        self.reason = redact_sensitive_data(reason)
        super().__init__(f"Bilibili publish error ({code}): {self.reason}")


class HumanVerificationRequiredError(BiliPublishError):
    """Raised when Bilibili requests login refresh, captcha, or risk-control verification."""

    def __init__(
        self,
        code: Any = "biliup_challenge",
        reason: str = "Bilibili requires human login or risk-control verification.",
        next_action: str | None = None,
    ) -> None:
        self.next_action = (
            redact_sensitive_data(next_action)
            if next_action
            else "Resolve login or captcha in a normal browser/biliup login session, refresh the cookie file, then run 'videocaptioner publish reconcile'."
        )
        super().__init__(code, reason)


@dataclass
class PublishAttemptResult:
    status: str
    command: list[str] = field(default_factory=list)
    bvid: str | None = None
    aid: int | None = None
    reason: str | None = None
    remote_state: str | None = None
    matched_count: int | None = None
    retry_permitted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_title(value: Any) -> str:
    return " ".join(unicodedata.normalize("NFKC", html.unescape(str(value))).split())


def _extract_identifiers(archive: Mapping[str, Any]) -> tuple[int, str] | None:
    aid = archive.get("aid")
    bvid = archive.get("bvid")
    try:
        if isinstance(aid, bool) or aid is None or int(aid) <= 0 or str(int(aid)) != str(aid):
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    if not isinstance(bvid, str) or not _BVID_RE.fullmatch(bvid):
        return None
    return int(aid), bvid


def _has_challenge_marker(value: Any) -> bool:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key) in _CHALLENGE_KEYS and item:
                return True
            if _has_challenge_marker(item):
                return True
    elif isinstance(value, list):
        return any(_has_challenge_marker(item) for item in value)
    return False


def check_bili_response(response: Mapping[str, Any]) -> None:
    """Validate structured Bilibili JSON responses for API errors or challenges."""
    raw_code = response.get("code", 0)
    try:
        if isinstance(raw_code, bool):
            raise ValueError
        code = int(raw_code)
    except (TypeError, ValueError):
        raise BiliPublishError("response", "Invalid Bilibili response code.") from None

    message = str(response.get("message", response.get("msg", "")))
    if code in {-352, -101, 21007} or _has_challenge_marker(response) or _CHALLENGE_RE.search(message):
        raise HumanVerificationRequiredError(code)
    if code != 0:
        raise BiliPublishError(code, f"Bilibili returned non-zero status code {code}.")


def _iter_records(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        archive = value.get("Archive", value.get("archive"))
        if isinstance(archive, dict):
            yield {**value, **archive}
        elif "aid" in value or "bvid" in value:
            yield value
        for key, item in value.items():
            if key not in ("Archive", "archive"):
                yield from _iter_records(item)
    elif isinstance(value, list):
        for item in value:
            yield from _iter_records(item)


def _complete_archive_list(data: Any) -> tuple[list[dict[str, Any]], bool]:
    """Return (records, is_complete) from structured biliup list output."""
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)], True
    if not isinstance(data, dict):
        return [], False
    if "data" in data:
        return _complete_archive_list(data["data"])
    for key in ("archives", "arc_audits"):
        records = data.get(key)
        if isinstance(records, list):
            pagination = data.get("page", data.get("pagination", {}))
            if isinstance(pagination, dict) and pagination:
                total = pagination.get("count", pagination.get("total"))
                if not isinstance(total, int) or total > len(records):
                    return records, False
            return records, not bool(data.get("has_more", False))
    return [], False


def _read_streams(result: Any) -> tuple[str, str]:
    def _to_text(raw: Any) -> str:
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace")
        return str(raw or "")

    return _to_text(getattr(result, "stdout", "")), _to_text(getattr(result, "stderr", ""))


class BiliupCliPublisher:
    """Thin, testable wrapper around biliup-cli 1.3.x."""

    def __init__(
        self,
        executable: str = "biliup",
        *,
        proxy: str | None = None,
        runner: Callable[..., Any] | None = None,
        timeout_sec: float = 1800,
        min_interval_sec: float = 1.5,
        max_retries: int = 2,
        sleeper: Callable[[float], Any] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        jitter: Callable[[], float] | None = None,
    ) -> None:
        if min_interval_sec < 0 or max_retries < 0:
            raise ValueError("min_interval_sec and max_retries must be non-negative.")
        self.executable = str(executable)
        self.proxy = str(proxy).strip() if proxy else None
        self.runner = runner or subprocess.run
        self.timeout_sec = timeout_sec
        self.min_interval_sec = min_interval_sec
        self.max_retries = max_retries
        self.sleeper = sleeper
        self.clock = clock
        self.jitter = jitter or (lambda: random.uniform(0.0, 0.5))
        self._last_call: float | None = None

    def _base_args(self, cookie_file: str | Path) -> list[str]:
        cmd = [self.executable]
        if self.proxy:
            cmd.extend(["--proxy", self.proxy])
        cmd.extend(["--user-cookie", str(cookie_file)])
        return cmd

    def preview_command(self, command: Sequence[str], *, secrets: Sequence[str] = ()) -> list[str]:
        """Return a redacted copy of a biliup CLI command safe for JSON output/logs."""
        preview: list[str] = []
        redact_next = False
        after_separator = False
        for item in command:
            if after_separator:
                preview.append(Path(item).name or "[REDACTED]")
                continue
            if item == "--":
                after_separator = True
                preview.append(item)
                continue
            if redact_next:
                preview.append("[REDACTED]")
                redact_next = False
                continue
            if item in {"--user-cookie", "-u", "--cover", "--proxy", "-p"}:
                preview.append(item)
                redact_next = True
                continue
            preview.append(str(redact_sensitive_data(item, secrets)))
        return preview

    def build_upload_command(
        self,
        plan: Mapping[str, Any],
        *,
        cookie_file: str | Path,
        workspace_dir: Path | None = None,
        is_only_self: int = 1,
        extra_fields: Mapping[str, Any] | None = None,
        line: str | None = None,
        limit: int | None = None,
        check_files: bool = True,
    ) -> list[str]:
        """Build a validated biliup upload command enforcing the Visibility Gate."""
        validation = validate_publish_plan(plan, workspace_dir=workspace_dir, check_files=check_files)
        if not validation.ok:
            codes = ", ".join(item.code for item in validation.violations)
            raise ValueError(f"Publish plan failed validation: {codes}")
        if type(is_only_self) is not int or is_only_self not in (0, 1):
            raise ValueError("is_only_self must be integer 0 or 1.")

        fields: dict[str, Any] = dict(extra_fields or {})
        if contains_credential_or_sensitive(fields):
            raise ValueError("extra_fields must not contain credentials, vouchers, or local paths.")
        unknown_keys = sorted(str(k) for k in fields if str(k) not in _ALLOWED_EXTRA_FIELDS)
        if unknown_keys:
            raise ValueError(
                "extra_fields only permits allowlisted keys "
                f"{sorted(_ALLOWED_EXTRA_FIELDS)}; rejected: {', '.join(unknown_keys)}."
            )
        if "human_type2" in fields:
            ht2 = fields["human_type2"]
            if isinstance(ht2, bool) or not isinstance(ht2, int) or ht2 <= 0:
                raise ValueError("extra_fields.human_type2 must be a positive integer.")
        if plan.get("human_type2") is not None:
            if "human_type2" in fields and fields["human_type2"] != plan["human_type2"]:
                raise ValueError("extra_fields cannot override plan human_type2.")
            fields["human_type2"] = plan["human_type2"]
        if "is_only_self" in fields and (
            isinstance(fields["is_only_self"], bool) or fields["is_only_self"] != is_only_self
        ):
            raise ValueError("extra_fields cannot override the Visibility Gate.")
        # Enforce visibility both as a CLI flag and in web extra_fields.
        fields["is_only_self"] = is_only_self

        encoded_extra = json.dumps(fields, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        if contains_sensitive_data(encoded_extra):
            raise ValueError("extra_fields contains sensitive data or local paths.")

        command = self._base_args(cookie_file) + [
            "upload",
            "--submit",
            "web",
            "--is-only-self",
            str(is_only_self),
            "--extra-fields",
            encoded_extra,
        ]
        if line:
            command.extend(["--line", str(line)])
        if limit is not None:
            command.extend(["--limit", str(int(limit))])

        option_values: dict[str, Any] = {
            "copyright": plan.get("copyright", 1),
            "source": plan.get("source", ""),
            "tid": plan["tid"],
            "title": plan["title"],
            "desc": plan.get("desc", ""),
            "tag": ",".join(t.strip() for t in plan["tags"]),
            "dynamic": plan.get("dynamic", ""),
            "no-reprint": plan.get("no_reprint", 0),
        }
        if plan.get("tid_v2") is not None:
            option_values["tid-v2"] = plan["tid_v2"]
        if plan.get("dtime") is not None:
            option_values["dtime"] = plan["dtime"]
        if plan.get("cover"):
            cover_path = Path(str(plan["cover"])).expanduser()
            if not cover_path.is_absolute() and workspace_dir is not None:
                cover_path = workspace_dir / cover_path
            option_values["cover"] = str(cover_path.resolve())

        for key, value in option_values.items():
            command.extend([f"--{key}", str(value)])

        videos = extract_video_paths(plan, workspace_dir=workspace_dir)
        if not videos:
            raise ValueError("Upload requires at least one video path.")
        command.append("--")
        command.extend(str(path) for path in videos)
        return command

    def _exec(self, command: Sequence[str], *, timeout_sec: float | None = None) -> Any:
        if self._last_call is not None:
            wait = self.min_interval_sec - (self.clock() - self._last_call)
            if wait > 0:
                self.sleeper(wait)
        self._last_call = self.clock()
        return self.runner(
            list(command),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout_sec if timeout_sec is None else timeout_sec,
            check=False,
        )

    def _decode_json(self, text: str) -> Any:
        cleaned = _ANSI_RE.sub("", text).strip()
        if not cleaned:
            raise BiliPublishError("response", "biliup produced empty output.")
        try:
            return json.loads(cleaned)
        except ValueError:
            decoder = json.JSONDecoder()
            for match in re.finditer(r"[\[{]", cleaned):
                try:
                    parsed, _ = decoder.raw_decode(cleaned[match.start() :])
                    if isinstance(parsed, (dict, list)):
                        return parsed
                except ValueError:
                    continue
        raise BiliPublishError("response", "biliup output did not contain structured JSON.")

    def _run_read_command(self, command: Sequence[str], *, timeout_sec: float | None = None) -> str:
        """Execute a read-only biliup command (list/show) with -702 backoff and no secret leaks."""
        for attempt in range(self.max_retries + 1):
            try:
                result = self._exec(command, timeout_sec=timeout_sec)
            except FileNotFoundError:
                raise BiliPublishError("missing_binary", "biliup executable was not found on PATH.") from None
            except Exception:
                raise BiliPublishError("transport", "biliup readback failed with an unexpected transport error.") from None

            stdout, stderr = _read_streams(result)
            parsed = None
            has_tsv_rows = any(_TSV_ROW_RE.match(line) for line in stdout.splitlines())
            if not has_tsv_rows:
                try:
                    parsed = self._decode_json(stdout or stderr)
                except BiliPublishError:
                    parsed = None
            try:
                if isinstance(parsed, dict):
                    check_bili_response(parsed)
                diagnostics = (
                    stderr
                    if isinstance(parsed, (dict, list))
                    else stderr + "\n" + "\n".join(line for line in stdout.splitlines() if not _TSV_ROW_RE.match(line))
                )
                if _CHALLENGE_RE.search(diagnostics):
                    raise HumanVerificationRequiredError("biliup_challenge")
                if _RATE_LIMIT_RE.search(diagnostics):
                    raise BiliPublishError(-702, "Bilibili rate limited the request.")
            except BiliPublishError as exc:
                if exc.code == -702 and attempt < self.max_retries:
                    self.sleeper(2**attempt + self.jitter())
                    continue
                raise

            if getattr(result, "returncode", 1) != 0:
                raise BiliPublishError("process", "biliup returned a non-zero exit status.")
            return stdout
        raise BiliPublishError(-702, "Bilibili rate limited the request.")

    def upload(
        self,
        plan: Mapping[str, Any],
        *,
        cookie_file: str | Path,
        workspace_dir: Path | None = None,
        is_only_self: int = 1,
        extra_fields: Mapping[str, Any] | None = None,
        dry_run: bool = True,
        timeout_sec: float | None = None,
        line: str | None = None,
        limit: int | None = None,
        check_files: bool = True,
    ) -> PublishAttemptResult:
        """Build or execute a single biliup upload attempt. Never auto-retries."""
        command = self.build_upload_command(
            plan,
            cookie_file=cookie_file,
            workspace_dir=workspace_dir,
            is_only_self=is_only_self,
            extra_fields=extra_fields,
            line=line,
            limit=limit,
            check_files=check_files,
        )
        preview = self.preview_command(command, secrets=(str(cookie_file),))
        if dry_run:
            return PublishAttemptResult(status="dry_run", command=preview)

        try:
            result = self._exec(command, timeout_sec=timeout_sec)
        except FileNotFoundError:
            return PublishAttemptResult(
                status="uncertain",
                command=preview,
                reason="biliup executable was not found; verify installation and reconcile before retrying.",
            )
        except (subprocess.TimeoutExpired, OSError, TimeoutError, ConnectionError):
            return PublishAttemptResult(
                status="uncertain",
                command=preview,
                reason="Upload timed out or was interrupted; remote state is unknown. Reconcile before retrying.",
            )
        except Exception:
            return PublishAttemptResult(
                status="uncertain",
                command=preview,
                reason="Upload outcome is unknown due to a runtime error; reconcile before retrying.",
            )

        stdout, stderr = _read_streams(result)
        parsed: Any = None
        parsed_ok = False
        matches: list[dict[str, Any]] = []
        try:
            parsed = self._decode_json(stdout)
            parsed_ok = True
            if isinstance(parsed, dict):
                check_bili_response(parsed)
            matches = list(_iter_records(parsed))
        except HumanVerificationRequiredError:
            raise
        except BiliPublishError:
            matches = []

        identifiers = _extract_identifiers(matches[0]) if len(matches) == 1 else None
        if getattr(result, "returncode", 1) == 0 and identifiers is not None:
            aid, bvid = identifiers
            return PublishAttemptResult(
                status="succeeded",
                command=preview,
                bvid=bvid,
                aid=aid,
                remote_state="uploaded",
                matched_count=1,
            )

        # Only scan genuine diagnostic text for challenge markers so user content
        # (e.g. a video title mentioning "风控" or "captcha") never triggers false positives.
        diagnostics = stderr if parsed_ok else f"{stdout}\n{stderr}"
        if _CHALLENGE_RE.search(diagnostics):
            raise HumanVerificationRequiredError("biliup_challenge")

        return PublishAttemptResult(
            status="uncertain",
            command=preview,
            reason="Upload exit status or remote identifiers (aid/bvid) could not be verified; reconcile before retrying.",
            remote_state="unverified",
        )

    def list_archives(self, *, cookie_file: str | Path, timeout_sec: float | None = None) -> tuple[list[dict[str, Any]], bool]:
        """List uploaded archives via biliup list (handles JSON or TSV)."""
        stdout = self._run_read_command(
            self._base_args(cookie_file) + ["list", "--from-page", "1"],
            timeout_sec=timeout_sec,
        )
        cleaned = _ANSI_RE.sub("", stdout).strip("\r\n")
        if not cleaned:
            return [], True
        cleaned = "\n".join(line for line in cleaned.splitlines() if not re.fullmatch(
            r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\s+INFO biliup_cli::uploader: user: [^\t]*", line))
        if not cleaned:
            return [], False
        try:
            parsed = json.loads(cleaned)
        except ValueError:
            archives: list[dict[str, Any]] = []
            complete = True
            for line in cleaned.splitlines():
                columns = line.split("\t", 2)
                if len(columns) != 3 or not _BVID_RE.fullmatch(columns[0]):
                    complete = False
                    continue
                archives.append({"bvid": columns[0], "title": columns[1], "status_text": columns[2]})
            return archives, complete
        if isinstance(parsed, dict):
            check_bili_response(parsed)
        return _complete_archive_list(parsed)

    def show_archive(self, bvid_or_aid: str | int, *, cookie_file: str | Path, timeout_sec: float | None = None) -> Any:
        """Read archive detail via biliup show."""
        stdout = self._run_read_command(
            self._base_args(cookie_file) + ["show", str(bvid_or_aid)],
            timeout_sec=timeout_sec,
        )
        return redact_sensitive_data(self._decode_json(stdout), (str(cookie_file),))

    def _enrich_archive(self, archive: Mapping[str, Any], *, cookie_file: str | Path) -> dict[str, Any]:
        bvid = archive.get("bvid")
        if not isinstance(bvid, str) or not _BVID_RE.fullmatch(bvid):
            raise BiliPublishError("response", "Archive row is missing a valid bvid.")
        detail = self.show_archive(bvid, cookie_file=cookie_file)
        matches = [item for item in _iter_records(detail) if item.get("bvid") == bvid]
        if len(matches) != 1:
            raise BiliPublishError("response", "Archive detail did not return a single matching record.")
        enriched = {**archive, **matches[0]}
        if _normalize_title(enriched.get("title", "")) != _normalize_title(archive.get("title", "")):
            raise BiliPublishError("response", "Archive title changed between list and show readback.")
        return enriched

    def reconcile(
        self,
        expected_title: str,
        *,
        cookie_file: str | Path,
        source_url: str | None = None,
        since_unix: float | None = None,
        clock_skew_sec: float = 60.0,
    ) -> PublishAttemptResult:
        """Reconcile an uncertain upload against remote Bilibili readback.

        Safety policy:
        - A unique verified match recovers status='succeeded' with aid/bvid.
        - Absent, ambiguous, or failed readbacks stay status='uncertain' with
          retry_permitted=False because remote listings can lag and title/source
          matching is not a cryptographic proof of non-delivery.
        """
        target_title = _normalize_title(expected_title)
        try:
            archives, complete = self.list_archives(cookie_file=cookie_file)
        except HumanVerificationRequiredError:
            raise
        except BiliPublishError:
            return PublishAttemptResult(
                status="uncertain",
                remote_state="readback_failed",
                reason="Remote archive listing failed; upload fence remains closed.",
                retry_permitted=False,
            )

        candidates: list[dict[str, Any]] = []
        incomplete = False
        min_created = (since_unix - clock_skew_sec) if since_unix is not None else None

        for archive in _iter_records(archives):
            if _normalize_title(archive.get("title", "")) != target_title:
                continue
            needs_show = (
                _extract_identifiers(archive) is None
                or (source_url is not None and source_url != "" and "source" not in archive)
                or (min_created is not None and "ctime" not in archive and "pubdate" not in archive)
            )
            if needs_show:
                try:
                    archive = self._enrich_archive(archive, cookie_file=cookie_file)
                except HumanVerificationRequiredError:
                    raise
                except (BiliPublishError, KeyError):
                    incomplete = True
                    continue

            if source_url:
                if "source" not in archive:
                    incomplete = True
                    continue
                if str(archive["source"]).strip() != source_url.strip():
                    continue

            if min_created is not None:
                created = archive.get("ctime", archive.get("pubdate"))
                if not isinstance(created, (int, float)) or isinstance(created, bool):
                    incomplete = True
                    continue
                if float(created) < min_created:
                    continue

            if _extract_identifiers(archive) is not None:
                candidates.append(archive)
            else:
                incomplete = True

        if len(candidates) == 1 and not incomplete and complete:
            identifiers = _extract_identifiers(candidates[0])
            assert identifiers is not None
            aid, bvid = identifiers
            return PublishAttemptResult(
                status="succeeded",
                bvid=bvid,
                aid=aid,
                remote_state="found_unique",
                matched_count=1,
                reason="Recovered unique matching archive from remote readback.",
                retry_permitted=False,
            )

        if not candidates and not incomplete and complete:
            return PublishAttemptResult(
                status="uncertain",
                remote_state="not_found",
                matched_count=0,
                reason=(
                    "No matching archive was found in remote readback. Remote listing may lag; "
                    "verify in Bilibili Creator Center before explicitly authorizing --allow-retry."
                ),
                retry_permitted=False,
            )

        return PublishAttemptResult(
            status="uncertain",
            remote_state="ambiguous" if len(candidates) > 1 else "incomplete_readback",
            matched_count=len(candidates),
            reason="Remote matches are ambiguous or incomplete; upload fence remains closed.",
            retry_permitted=False,
        )
