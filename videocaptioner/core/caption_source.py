"""Production caption gate shared by CLI, GUI and batch workflows.

A downloaded manual track is a candidate, not an authorship/quality certificate.
Only a reviewed file bound to the exact media and subtitle bytes bypasses ASR.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from videocaptioner.core.asr.asr_data import ASRData


@dataclass(frozen=True)
class CaptionSource:
    kind: str
    subtitle: Path | None = None
    reason: str = "No qualified author subtitle; use configured ASR"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_review_path(media: Path) -> Path:
    return media.with_suffix(".caption-source.json")


def manual_caption_options(info: dict[str, Any], language: str | None = None) -> dict[str, Any]:
    """Request only original-language manual candidates, never automatic tracks."""
    source_language = (language or info.get("language") or "").lower()
    base = source_language.split("-")[0]
    manual = info.get("subtitles") or {}
    tracks = [code for code in manual if code.lower() == source_language or code.lower() == base]
    # Exact language first. Regional fallback is allowed only within the same language.
    if not tracks and base and base != "auto":
        tracks = [code for code in manual if code.lower().startswith(base + "-")]
    tracks = sorted(tracks, key=lambda code: (code.lower() != source_language, code.lower() != base, code))[:1]
    return {"writeautomaticsub": False, "writesubtitles": bool(tracks),
            "subtitleslangs": tracks, "subtitlesformat": "vtt/srt/best"}


def media_duration_ms(media: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(media)],
        capture_output=True, text=True, encoding="utf-8", check=True, timeout=30,
    )
    duration = float(json.loads(result.stdout)["format"]["duration"]) * 1000
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Cannot validate video duration")
    return duration


def _validate_subtitle(subtitle: Path, duration: float) -> ASRData:
    # Inspect raw blocks before ASRData's permissive parser can skip/sort them.
    if subtitle.suffix.lower() not in {".srt", ".vtt"}:
        raise ValueError("Reviewed author subtitle must be SRT or VTT")
    content = subtitle.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    timestamp = r"(?:\d{2,}:)?\d{2}:\d{2}[.,]\d{3}"
    timing = re.compile(rf"^({timestamp})\s+-->\s+({timestamp})(?:\s+.*)?$")
    raw_windows = []
    for block in re.split(r"\n\s*\n", content.strip()):
        lines = block.strip().splitlines()
        if not lines:
            continue
        if subtitle.suffix.lower() == ".vtt" and (
            lines[0].startswith("WEBVTT") or lines[0] in {"STYLE", "REGION"}
            or lines[0] == "NOTE" or lines[0].startswith("NOTE ")
        ):
            continue
        time_index = 0 if "-->" in lines[0] else 1
        match = timing.fullmatch(lines[time_index]) if len(lines) > time_index else None
        if match is None or not "\n".join(lines[time_index + 1:]).strip():
            raise ValueError("Author subtitle has malformed or empty cue blocks")
        def milliseconds(value: str) -> int:
            parts = value.replace(",", ".").split(":")
            seconds, ms = parts[-1].split(".")
            minutes = int(parts[-2])
            if minutes >= 60 or int(seconds) >= 60:
                raise ValueError("Author subtitle has invalid timestamps")
            hours = int(parts[0]) if len(parts) == 3 else 0
            return hours * 3600000 + minutes * 60000 + int(seconds) * 1000 + int(ms)
        start, end = map(milliseconds, match.groups())
        if start < 0 or end <= start or (raw_windows and start < raw_windows[-1][0]) or end > duration + 100:
            raise ValueError("Author subtitle timestamps exceed video duration or are out of order")
        raw_windows.append((start, end))
    data = ASRData.from_subtitle_file(str(subtitle))
    if not raw_windows or len(data.segments) != len(raw_windows):
        raise ValueError("Author subtitle parser lost cue content")
    if [(cue.start_time, cue.end_time) for cue in data.segments] != raw_windows:
        raise ValueError("Author subtitle parser changed cue timestamps")
    return data


def write_author_review(media: Path, subtitle: Path, *, language: str,
                        authorship_evidence: str, quality_evidence: str,
                        output: Path | None = None) -> Path:
    """Record an explicit authorship and full-text/source-speech review.

    This records the caller's review, not an automated claim that a manual track
    is author-made. Review only a clean working copy; keep downloaded originals.
    """
    media, subtitle = media.resolve(), subtitle.resolve()
    if not language.strip() or language.lower() == "auto":
        raise ValueError("Specify the reviewed source language")
    if not authorship_evidence.strip() or not quality_evidence.strip():
        raise ValueError("Authorship and quality evidence are required")
    _validate_subtitle(subtitle, media_duration_ms(media))
    record = {"schema_version": 1, "source_type": "author_subtitle",
              "media": str(media), "media_sha256": file_sha256(media),
              "subtitle": str(subtitle), "subtitle_sha256": file_sha256(subtitle),
              "language": language, "authorship_evidence": authorship_evidence.strip(),
              "quality_evidence": quality_evidence.strip()}
    target = (output or default_review_path(media)).resolve()
    if target in {media, subtitle}:
        raise ValueError("Review must not overwrite media or subtitle")
    target.parent.mkdir(parents=True, exist_ok=True)
    # An existing review must be inspected/removed explicitly, never silently replaced.
    with target.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
    return target


def select_caption_source(media: Path, review: Path | None = None, *,
                          language: str | None = None) -> CaptionSource:
    """Fail closed to ASR on missing, unknown, stale or invalid provenance."""
    media = media.resolve()
    review = review or default_review_path(media)
    if not review.exists():
        return CaptionSource("asr")
    try:
        record = json.loads(review.read_text(encoding="utf-8"))
        if record.get("schema_version") != 1 or record.get("source_type") != "author_subtitle":
            raise ValueError("Not a qualified author-subtitle record")
        for key in ("authorship_evidence", "quality_evidence", "language"):
            if not isinstance(record.get(key), str) or not record[key].strip():
                raise ValueError("Missing source review evidence")
        if record["language"].lower() == "auto":
            raise ValueError("Unknown source language")
        if language and language != "auto" and language.lower().split("-")[0] != record["language"].lower().split("-")[0]:
            raise ValueError("Reviewed source language differs from requested language")
        subtitle = Path(record["subtitle"]).resolve()
        if Path(record["media"]).resolve() != media or record["media_sha256"] != file_sha256(media):
            raise ValueError("Media does not match the reviewed source")
        if record["subtitle_sha256"] != file_sha256(subtitle):
            raise ValueError("Subtitle does not match the reviewed source")
        _validate_subtitle(subtitle, media_duration_ms(media))
        return CaptionSource("author_subtitle", subtitle, "Qualified author subtitle; exact media/text hashes verified")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError):
        return CaptionSource("asr", reason="Source review invalid or stale; use configured ASR")
