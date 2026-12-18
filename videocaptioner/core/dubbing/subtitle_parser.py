"""Parse subtitle files into dubbing segments without corrupting normal prose."""

import json
import math
import re
from pathlib import Path
from typing import Any, Optional

from videocaptioner.core.asr.asr_data import ASRData

from .models import DubbingSegment

# Only square / lenticular brackets ([Alice], 【小明】) denote speaker tags;
# parentheses ((note), （补充）) are normal subtitle prose and must never be stripped.
_BRACKET_SPEAKER_RE = re.compile(
    r"^\s*[\[【](?P<speaker>[^\]】，。！？：；\r\n]{1,24})[\]】]\s*(?P<text>.+)$",
    re.S,
)
# Only a short single-token ASCII speaker identifier followed by ASCII ':' and whitespace
# (e.g. "Bob: Hi") is treated as a speaker prefix. Full-width Chinese '：' and multi-word/CJK
# clauses (e.g. "不能删除的对象：课程和课节。", "大家都在说：来点实战演示") are normal prose.
_COLON_SPEAKER_RE = re.compile(
    r"^\s*(?P<speaker>[A-Za-z][A-Za-z0-9_-]{0,19}):\s+(?P<text>.+)$",
    re.S,
)
_NON_SPEAKER_ASCII_PREFIXES = {
    "note",
    "tip",
    "warning",
    "caution",
    "error",
    "example",
    "http",
    "https",
    "step",
    "part",
    "chapter",
    "section",
    "url",
    "usage",
    "summary",
    "todo",
}


def load_dubbing_segments(path: str, *, text_track: str = "auto") -> list[DubbingSegment]:
    """Load SRT/ASS/VTT/JSON subtitles and extract explicit speaker labels safely.

    Supported explicit speaker label formats for plain subtitle files:

    - ``[Alice] Hello``
    - ``【小明】你好``
    - ``Alice: Hello`` (short single-token ASCII speaker name + ASCII colon)

    Normal Chinese/English prose containing ``：`` or ``(...)`` is preserved verbatim.
    When target/translated track is requested or detected in a bilingual file,
    missing translations raise ``ValueError`` instead of silently falling back to source text.
    """
    subtitle_path = Path(path)
    if subtitle_path.suffix.lower() == ".json":
        return _from_json(json.loads(subtitle_path.read_text(encoding="utf-8")), text_track)

    asr_data = ASRData.from_subtitle_file(path)
    has_second_track = any(bool(seg.translated_text and seg.translated_text.strip()) for seg in asr_data.segments)

    segments: list[DubbingSegment] = []
    for index, seg in enumerate(asr_data.segments, 1):
        raw_text, source_ref = _select_subtitle_tracks(
            seg.text,
            seg.translated_text,
            text_track,
            has_second_track=has_second_track,
            index=index,
        )
        speaker, text = split_speaker(raw_text)
        if text.strip():
            segments.append(
                DubbingSegment(
                    index=index,
                    start_ms=seg.start_time,
                    end_ms=seg.end_time,
                    speaker=speaker,
                    text=text.strip(),
                    source_text=source_ref.strip(),
                )
            )
    return segments


def split_speaker(text: str) -> tuple[str, str]:
    """Extract explicit speaker label from a subtitle line without truncating prose."""
    cleaned = text.strip()
    bracket_match = _BRACKET_SPEAKER_RE.match(cleaned)
    if bracket_match:
        speaker = bracket_match.group("speaker").strip()
        content = bracket_match.group("text").strip()
        if speaker and content:
            return speaker, content

    colon_match = _COLON_SPEAKER_RE.match(cleaned)
    if colon_match:
        speaker = colon_match.group("speaker").strip()
        content = colon_match.group("text").strip()
        if speaker and content and speaker.lower() not in _NON_SPEAKER_ASCII_PREFIXES:
            return speaker, content

    return "default", cleaned


def _select_subtitle_tracks(
    first_line: str,
    second_line: str,
    text_track: str,
    *,
    has_second_track: bool,
    index: int,
) -> tuple[str, str]:
    """Return ``(spoken_text, source_reference_text)`` for SRT/ASS/VTT segments."""
    first = (first_line or "").strip()
    second = (second_line or "").strip()

    if text_track in {"source", "original"}:
        return first, ""
    if text_track == "first":
        if not first:
            raise ValueError(f"Segment {index} has empty first subtitle track")
        return first, second if has_second_track else ""
    if text_track in {"target", "translated"}:
        if has_second_track:
            if not second:
                raise ValueError(
                    f"Segment {index} is missing target translation in bilingual subtitle"
                )
            return second, first
        if not first:
            raise ValueError(f"Segment {index} has empty target subtitle text")
        return first, ""
    if text_track == "second":
        if has_second_track:
            if not second:
                raise ValueError(
                    f"Segment {index} is missing second subtitle track in bilingual file"
                )
            return second, first
        return first, ""

    # auto: if bilingual SRT (ASRData.from_srt puts line 1 in text, line 2 in translated_text)
    if has_second_track:
        if not second:
            raise ValueError(
                f"Segment {index} is missing translated track in bilingual subtitle"
            )
        return second, first
    return first, ""


def _extract_provenance(item: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Loose-read optional L3 provenance fields; ignore missing or invalid values."""
    provenance: dict[str, Any] = {}

    value = item.get("utterance_id")
    if isinstance(value, str):
        if value.strip():
            provenance["utterance_id"] = value
    elif isinstance(value, int) and not isinstance(value, bool):
        provenance["utterance_id"] = value

    value = item.get("display_cue_ids")
    if isinstance(value, list):
        cue_ids = [
            entry
            for entry in value
            if (isinstance(entry, str) and entry.strip())
            or (isinstance(entry, int) and not isinstance(entry, bool))
        ]
        if cue_ids:
            provenance["display_cue_ids"] = cue_ids

    value = item.get("raw_subtitle")
    if isinstance(value, str) and value.strip():
        provenance["raw_subtitle"] = value

    value = item.get("vad_silence_after_ms")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            if math.isfinite(value) and value >= 0:
                provenance["vad_silence_after_ms"] = value
        except (OverflowError, TypeError):
            pass

    value = item.get("is_sentence_end")
    if isinstance(value, bool):
        provenance["is_sentence_end"] = value

    value = item.get("projection_status")
    if isinstance(value, str) and value.strip():
        provenance["projection_status"] = value

    value = item.get("optimized_word_map")
    if isinstance(value, (dict, list)):
        provenance["optimized_word_map"] = value

    for key in ("timing_clock", "timing_state", "vad_boundary_policy"):
        value = item.get(key)
        if isinstance(value, str):
            if value.strip():
                provenance[key] = value
        elif isinstance(value, (dict, list)) and value:
            provenance[key] = value

    return provenance or None


def _from_json(data: Any, text_track: str) -> list[DubbingSegment]:
    if isinstance(data, dict):
        items = [
            data[k]
            for k in sorted(data.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))
        ]
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError("Dubbing JSON must be an object or array")

    valid_dicts = [item for item in items if isinstance(item, dict)]
    has_any_translated_field = any(
        bool(str(item.get("translated_text") or item.get("translated_subtitle") or "").strip())
        for item in valid_dicts
    )

    segments: list[DubbingSegment] = []
    for index, item in enumerate(items, 1):
        if not isinstance(item, dict):
            continue
        seg_idx = int(item.get("index") or index)
        original = str(item.get("text") or item.get("original_subtitle") or "").strip()
        translated = str(item.get("translated_text") or item.get("translated_subtitle") or "").strip()
        source_ref = str(item.get("source_text") or item.get("original_subtitle") or "").strip()

        if text_track in {"source", "original", "first"}:
            if not original:
                raise ValueError(f"JSON segment {seg_idx} has empty source text")
            raw_text = original
            src_out = ""
        elif text_track in {"target", "translated"}:
            if has_any_translated_field or "translated_subtitle" in item or "translated_text" in item:
                if not translated:
                    raise ValueError(
                        f"JSON segment {seg_idx} is missing translated text; refusing to fall back to source text"
                    )
                raw_text = translated
                src_out = original if original != translated else ""
            else:
                if not original:
                    raise ValueError(f"JSON segment {seg_idx} has empty text")
                raw_text = original
                src_out = source_ref if source_ref != raw_text else ""
        else:
            # auto / second
            if has_any_translated_field:
                if not translated:
                    raise ValueError(
                        f"JSON segment {seg_idx} has empty translation in translated dataset; refusing to fall back to source text"
                    )
                raw_text = translated
                src_out = original if original != translated else ""
            else:
                if not original:
                    raise ValueError(f"JSON segment {seg_idx} has empty text")
                raw_text = original
                src_out = source_ref if source_ref != raw_text else ""

        explicit_speaker = str(item.get("speaker") or "").strip()
        if explicit_speaker:
            speaker = explicit_speaker
            text = raw_text
        else:
            speaker, text = split_speaker(raw_text)

        if not text:
            raise ValueError(f"JSON segment {seg_idx} resolved to empty spoken text")

        segments.append(
            DubbingSegment(
                index=seg_idx,
                start_ms=int(item["start_time"]),
                end_ms=int(item["end_time"]),
                speaker=speaker or "default",
                text=text,
                source_text=src_out,
                provenance=_extract_provenance(item),
            )
        )
    return segments
