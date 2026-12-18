"""Read-only acoustic speech-activity and boundary silence track.

Provides a lightweight, zero-ONNX-import contract for sharing VAD speech/silence
intervals across upstream L4 utterance grouping and downstream timing consumers:

- Prefers reusing existing Parakeet-v3 report VAD (`vad.raw_speech_intervals_samples`)
  without re-running Silero ONNX inference.
- Accepts any boolean frame mask (e.g. Silero 32ms frames) via ``from_speech_mask``.
- Provides a deterministic ``unavailable()`` fallback when VAD data is absent.

Boundary silence policy (empirically calibrated in Verification A):
- Search neighborhood around a boundary ``(left_end_ms, right_start_ms)`` is
  ``[max(0, left_end_ms - boundary_lookback_ms), right_start_ms + boundary_lookahead_ms]``
  (defaults: 160ms lookback, 160ms lookahead, matching ``pause_aware.py``).
- Default mode ``full_contiguous_silence`` reports the FULL duration (ms) of the
  longest contiguous non-speech interval overlapping that neighborhood, rather than
  clipping it to the 320ms search window (which would under-report 250-380ms pauses
  straddling the window edge).
- Semantics of ``boundary_silence_ms``:
  - ``None`` (JSON ``null``): VAD track is unavailable.
  - ``0``: continuous speech spans the boundary neighborhood (no silence).
  - ``> 0``: longest contiguous non-speech duration (ms).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

VAD_BOUNDARY_LOOKBACK_MS = 160
VAD_BOUNDARY_LOOKAHEAD_MS = 160
VAD_DEFAULT_FRAME_MS = 32.0
VAD_DEFAULT_SAMPLE_RATE = 16000

SilenceBoundaryMode = Literal["full_contiguous_silence", "window_clipped"]


def _merge_sorted_intervals(
    intervals: Iterable[Tuple[int, int]],
) -> Tuple[Tuple[int, int], ...]:
    cleaned = sorted(
        (max(0, int(s)), max(0, int(e))) for s, e in intervals if int(e) > int(s)
    )
    if not cleaned:
        return ()
    merged: List[Tuple[int, int]] = [cleaned[0]]
    for start, end in cleaned[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return tuple(merged)


def _derive_silences(
    speech_intervals_ms: Tuple[Tuple[int, int], ...],
    total_duration_ms: Optional[int] = None,
) -> Tuple[Tuple[int, int], ...]:
    if not speech_intervals_ms:
        return ()
    silences: List[Tuple[int, int]] = []
    if speech_intervals_ms[0][0] > 0:
        silences.append((0, speech_intervals_ms[0][0]))
    for (_, prev_end), (next_start, _) in zip(
        speech_intervals_ms, speech_intervals_ms[1:]
    ):
        if next_start > prev_end:
            silences.append((prev_end, next_start))
    if total_duration_ms is not None and total_duration_ms > speech_intervals_ms[-1][1]:
        silences.append((speech_intervals_ms[-1][1], int(total_duration_ms)))
    return tuple(silences)


@dataclass(frozen=True)
class SpeechActivityTrack:
    """Immutable acoustic speech/silence interval track on the raw source audio clock."""

    speech_intervals_ms: Tuple[Tuple[int, int], ...]
    silence_intervals_ms: Tuple[Tuple[int, int], ...]
    source: str = "unavailable"
    frame_ms: float = VAD_DEFAULT_FRAME_MS
    sample_rate: int = VAD_DEFAULT_SAMPLE_RATE
    boundary_lookback_ms: int = VAD_BOUNDARY_LOOKBACK_MS
    boundary_lookahead_ms: int = VAD_BOUNDARY_LOOKAHEAD_MS
    boundary_mode: SilenceBoundaryMode = "full_contiguous_silence"

    @property
    def available(self) -> bool:
        return self.source != "unavailable"

    @classmethod
    def unavailable(cls) -> "SpeechActivityTrack":
        return cls(speech_intervals_ms=(), silence_intervals_ms=(), source="unavailable")

    @classmethod
    def from_speech_intervals_samples(
        cls,
        intervals: Sequence[Sequence[int]],
        *,
        sample_rate: int = VAD_DEFAULT_SAMPLE_RATE,
        frame_samples: int = 512,
        total_samples: Optional[int] = None,
        source: str = "parakeet_report",
    ) -> "SpeechActivityTrack":
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        scale = 1000.0 / float(sample_rate)
        speech_ms = _merge_sorted_intervals(
            (int(round(int(pair[0]) * scale)), int(round(int(pair[1]) * scale)))
            for pair in intervals
            if len(pair) >= 2
        )
        total_ms = (
            int(round(total_samples * scale)) if total_samples is not None else None
        )
        silences_ms = _derive_silences(speech_ms, total_duration_ms=total_ms)
        frame_ms = (
            1000.0 * float(frame_samples) / float(sample_rate)
            if frame_samples > 0
            else VAD_DEFAULT_FRAME_MS
        )
        return cls(
            speech_intervals_ms=speech_ms,
            silence_intervals_ms=silences_ms,
            source=source,
            frame_ms=frame_ms,
            sample_rate=sample_rate,
        )

    @classmethod
    def from_speech_mask(
        cls,
        speech_mask: Sequence[bool],
        *,
        frame_ms: float = VAD_DEFAULT_FRAME_MS,
        source: str = "speech_mask",
    ) -> "SpeechActivityTrack":
        if frame_ms <= 0:
            raise ValueError("frame_ms must be positive")
        raw_speech: List[Tuple[int, int]] = []
        run_start: Optional[int] = None
        for idx, is_speech in enumerate(speech_mask):
            active = bool(is_speech)
            if active and run_start is None:
                run_start = idx
            elif not active and run_start is not None:
                raw_speech.append(
                    (
                        int(round(run_start * frame_ms)),
                        int(round(idx * frame_ms)),
                    )
                )
                run_start = None
        if run_start is not None:
            raw_speech.append(
                (
                    int(round(run_start * frame_ms)),
                    int(round(len(speech_mask) * frame_ms)),
                )
            )
        speech_ms = _merge_sorted_intervals(raw_speech)
        total_ms = int(round(len(speech_mask) * frame_ms))
        silences_ms = _derive_silences(speech_ms, total_duration_ms=total_ms)
        return cls(
            speech_intervals_ms=speech_ms,
            silence_intervals_ms=silences_ms,
            source=source,
            frame_ms=float(frame_ms),
        )

    @classmethod
    def from_parakeet_report(
        cls, report_path: Union[str, Path]
    ) -> "SpeechActivityTrack":
        """Load VAD intervals from an existing ``*.parakeet.json`` sidecar safely.

        Returns ``SpeechActivityTrack.unavailable()`` when the file is missing,
        malformed, or VAD was disabled in the report.
        """
        path = Path(report_path)
        if not path.is_file():
            return cls.unavailable()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return cls.unavailable()
        if not isinstance(payload, dict):
            return cls.unavailable()
        vad = payload.get("vad")
        if not isinstance(vad, dict) or not vad.get("enabled"):
            return cls.unavailable()
        intervals = vad.get("raw_speech_intervals_samples")
        if not isinstance(intervals, list) or not intervals:
            return cls.unavailable()
        frame_samples = int(vad.get("frame_samples") or 512)
        total_samples = payload.get("input_samples_processed")
        total_samples_int = (
            int(total_samples)
            if isinstance(total_samples, (int, float)) and total_samples > 0
            else None
        )
        return cls.from_speech_intervals_samples(
            intervals,
            sample_rate=VAD_DEFAULT_SAMPLE_RATE,
            frame_samples=frame_samples,
            total_samples=total_samples_int,
            source="parakeet_report",
        )

    def _longest_boundary_silence(
        self,
        left_end_ms: int,
        right_start_ms: int,
        *,
        lookback_ms: int,
        lookahead_ms: int,
        mode: SilenceBoundaryMode,
    ) -> Optional[Tuple[int, int, int]]:
        """Return ``(duration_ms, silence_start_ms, silence_end_ms)`` for the longest
        contiguous non-speech interval overlapping the boundary neighborhood, or ``None``
        when continuous speech spans the neighborhood."""
        lo = max(0, int(left_end_ms) - lookback_ms)
        hi = max(lo, int(right_start_ms) + lookahead_ms)

        best_dur = 0
        best_span: Optional[Tuple[int, int, int]] = None
        for s_ms, e_ms in self.silence_intervals_ms:
            if e_ms < lo:
                continue
            if s_ms > hi:
                break
            if mode == "window_clipped":
                dur = max(0, min(hi, e_ms) - max(lo, s_ms))
            else:
                dur = max(0, e_ms - s_ms)
            if dur > best_dur:
                best_dur = dur
                best_span = (int(dur), int(s_ms), int(e_ms))
        return best_span

    def boundary_silence_ms(
        self,
        left_end_ms: int,
        right_start_ms: int,
        *,
        lookback_ms: Optional[int] = None,
        lookahead_ms: Optional[int] = None,
        mode: Optional[SilenceBoundaryMode] = None,
    ) -> Optional[int]:
        """Return boundary silence duration (ms), ``0`` for continuous speech, or ``None`` if unavailable."""
        if not self.available:
            return None
        lb = self.boundary_lookback_ms if lookback_ms is None else max(0, int(lookback_ms))
        la = self.boundary_lookahead_ms if lookahead_ms is None else max(0, int(lookahead_ms))
        span = self._longest_boundary_silence(
            left_end_ms,
            right_start_ms,
            lookback_ms=lb,
            lookahead_ms=la,
            mode=mode or self.boundary_mode,
        )
        return 0 if span is None else span[0]

    def boundary_silence_span_ms(
        self,
        left_end_ms: int,
        right_start_ms: int,
        *,
        lookback_ms: Optional[int] = None,
        lookahead_ms: Optional[int] = None,
        mode: Optional[SilenceBoundaryMode] = None,
    ) -> Optional[Tuple[int, int, int]]:
        """Return ``(duration_ms, silence_start_ms, silence_end_ms)`` for the boundary, or ``None``.

        ``None`` means either the VAD track is unavailable or continuous speech spans the
        boundary neighborhood (duration ``0`` in :meth:`boundary_silence_ms`). Callers that
        need to de-duplicate repeated attributions of one acoustic silence to several nearby
        word boundaries use ``(silence_start_ms, silence_end_ms)`` as the interval identity.
        """
        if not self.available:
            return None
        lb = self.boundary_lookback_ms if lookback_ms is None else max(0, int(lookback_ms))
        la = self.boundary_lookahead_ms if lookahead_ms is None else max(0, int(lookahead_ms))
        return self._longest_boundary_silence(
            left_end_ms,
            right_start_ms,
            lookback_ms=lb,
            lookahead_ms=la,
            mode=mode or self.boundary_mode,
        )

    def internal_silences_ms(
        self,
        start_ms: int,
        end_ms: int,
        *,
        min_silence_ms: int = 200,
        edge_margin_ms: int = 250,
    ) -> List[Tuple[int, int, int]]:
        """Return ``(silence_start_ms, silence_end_ms, duration_ms)`` strictly inside ``[start_ms, end_ms]``."""
        if not self.available:
            return []
        lo = int(start_ms) + max(0, int(edge_margin_ms))
        hi = int(end_ms) - max(0, int(edge_margin_ms))
        if hi <= lo:
            return []
        out: List[Tuple[int, int, int]] = []
        for s_ms, e_ms in self.silence_intervals_ms:
            if e_ms <= lo:
                continue
            if s_ms >= hi:
                break
            dur = e_ms - s_ms
            if dur >= min_silence_ms:
                out.append((s_ms, e_ms, dur))
        return out

    def policy_dict(self) -> Dict[str, Any]:
        """Return explicit schema v2 metadata describing the boundary silence policy."""
        return {
            "source": self.source,
            "mode": self.boundary_mode,
            "boundary_lookback_ms": self.boundary_lookback_ms,
            "boundary_lookahead_ms": self.boundary_lookahead_ms,
            "frame_ms": self.frame_ms,
            "time_unit": "ms",
            "null_meaning": "vad_unavailable",
            "zero_meaning": "continuous_speech",
        }


def find_parakeet_report_for_subtitle(
    subtitle_path: Union[str, Path],
) -> Optional[Path]:
    """Locate a canonical sibling ``*.parakeet.json`` report for a subtitle file."""
    sub = Path(subtitle_path)
    parent = sub.parent
    candidates = [
        sub.with_suffix(".parakeet.json"),
        parent / f"{sub.stem}.parakeet.json",
        parent / "source.parakeet.json",
        parent / "raw_asr.parakeet.json",
    ]
    seen: set[Path] = set()
    for cand in candidates:
        resolved = cand.resolve() if cand.exists() else cand
        if resolved in seen:
            continue
        seen.add(resolved)
        if cand.is_file():
            return cand
    return None
