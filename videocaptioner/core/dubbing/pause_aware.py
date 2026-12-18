"""Pause-aware source timing and phrase-group barrier helpers.

The module is deliberately independent of TTS and pipeline state.  It can use
Silero VAD through ONNX Runtime when a local model is supplied, and otherwise
falls back to a deterministic NumPy RMS energy detector.
"""

from __future__ import annotations

import importlib.util
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .models import DubbingSegment

_SAMPLE_RATE = 16000
_SILERO_FRAME_SAMPLES = 512


@dataclass
class PauseRefineStats:
    segments_total: int
    segments_trimmed_end: int
    segments_trimmed_start: int
    reclaimed_trailing_ms: int
    reclaimed_leading_ms: int
    method: str


def _load_pcm_16k(media_path: str | Path) -> np.ndarray:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(media_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(_SAMPLE_RATE),
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32)


def _run_silero_vad(
    pcm: np.ndarray,
    vad_model_path: Path,
    *,
    threshold: float = 0.5,
) -> np.ndarray:
    import onnxruntime as ort

    session = ort.InferenceSession(
        str(vad_model_path), providers=["CPUExecutionProvider"]
    )
    inputs = {item.name: item for item in session.get_inputs()}
    sr = (
        np.array(_SAMPLE_RATE, dtype=np.int64)
        if not inputs["sr"].shape
        else np.array([_SAMPLE_RATE], dtype=np.int64)
    )
    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros(64, dtype=np.float32)
    frame_count = (len(pcm) + _SILERO_FRAME_SAMPLES - 1) // _SILERO_FRAME_SAMPLES
    mask = np.zeros(frame_count, dtype=bool)
    for index in range(frame_count):
        offset = index * _SILERO_FRAME_SAMPLES
        piece = pcm[offset : offset + _SILERO_FRAME_SAMPLES]
        if len(piece) < _SILERO_FRAME_SAMPLES:
            piece = np.pad(piece, (0, _SILERO_FRAME_SAMPLES - len(piece)))
        outputs = session.run(
            ["output", "stateN"],
            {
                "input": np.concatenate((context, piece))[None, :],
                "state": state,
                "sr": sr,
            },
        )
        probability = float(np.asarray(outputs[0]).reshape(-1)[0])
        state = outputs[1]
        context = piece[-64:]
        mask[index] = probability >= threshold
    return mask


def _run_energy_vad(pcm: np.ndarray, *, frame_ms: float = 32.0) -> np.ndarray:
    if len(pcm) == 0:
        return np.zeros(0, dtype=bool)
    frame_samples = max(1, int(round(_SAMPLE_RATE * frame_ms / 1000.0)))
    frame_count = (len(pcm) + frame_samples - 1) // frame_samples
    padded = np.pad(pcm, (0, frame_count * frame_samples - len(pcm)))
    frames = padded.reshape(frame_count, frame_samples).astype(np.float64)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak = float(np.max(rms))
    if peak <= 1e-7:
        return np.zeros(frame_count, dtype=bool)
    noise_floor = float(np.percentile(rms, 15))
    loud_reference = float(np.percentile(rms, 95))
    adaptive_threshold = max(noise_floor * 2.5, loud_reference * 0.08, 1e-4)
    return rms >= adaptive_threshold


def resolve_vad_method(vad_model_path: Optional[str | Path] = None) -> str:
    """Return the VAD backend that will actually be used for a media file."""
    if vad_model_path:
        model = Path(vad_model_path)
        if model.exists() and model.is_file():
            if importlib.util.find_spec("onnxruntime") is not None:
                return "silero_vad"
    return "energy_vad"


def extract_source_speech_mask(
    media_path: str | Path,
    *,
    vad_model_path: Optional[str | Path] = None,
    threshold: float = 0.5,
    frame_ms: float = 32.0,
) -> tuple[np.ndarray, float]:
    """Extract a boolean speech-activity mask for a source media file."""
    if frame_ms <= 0:
        raise ValueError("frame_ms must be positive")
    pcm = _load_pcm_16k(media_path)
    model = Path(vad_model_path) if vad_model_path else None
    if model is not None and model.exists() and model.is_file():
        try:
            return (
                _run_silero_vad(pcm, model, threshold=threshold),
                1000.0 * _SILERO_FRAME_SAMPLES / _SAMPLE_RATE,
            )
        except ImportError:
            pass
    return _run_energy_vad(pcm, frame_ms=frame_ms), float(frame_ms)


def refine_segments_with_speech_mask(
    segments: list[DubbingSegment],
    speech_mask: np.ndarray,
    *,
    frame_ms: float = 32.0,
    tail_pad_ms: int = 120,
    lead_pad_ms: int = 80,
    min_trim_end_ms: int = 200,
    min_trim_start_ms: int = 300,
    min_segment_ms: int = 250,
    method: str = "silero_vad",
) -> PauseRefineStats:
    """Conservatively trim trailing and leading silence from subtitle segments.

    Segments without any detected speech frames are left untouched so quiet or
    whispered speech is never discarded.  Trimming only moves segment bounds
    inward, which preserves non-overlap for originally non-overlapping input.
    """
    if frame_ms <= 0:
        raise ValueError("frame_ms must be positive")
    mask = np.asarray(speech_mask, dtype=bool)
    trimmed_end = 0
    trimmed_start = 0
    reclaimed_trailing = 0
    reclaimed_leading = 0
    for segment in segments:
        start_ms = int(segment.start_ms)
        end_ms = int(segment.end_ms)
        if end_ms <= start_ms:
            continue
        start_idx = max(0, int(math.floor(start_ms / frame_ms)))
        end_idx = min(len(mask), int(math.ceil(end_ms / frame_ms)))
        if start_idx >= end_idx:
            continue
        active = mask[start_idx:end_idx]
        if not np.any(active):
            continue
        active_indices = np.flatnonzero(active)
        first_true_idx = start_idx + int(active_indices[0])
        last_true_idx = start_idx + int(active_indices[-1])
        first_speech_start_ms = first_true_idx * frame_ms
        last_speech_end_ms = (last_true_idx + 1) * frame_ms

        new_end = end_ms
        candidate_end = min(end_ms, int(round(last_speech_end_ms)) + tail_pad_ms)
        if (
            end_ms - candidate_end >= min_trim_end_ms
            and candidate_end - start_ms >= min_segment_ms
        ):
            new_end = candidate_end
            reclaimed_trailing += end_ms - new_end
            trimmed_end += 1

        new_start = start_ms
        candidate_start = max(start_ms, int(round(first_speech_start_ms)) - lead_pad_ms)
        if (
            candidate_start - start_ms >= min_trim_start_ms
            and new_end - candidate_start >= min_segment_ms
        ):
            new_start = candidate_start
            reclaimed_leading += new_start - start_ms
            trimmed_start += 1

        if new_start < new_end:
            segment.start_ms = int(new_start)
            segment.end_ms = int(new_end)

    return PauseRefineStats(
        segments_total=len(segments),
        segments_trimmed_end=trimmed_end,
        segments_trimmed_start=trimmed_start,
        reclaimed_trailing_ms=reclaimed_trailing,
        reclaimed_leading_ms=reclaimed_leading,
        method=method,
    )


def compute_adaptive_pause_gap_ms(
    segments: Sequence[DubbingSegment],
    *,
    min_gap_ms: int = 220,
    max_gap_ms: int = 420,
    default_gap_ms: int = 350,
) -> int:
    """Estimate a bounded phrase-break threshold from observed source pauses."""
    gaps = [
        int(following.start_ms) - int(current.end_ms)
        for current, following in zip(segments, segments[1:])
    ]
    usable = [gap for gap in gaps if gap >= 80]
    if len(usable) < 10:
        return int(default_gap_ms)
    median_gap = float(np.percentile(np.asarray(usable, dtype=np.float64), 50))
    return int(round(min(max(median_gap, min_gap_ms), max_gap_ms)))


def longest_boundary_silence_ms(
    speech_mask: np.ndarray,
    left_end_ms: int,
    right_start_ms: int,
    *,
    frame_ms: float = 32.0,
    boundary_lookback_ms: int = 160,
    boundary_lookahead_ms: int = 160,
) -> float:
    """Return the longest contiguous non-speech run (ms) across a segment boundary."""
    if frame_ms <= 0:
        raise ValueError("frame_ms must be positive")
    mask = np.asarray(speech_mask, dtype=bool)
    if len(mask) == 0:
        return 0.0
    region_start_ms = max(0, int(left_end_ms) - boundary_lookback_ms)
    region_end_ms = int(right_start_ms) + boundary_lookahead_ms
    if region_end_ms <= region_start_ms:
        return 0.0
    start_idx = max(0, int(math.floor(region_start_ms / frame_ms)))
    end_idx = min(len(mask), int(math.ceil(region_end_ms / frame_ms)))
    if start_idx >= end_idx:
        return 0.0
    region = mask[start_idx:end_idx]
    longest = 0
    current = 0
    for is_speech in region:
        if not bool(is_speech):
            current += 1
            if current > longest:
                longest = current
        else:
            current = 0
    return float(longest * frame_ms)


def has_acoustic_silence_barrier(
    speech_mask: np.ndarray,
    left_end_ms: int,
    right_start_ms: int,
    *,
    frame_ms: float = 32.0,
    min_silence_ms: int = 380,
    boundary_lookback_ms: int = 160,
    boundary_lookahead_ms: int = 160,
) -> bool:
    """Return True when the boundary region contains a contiguous silence run."""
    return (
        longest_boundary_silence_ms(
            speech_mask,
            left_end_ms,
            right_start_ms,
            frame_ms=frame_ms,
            boundary_lookback_ms=boundary_lookback_ms,
            boundary_lookahead_ms=boundary_lookahead_ms,
        )
        >= min_silence_ms
    )
