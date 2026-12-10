"""Choose pause boundaries while retaining every sample of the input audio."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AudioChunk:
    start_sample: int
    end_sample: int
    boundary_reason: str


def plan_chunks(
    total_samples: int,
    speech_intervals: list[tuple[int, int]],
    *,
    sample_rate: int = 16000,
    max_chunk_seconds: float = 30,
    min_chunk_seconds: float = 5,
    search_window_seconds: float = 5,
    min_silence_ms: int = 300,
    padding_ms: int = 100,
) -> list[AudioChunk]:
    """Return continuous, nonoverlapping chunks; speech intervals never filter audio."""
    if max_chunk_seconds <= 0 or sample_rate <= 0:
        raise ValueError("Chunk maximum and sample rate must be positive")
    if not 0 < min_chunk_seconds <= max_chunk_seconds:
        raise ValueError("Chunk minimum must be positive and at most the maximum")
    if total_samples < 0 or search_window_seconds < 0 or min_silence_ms < 0 or padding_ms < 0:
        raise ValueError("Sample count and pause settings must be nonnegative")
    maximum = max(1, round(max_chunk_seconds * sample_rate))
    minimum = max(1, round(min_chunk_seconds * sample_rate))
    search = round(search_window_seconds * sample_rate)
    pause = round(min_silence_ms * sample_rate / 1000)
    padding = round(padding_ms * sample_rate / 1000)
    speech: list[tuple[int, int]] = []
    for start, end in sorted(speech_intervals):
        a, b = max(0, start - padding), min(total_samples, end + padding)
        if b <= a:
            continue
        if speech and a - speech[-1][1] < pause:
            speech[-1] = speech[-1][0], max(b, speech[-1][1])
        else:
            speech.append((a, b))
    silence: list[tuple[int, int]] = []
    previous = 0
    for a, b in speech:
        if a > previous:
            silence.append((previous, a))
        previous = max(previous, b)
    if previous < total_samples:
        silence.append((previous, total_samples))

    chunks: list[AudioChunk] = []
    cursor = 0
    while cursor < total_samples:
        target = min(cursor + maximum, total_samples)
        reason = "end_of_input" if target == total_samples else "hard_limit_no_pause"
        boundary = target
        if target < total_samples:
            left = max(cursor + minimum, target - search)
            candidates = []
            for a, b in silence:
                begin, finish = max(left, a), min(target, b)
                if finish - begin >= pause:
                    candidates.append((begin + finish) // 2)
            if candidates:
                boundary = max(candidates)
                reason = "vad_pause"
            if 0 < total_samples - boundary < minimum:
                reserve = total_samples - minimum
                if reserve > cursor:
                    boundary = min(boundary, reserve)
                    reason += "+short_tail_reserved"
        if boundary <= cursor:
            raise ValueError("Chunk plan cannot advance with these limits")
        chunks.append(AudioChunk(cursor, boundary, reason))
        cursor = boundary
    return chunks


def fit_word_timings(
    words: list[dict], duration_ms: int, *, tail_ms: int = 400, offset_ms: int = 0
) -> list[dict]:
    """Preserve words/raw predictions and provide bounded positive-duration intervals.

    TDT supplies starts, not acoustic ends. Ends are limited by the next word and
    a configurable tail after the last subword start. Same-frame starts receive
    one-millisecond ordering; every adjustment remains visible in the result.
    """
    if duration_ms < len(words) or tail_ms < 1:
        raise ValueError("Cannot allocate positive word intervals within the available timeline")
    starts = []
    previous = -1
    for i, word in enumerate(words):
        raw = round(word["start_ms"])
        start = max(previous + 1, min(max(0, raw), duration_ms - (len(words) - i)))
        starts.append(start)
        previous = start
    fitted = []
    for i, word in enumerate(words):
        start = starts[i]
        raw_end = round(word["end_ms"])
        tail_end = round(word.get("last_token_ms", word["start_ms"])) + tail_ms
        next_start = starts[i + 1] if i + 1 < len(words) else duration_ms
        end = max(start + 1, min(raw_end, tail_end, next_start, duration_ms))
        warnings = []
        if start != round(word["start_ms"]):
            warnings.append("start_clamped_or_same_frame_ordered")
        if end != raw_end:
            warnings.append("derived_end_adjusted")
        fitted.append({
            **word,
            "raw_start_ms": word["start_ms"],
            "raw_end_ms": word["end_ms"],
            "local_start_ms": start,
            "local_end_ms": end,
            "start_ms": start + offset_ms,
            "end_ms": end + offset_ms,
            "offset_ms": offset_ms,
            "end_source": "last_token_plus_tail_limit" if tail_end < raw_end else "next_word_or_chunk_bound",
            "timing_warnings": warnings,
            "not_an_acoustic_word_end": True,
        })
    return fitted
