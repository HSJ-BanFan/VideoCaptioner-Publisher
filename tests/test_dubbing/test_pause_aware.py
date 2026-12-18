import json
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import videocaptioner.core.dubbing.pipeline as pipeline_module
from videocaptioner.core.dubbing import DubbingConfig, DubbingPipeline
from videocaptioner.core.dubbing.models import DubbingSegment
from videocaptioner.core.dubbing.pause_aware import (
    compute_adaptive_pause_gap_ms,
    extract_source_speech_mask,
    has_acoustic_silence_barrier,
    longest_boundary_silence_ms,
    refine_segments_with_speech_mask,
    resolve_vad_method,
)
from videocaptioner.core.speech import SynthesisResult


def _segments(*ranges: tuple[int, int]) -> list[DubbingSegment]:
    return [
        DubbingSegment(index=index, start_ms=start, end_ms=end, text=f"段{index}")
        for index, (start, end) in enumerate(ranges, 1)
    ]


def test_refine_applies_conservative_trailing_and_leading_trims():
    trailing_mask = np.zeros(30, dtype=bool)
    trailing_mask[3:7] = True
    trailing = _segments((0, 1500))
    stats = refine_segments_with_speech_mask(
        trailing, trailing_mask, frame_ms=100.0, method="energy_vad"
    )
    assert trailing[0].start_ms == 0
    assert trailing[0].end_ms == 820
    assert stats.segments_trimmed_end == 1
    assert stats.segments_trimmed_start == 0
    assert stats.reclaimed_trailing_ms == 680
    assert stats.reclaimed_leading_ms == 0
    assert stats.method == "energy_vad"

    leading_mask = np.zeros(30, dtype=bool)
    leading_mask[5:11] = True
    leading = _segments((0, 1500))
    stats = refine_segments_with_speech_mask(leading, leading_mask, frame_ms=100.0)
    assert leading[0].start_ms == 420
    assert leading[0].end_ms == 1220
    assert stats.segments_trimmed_start == 1
    assert stats.segments_trimmed_end == 1
    assert stats.reclaimed_leading_ms == 420
    assert stats.reclaimed_trailing_ms == 280


def test_refine_leaves_segments_without_detected_speech_untouched():
    segments = _segments((100, 1000), (1100, 1800))
    mask = np.zeros(40, dtype=bool)
    stats = refine_segments_with_speech_mask(segments, mask, frame_ms=50.0)
    assert [(seg.start_ms, seg.end_ms) for seg in segments] == [
        (100, 1000),
        (1100, 1800),
    ]
    assert stats.segments_trimmed_end == 0
    assert stats.segments_trimmed_start == 0
    assert stats.reclaimed_trailing_ms == 0
    assert stats.reclaimed_leading_ms == 0


def test_refine_preserves_monotonicity_for_non_overlapping_segments():
    mask = np.zeros(30, dtype=bool)
    mask[1:6] = True
    mask[11:16] = True
    segments = _segments((0, 1000), (1000, 2000))
    refine_segments_with_speech_mask(segments, mask, frame_ms=100.0)
    assert segments[0].start_ms < segments[0].end_ms
    assert segments[1].start_ms < segments[1].end_ms
    assert segments[0].end_ms <= segments[1].start_ms
    assert segments[0].end_ms == 720
    assert segments[1].start_ms == 1000


def test_compute_adaptive_pause_gap_clips_median_and_falls_back():
    tiny = _segments((0, 100), (200, 300))
    assert compute_adaptive_pause_gap_ms(tiny) == 350

    gaps = [120, 180, 240, 300, 360, 420, 500, 600, 700, 800]
    cursor = 0
    ranges: list[tuple[int, int]] = []
    for gap in gaps + [0]:
        ranges.append((cursor, cursor + 1000))
        cursor += 1000 + gap
    adaptive = compute_adaptive_pause_gap_ms(_segments(*ranges))
    assert 220 <= adaptive <= 420
    assert adaptive == 390

    clipped_high = compute_adaptive_pause_gap_ms(
        _segments(
            *[
                (index * 2000, index * 2000 + 1000)
                for index in range(11)
            ]
        )
    )
    assert clipped_high == 420


def test_has_acoustic_silence_barrier_detects_long_contiguous_gap():
    mask = np.ones(100, dtype=bool)
    mask[20:40] = False
    assert has_acoustic_silence_barrier(
        mask, 1000, 1400, frame_ms=32.0, min_silence_ms=380
    )
    short_mask = np.ones(100, dtype=bool)
    short_mask[30:36] = False
    assert not has_acoustic_silence_barrier(
        short_mask, 1000, 1400, frame_ms=32.0, min_silence_ms=380
    )


def test_extract_source_speech_mask_energy_fallback_on_synthetic_wav(tmp_path):
    sample_rate = 16000
    silence = np.zeros(int(0.3 * sample_rate), dtype=np.int16)
    time_axis = np.arange(int(0.3 * sample_rate), dtype=np.float64) / sample_rate
    tone = (np.sin(2.0 * np.pi * 440.0 * time_axis) * 8000.0).astype(np.int16)
    pcm = np.concatenate((silence, tone, silence))
    wav_path = tmp_path / "tone.wav"
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())

    assert resolve_vad_method(None) == "energy_vad"
    mask, frame_ms = extract_source_speech_mask(wav_path, vad_model_path=None)
    assert frame_ms == 32.0
    assert len(mask) >= 25
    assert not np.any(mask[:5])
    assert np.any(mask[10:18])
    assert not np.any(mask[-5:])


def _write_tone_wav(path: str, duration_ms: int, sample_rate: int = 24000) -> None:
    frames = max(1, round(duration_ms * sample_rate / 1000))
    time_axis = np.arange(frames, dtype=np.float64) / sample_rate
    pcm = (np.sin(2.0 * np.pi * 220.0 * time_axis) * 6000.0).astype("<i2")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


class _ToneSynthesizer:
    supports_request_speed = True

    def __init__(self) -> None:
        self.config = SimpleNamespace(speed=1.05)

    def synthesize(self, request):
        speed = float(request.speed) if request.speed is not None else float(self.config.speed)
        duration_ms = max(80, int(round(len(request.text) * 100.0 / speed)))
        _write_tone_wav(request.output_path, duration_ms)
        return SynthesisResult(
            output_path=str(request.output_path),
            voice=request.voice or "mock",
            format="wav",
            provider_metadata={},
        )


def _format_ts(ms: int) -> str:
    hours, remainder = divmod(ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _write_srt(path: Path, cues: list[tuple[int, int, str]]) -> None:
    blocks = [
        f"{index}\n{_format_ts(start)} --> {_format_ts(end)}\n{text}\n"
        for index, (start, end, text) in enumerate(cues, 1)
    ]
    path.write_text("\n".join(blocks), encoding="utf-8")


def test_pipeline_pause_aware_grouping_uses_mocked_speech_mask(tmp_path, monkeypatch):
    synth = _ToneSynthesizer()

    def factory(config):
        synth.config = config
        return synth

    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer", factory
    )
    frame_count = 94
    mask = np.zeros(frame_count, dtype=bool)
    mask[:32] = True
    mask[47:] = True
    captured = []

    def fake_extract(media_path, **kwargs):
        captured.append((str(media_path), kwargs))
        return mask, 32.0

    monkeypatch.setattr(pipeline_module, "extract_source_speech_mask", fake_extract)
    subtitle = tmp_path / "pause.srt"
    _write_srt(
        subtitle,
        [
            (0, 1200, "第一段没有标点的字幕内容"),
            (1260, 2600, "第二段也没有标点的字幕内容"),
        ],
    )
    source = tmp_path / "source.mp4"
    source.write_bytes(b"not-read-by-mocked-extractor")

    legacy_config = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="mock",
        speed=1.0,
        trim_silence=False,
        max_speed=1.2,
    )
    legacy_out = tmp_path / "legacy.wav"
    DubbingPipeline(legacy_config).run(
        str(subtitle), str(legacy_out), work_dir=str(tmp_path / "legacy_parts")
    )
    legacy_report = json.loads(
        legacy_out.with_suffix(".dubbing.json").read_text(encoding="utf-8")
    )
    assert legacy_report["group_count"] == 1

    pause_config = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="mock",
        speed=1.0,
        trim_silence=False,
        max_speed=1.2,
        scheduler="global_qp",
        pause_aware_grouping=True,
        source_audio_path=str(source),
        pause_silence_break_ms=380,
    )
    pause_out = tmp_path / "pause.wav"
    DubbingPipeline(pause_config).run(
        str(subtitle), str(pause_out), work_dir=str(tmp_path / "pause_parts")
    )
    report = json.loads(
        pause_out.with_suffix(".dubbing.json").read_text(encoding="utf-8")
    )
    assert captured and captured[0][0] == str(source)
    assert report["group_count"] == 2
    stats = report["pause_aware_stats"]
    assert stats["enabled"] is True
    assert stats["method"] == "energy_vad"
    assert stats["adaptive_pause_gap_ms"] == 350
    assert stats["silence_barrier_breaks"] >= 1
    assert stats["refine_stats"]["segments_total"] == 2


def test_longest_boundary_silence_ms_measures_contiguous_non_speech_run():
    mask = np.ones(100, dtype=bool)
    mask[30:37] = False
    assert longest_boundary_silence_ms(mask, 1000, 1200, frame_ms=32.0) == 7 * 32.0
    assert longest_boundary_silence_ms(np.ones(100, dtype=bool), 1000, 1200, frame_ms=32.0) == 0.0
    assert longest_boundary_silence_ms(np.zeros(0, dtype=bool), 1000, 1200, frame_ms=32.0) == 0.0

