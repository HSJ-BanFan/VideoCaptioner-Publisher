"""Timing acceleration stays bounded while short speech keeps its base rate."""

from pathlib import Path

import pytest
from pydub.generators import Sine

from videocaptioner.core.dubbing import DubbingConfig, DubbingPipeline
from videocaptioner.core.speech import SynthesisResult


class SpeechService:
    """Offline speech-provider boundary; duration is independent of the planner."""

    supports_request_speed = True

    def __init__(self, base_ms=1000, native_ms=1000):
        self.base_ms = base_ms
        self.native_ms = native_ms
        self.request_speeds = []
        self.base_speed = None

    def synthesize(self, request):
        self.request_speeds.append(request.speed)
        duration = self.base_ms if request.speed is None else self.native_ms
        Sine(240).to_audio_segment(duration=duration).export(request.output_path, format="wav")
        return SynthesisResult(str(request.output_path), "offline", "wav", {})


def _run(tmp_path, monkeypatch, service, cues, **options):
    def provider(config):
        service.base_speed = config.speed
        return service

    monkeypatch.setattr("videocaptioner.core.dubbing.pipeline.create_speech_synthesizer", provider)
    source = tmp_path / "input.srt"
    source.write_text(cues, encoding="utf-8")
    config = DubbingConfig("edge", "", "", "edge-tts", trim_silence=False, **options)
    result = DubbingPipeline(config).run(str(source), str(tmp_path / "dub.wav"))
    return config, result


def test_short_speech_keeps_base_rate_without_filling_source_window(tmp_path, monkeypatch):
    service = SpeechService(base_ms=1000)
    config, result = _run(
        tmp_path, monkeypatch, service,
        "1\n00:00:00,000 --> 00:00:03,000\n你好。\n",
    )
    assert config.max_speed == 1.20
    assert service.base_speed == 1.05
    assert service.request_speeds == [None]
    assert result.segments[0].dubbed_start_ms == 0
    assert result.segments[0].dubbed_end_ms == 1000
    assert result.segments[0].speed_factor == 1.0
    assert result.duration_ms == 3000
    assert Path(result.audio_path).is_file()


def test_unfit_tail_fails_instead_of_exceeding_ten_percent_or_truncating(tmp_path, monkeypatch):
    service = SpeechService(base_ms=2200, native_ms=2050)
    with pytest.raises(ValueError, match="hard speed limit 1.10x without truncation"):
        _run(tmp_path, monkeypatch, service,
             "1\n00:00:00,000 --> 00:00:01,000\n你好。\n", speed=1.0, max_speed=1.10)
    assert not (tmp_path / "dub.wav").exists()
    assert service.request_speeds == [None, 1.1]


def test_small_overflow_uses_only_bounded_atempo(tmp_path, monkeypatch):
    service = SpeechService(base_ms=2080)
    _config, result = _run(
        tmp_path, monkeypatch, service,
        "1\n00:00:00,000 --> 00:00:02,000\n你好。\n",
        speed=1.0, max_speed=1.10,
    )
    assert service.request_speeds == [None]
    segment = result.segments[0]
    assert 1.0 < segment.speed_factor <= 1.10
    assert segment.fitted_duration_ms >= 1891
    assert segment.dubbed_end_ms <= 2000


@pytest.mark.parametrize("base_speed,limit,base_ms,native_ms,request_speed", [
    (1.0, 1.10, 2200, 2100, 1.1),
    (1.05, 1.20, 2400, 2200, 1.26),
])
def test_native_rate_and_residual_share_measured_budget(
    tmp_path, monkeypatch, base_speed, limit, base_ms, native_ms, request_speed,
):
    service = SpeechService(base_ms=base_ms, native_ms=native_ms)
    _config, result = _run(
        tmp_path, monkeypatch, service,
        "1\n00:00:00,000 --> 00:00:01,500\n你好。\n\n"
        "2\n00:00:01,500 --> 00:00:06,000\n再见。\n",
        speed=base_speed, max_speed=limit,
    )
    assert service.base_speed == base_speed
    assert service.request_speeds.count(None) == 2
    assert [speed for speed in service.request_speeds if speed is not None] == [request_speed]
    segment = result.segments[0]
    assert 1.0 < segment.speed_factor <= limit
    assert 2000 <= segment.fitted_duration_ms < native_ms
    assert segment.dubbed_end_ms <= result.segments[1].dubbed_start_ms
    assert result.segments[1].speed_factor == 1.0
    assert result.segments[1].dubbed_end_ms <= 6000


def test_overfast_native_response_falls_back_within_ten_percent(tmp_path, monkeypatch):
    service = SpeechService(base_ms=2200, native_ms=1700)
    _config, result = _run(
        tmp_path, monkeypatch, service,
        "1\n00:00:00,000 --> 00:00:01,500\n你好。\n\n"
        "2\n00:00:01,500 --> 00:00:06,000\n再见。\n",
        speed=1.0, max_speed=1.10,
    )
    assert service.request_speeds.count(None) == 2
    assert [speed for speed in service.request_speeds if speed is not None] == [1.1]
    segment = result.segments[0]
    assert segment.fitted_duration_ms >= 2000
    assert 1.0 < segment.speed_factor <= 1.10
    assert segment.dubbed_end_ms <= result.segments[1].dubbed_start_ms
