import hashlib
import json
import re
from pathlib import Path

import pytest
from pydub import AudioSegment
from pydub.generators import Sine

from videocaptioner.cli.commands.dub import _build_dubbing_config
from videocaptioner.core.dubbing import DubbingConfig, DubbingPipeline, DubbingSegment
from videocaptioner.core.dubbing.audio import mux_dubbed_audio
from videocaptioner.core.dubbing.pipeline import (
    _ends_with_clause_punct,
    _ends_with_sentence_punct,
    _join_spoken_clauses,
    _PhraseGroup,
)
from videocaptioner.core.speech import SynthesisResult


def _pacing_group(index, start, end, trimmed):
    seg = DubbingSegment(index, start, end, "你好。", source_text="Hello.")
    return _PhraseGroup(index, [seg], seg.text, [(0, len(seg.text))], start, end,
                        trimmed_duration_ms=trimmed, initial_trimmed_duration_ms=trimmed,
                        trimmed_path=f"group_{index}.wav")


def _arithmetic_audio(monkeypatch, groups):
    durations = {g.trimmed_path: g.trimmed_duration_ms for g in groups}

    def fit(source, output, speed):
        durations[output] = round(durations[source] / speed)

    monkeypatch.setattr("videocaptioner.core.dubbing.pipeline.change_tempo", fit)
    monkeypatch.setattr("videocaptioner.core.dubbing.pipeline.get_audio_duration_ms", lambda path: durations[path])


def test_bounded_early_borrow_uses_idle_time_and_preserves_gap(tmp_path, monkeypatch):
    groups = [_pacing_group(1, 0, 1000, 1000), _pacing_group(2, 1734, 2094, 1110), _pacing_group(3, 2400, 5000, 1500)]
    _arithmetic_audio(monkeypatch, groups)
    pipeline = DubbingPipeline(DubbingConfig("edge", "", "", "edge-tts", max_speed=1.40, speed=1.0))
    pipeline._schedule_and_fit_groups(groups, tmp_path)
    assert groups[1].borrowed_early_ms == 450
    assert groups[1].atempo_factor < 1.40
    assert all(a.actual_end_ms <= b.actual_start_ms for a, b in zip(groups, groups[1:]))


def test_lookahead_borrows_slack_without_fast_neighbor_or_tail(tmp_path, monkeypatch):
    groups = [_pacing_group(1, 0, 1100, 2200), _pacing_group(2, 1100, 4000, 1000)]
    _arithmetic_audio(monkeypatch, groups)
    pipeline = DubbingPipeline(DubbingConfig("edge", "", "", "edge-tts", max_speed=1.40, speed=1.0))
    pipeline._schedule_and_fit_groups(groups, tmp_path)
    assert 0 < groups[0].borrowed_push_ms <= 650
    assert groups[0].atempo_factor <= 1.4
    assert groups[1].atempo_factor == 1.0
    assert groups[0].actual_end_ms <= groups[1].actual_start_ms
    assert groups[-1].actual_end_ms <= 4000
    assert groups[0].fitted_duration_ms == round(2200 / groups[0].atempo_factor)


def test_native_speed_budget_prevents_stacked_atempo(tmp_path, monkeypatch):
    groups = [_pacing_group(1, 0, 2840, 3348), _pacing_group(2, 2840, 6000, 1500)]
    groups[0].initial_trimmed_duration_ms = 4648
    groups[0].native_speed_factor = 1.40
    _arithmetic_audio(monkeypatch, groups)
    pipeline = DubbingPipeline(DubbingConfig("edge", "", "", "edge-tts", max_speed=1.40, speed=1.0))
    warnings = pipeline._schedule_and_fit_groups(groups, tmp_path)
    assert groups[0].atempo_factor <= 1.02
    assert groups[0].effective_speed_factor <= 1.4
    assert 0 < groups[0].borrowed_push_ms <= 650
    assert not warnings
    assert groups[0].actual_end_ms <= groups[1].actual_start_ms
    assert groups[-1].actual_end_ms <= 6000


@pytest.mark.parametrize("duration,should_warn", [(2200, False), (3500, True)])
def test_nominal_overflow_warning_uses_allowed_lookahead_push(tmp_path, monkeypatch, duration, should_warn):
    groups = [_pacing_group(1, 0, 1100, duration), _pacing_group(2, 1100, 6000, 1000)]
    _arithmetic_audio(monkeypatch, groups)
    pipeline = DubbingPipeline(DubbingConfig("edge", "", "", "edge-tts", max_speed=1.40, speed=1.0))
    warnings = pipeline._schedule_and_fit_groups(groups, tmp_path)
    nominal_warnings = [w for w in warnings if "exceeds nominal window" in w]
    assert bool(nominal_warnings) is should_warn
    assert groups[0].actual_end_ms <= groups[1].actual_start_ms
    assert groups[-1].actual_end_ms <= 6000


def test_dense_native_groups_preserve_nonoverlap_and_final_tail(tmp_path, monkeypatch):
    groups = [_pacing_group(i + 1, i * 1500, (i + 1) * 1500, 1500) for i in range(8)]
    for grp in groups:
        grp.initial_trimmed_duration_ms = 2000
        grp.native_speed_factor = 1.4
    _arithmetic_audio(monkeypatch, groups)
    pipeline = DubbingPipeline(DubbingConfig("edge", "", "", "edge-tts", max_speed=1.40, speed=1.0))
    pipeline._schedule_and_fit_groups(groups, tmp_path)
    assert all(a.actual_end_ms <= b.actual_start_ms for a, b in zip(groups, groups[1:]))
    assert groups[-1].actual_end_ms <= 12000
    assert max(g.atempo_factor for g in groups[:-1]) <= 1.05
    assert all(g.fitted_duration_ms == round(g.trimmed_duration_ms / g.atempo_factor) for g in groups)
    assert all(g.initial_trimmed_duration_ms / g.fitted_duration_ms <= 1.4 for g in groups)


@pytest.mark.parametrize("initial,trimmed,native,expected", [(4648, 3348, 1.4, 1.008), (0, 3348, 1.4, 1.0)])
def test_native_remaining_budget_uses_measured_shortening_with_rate_fallback(initial, trimmed, native, expected):
    pipeline = DubbingPipeline(DubbingConfig("edge", "", "", "edge-tts", max_speed=1.40, speed=1.0))
    groups = [_pacing_group(1, 0, 2000, trimmed), _pacing_group(2, 2000, 6000, 1000)]
    groups[0].native_speed_factor = native
    groups[0].initial_trimmed_duration_ms = initial
    plan = pipeline._compute_group_plan(groups, 0, 0, 6000)
    assert plan.speed == pytest.approx(expected, abs=0.001)


def test_no_slack_pressure_retains_push_reservation(tmp_path, monkeypatch):
    groups = [_pacing_group(i + 1, i * 1100, (i + 1) * 1100, 1300) for i in range(6)]
    _arithmetic_audio(monkeypatch, groups)
    pipeline = DubbingPipeline(DubbingConfig("edge", "", "", "edge-tts", max_speed=1.40, speed=1.0))
    pipeline._schedule_and_fit_groups(groups, tmp_path)
    assert all(g.atempo_factor <= 1.4 for g in groups)
    assert all(g.borrowed_push_ms <= 220 for g in groups)
    assert all(a.actual_end_ms <= b.actual_start_ms for a, b in zip(groups, groups[1:]))
    assert groups[-1].actual_end_ms <= 6600


def test_final_group_cannot_bypass_hard_speed_limit(tmp_path, monkeypatch):
    groups = [_pacing_group(1, 0, 1000, 1800)]
    _arithmetic_audio(monkeypatch, groups)
    pipeline = DubbingPipeline(DubbingConfig("edge", "", "", "edge-tts", max_speed=1.40, speed=1.0))
    with pytest.raises(ValueError, match="hard speed limit"):
        pipeline._schedule_and_fit_groups(groups, tmp_path)


def test_measured_atempo_rounding_respects_speed_and_tail_limits(tmp_path, monkeypatch):
    groups = [_pacing_group(1, 0, 1000, 1400)]
    durations = {groups[0].trimmed_path: 1400}

    def fit(source, output, speed):
        # Real ffmpeg frames can produce shorter audio than duration / requested speed.
        durations[output] = round(durations[source] / speed) - 8

    monkeypatch.setattr("videocaptioner.core.dubbing.pipeline.change_tempo", fit)
    monkeypatch.setattr("videocaptioner.core.dubbing.pipeline.get_audio_duration_ms", lambda path: durations[path])
    pipeline = DubbingPipeline(DubbingConfig("edge", "", "", "edge-tts", max_speed=1.40, speed=1.0))
    pipeline._schedule_and_fit_groups(groups, tmp_path)
    assert groups[0].initial_trimmed_duration_ms / groups[0].fitted_duration_ms <= 1.4
    assert groups[0].actual_end_ms <= 1000


def test_overfast_native_audio_falls_back_without_another_synthesis(tmp_path, monkeypatch):
    from dataclasses import replace

    groups = [_pacing_group(1, 0, 3600, 5000), _pacing_group(2, 3600, 10000, 1000)]
    original = groups[0]
    replacement = replace(original, trimmed_duration_ms=3000, trimmed_path="overfast.wav")
    requests = []

    def native(group, work, speed):
        requests.append(speed)
        return replacement

    pipeline = DubbingPipeline(DubbingConfig("edge", "", "", "edge-tts", max_speed=1.40, speed=1.0))
    monkeypatch.setattr(pipeline, "_synthesize_and_trim_group_at_speed", native)
    stats = pipeline._apply_native_rate_resynthesis(groups, tmp_path)
    assert len(requests) == 1
    assert stats["accepted"] == 0
    assert stats["fallback_to_atempo"] == 1
    assert "hard speed limit" in stats["groups"][0]["reason"]
    assert groups[0] is original
    _arithmetic_audio(monkeypatch, groups)
    pipeline._schedule_and_fit_groups(groups, tmp_path)
    assert all(g.initial_trimmed_duration_ms / g.fitted_duration_ms <= 1.4 for g in groups)
    assert groups[0].actual_end_ms <= groups[1].actual_start_ms
    assert groups[-1].actual_end_ms <= 10000


def test_impossible_tail_fails_without_truncating_audio(tmp_path, monkeypatch):
    groups = [_pacing_group(1, 0, 1000, 4000)]
    _arithmetic_audio(monkeypatch, groups)
    with pytest.raises(ValueError, match="without truncation"):
        DubbingPipeline(DubbingConfig("edge", "", "", "edge-tts", max_speed=1.40, speed=1.0))._schedule_and_fit_groups(groups, tmp_path)


@pytest.mark.parametrize("limit", [0.99, float("nan"), float("inf")])
def test_invalid_hard_speed_limit_is_rejected(limit):
    with pytest.raises(ValueError, match="hard speed limit"):
        DubbingPipeline(DubbingConfig("edge", "", "", "edge-tts", max_speed=limit))


def test_residual_deadzone_skips_atempo_when_borrowing_absorbs_rounding(tmp_path, monkeypatch):
    groups = [_pacing_group(1, 0, 1000, 1040), _pacing_group(2, 1090, 3000, 500)]
    _arithmetic_audio(monkeypatch, groups)
    DubbingPipeline(DubbingConfig("edge", "", "", "edge-tts", max_speed=1.40, speed=1.0))._schedule_and_fit_groups(groups, tmp_path)
    assert groups[0].atempo_factor == 1.0
    assert groups[0].fitted_path == groups[0].trimmed_path


class NativeRateSynthesizer:
    supports_request_speed = True

    def __init__(self, initial=5000, native=3500, failure=False):
        self.initial = initial
        self.native = native
        self.failure = failure
        self.calls = []

    def synthesize(self, request):
        self.calls.append(request)
        if request.speed is not None and self.failure:
            raise RuntimeError("native unavailable")
        duration = self.initial if request.speed is None else self.native
        Sine(240).to_audio_segment(duration=duration).export(request.output_path, format="wav")
        split = request.text.index("，") + 1 if "，" in request.text else 0
        offset = 2700 if request.speed is None else 1800
        boundaries = [{"text": ch, "offset_ms": (i * 30 if i < split else offset + (i - split) * 30), "duration_ms": 30}
                      for i, ch in enumerate(request.text) if ch not in "，。"]
        return SynthesisResult(request.output_path, "fake", "wav", {}, boundaries)


@pytest.mark.parametrize("slot,method", [(4000, "native_rate"), (3700, "native_rate+atempo")])
def test_native_word_boundaries_use_only_residual_atempo(tmp_path, monkeypatch, slot, method):
    text = "今天我想跟大家分享一种全新规划方法，能够让智能体稳定完成任意规模的任务。"
    synth = NativeRateSynthesizer(native=3800)
    monkeypatch.setattr("videocaptioner.core.dubbing.pipeline.create_speech_synthesizer", lambda config: synth)
    srt = tmp_path / "in.srt"
    srt.write_text(f"1\n00:00:00,000 --> 00:00:0{slot // 1000},{slot % 1000:03d}\n{text}\n", encoding="utf-8")
    out = tmp_path / "dub.wav"
    result = DubbingPipeline(DubbingConfig("gemini", "test", "", "test", trim_silence=False, max_speed=1.40, speed=1.0)).run(str(srt), str(out))
    report = json.loads(out.with_suffix(".dubbing.json").read_text(encoding="utf-8"))
    grp = report["groups"][0]
    assert len(synth.calls) == 2
    assert synth.calls[0].speed is None and synth.calls[1].speed >= 1.15
    assert grp["speed_method"] == method
    assert grp["initial_trimmed_duration_ms"] == 5000
    assert grp["trimmed_duration_ms"] == 3800
    assert grp["effective_speed_factor"] == round(5000 / grp["fitted_duration_ms"], 4)
    assert grp["speed_factor"] == grp["atempo_factor"]
    assert result.segments[0].speed_factor == grp["effective_speed_factor"]
    assert report["segments"][0]["native_speed_factor"] == grp["native_speed_factor"]
    assert report["native_resynthesis_stats"]["accepted"] == 1
    cues = _parse_srt_cues(out.with_suffix(".srt"))
    assert cues[1][0] == round(1800 / grp["atempo_factor"])
    assert cues[1][0] != round(1800 / grp["effective_speed_factor"])
    assert grp["actual_end_ms"] <= slot


@pytest.mark.parametrize("failure,native", [(True, 3500), (False, 5000), (False, 4850)])
def test_native_failure_and_insufficient_shortening_are_nonfatal(tmp_path, monkeypatch, failure, native):
    synth = NativeRateSynthesizer(initial=2500, native=native / 2, failure=failure)
    monkeypatch.setattr("videocaptioner.core.dubbing.pipeline.create_speech_synthesizer", lambda config: synth)
    srt = tmp_path / "in.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:02,000\n你好。\n", encoding="utf-8")
    out = tmp_path / "dub.wav"
    DubbingPipeline(DubbingConfig("gemini", "test", "", "test", trim_silence=False, max_speed=1.40, speed=1.0)).run(str(srt), str(out))
    report = json.loads(out.with_suffix(".dubbing.json").read_text(encoding="utf-8"))
    assert len(synth.calls) == 2
    assert report["native_resynthesis_stats"]["fallback_to_atempo"] == 1
    assert report["groups"][0]["native_speed_factor"] == 1.0
    assert report["groups"][0]["speed_method"] == "atempo"


@pytest.mark.parametrize("enabled,fit,supported", [(False, "tempo", True), (True, "none", True), (True, "tempo", False), (True, "tempo", True)])
def test_native_skips_disabled_unsupported_and_low_speed(tmp_path, monkeypatch, enabled, fit, supported):
    synth = NativeRateSynthesizer(initial=1000)
    synth.supports_request_speed = supported
    monkeypatch.setattr("videocaptioner.core.dubbing.pipeline.create_speech_synthesizer", lambda config: synth)
    srt = tmp_path / "in.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:03,000\n你好。\n", encoding="utf-8")
    DubbingPipeline(DubbingConfig("gemini", "test", "", "test", trim_silence=False, fit_mode=fit, native_rate_resynthesis=enabled)).run(str(srt), str(tmp_path / "dub.wav"))
    assert len(synth.calls) == 1


def test_native_raw_cache_keeps_original_hash_and_separates_request_rate():
    config = DubbingConfig("edge", "", "", "edge-tts", voice="voice", speed=1.0)
    pipeline = DubbingPipeline(config)
    seg = DubbingSegment(1, 0, 1000, "text")
    payload = {"v": "tts_raw_v2", "provider": "edge", "model": "edge-tts", "voice": "voice", "speed": 1.0,
               "gain": 0.0, "format": "mp3", "sample_rate": 32000, "style_prompt": "", "clone_digest": "", "clone_text": "", "text": "text"}
    expected = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    assert pipeline._raw_cache_key("text", seg) == expected
    assert pipeline._raw_cache_key("text", seg, speed=1.0) == expected
    assert pipeline._raw_cache_key("text", seg, speed=1.25) != expected


@pytest.mark.parametrize("initial,extra", [(2299, 0), (2300, 1)])
def test_native_candidate_threshold_and_cached_rate_reuse(tmp_path, monkeypatch, initial, extra):
    synth = NativeRateSynthesizer(initial=initial, native=1700)
    monkeypatch.setattr("videocaptioner.core.dubbing.pipeline.create_speech_synthesizer", lambda config: synth)
    srt = tmp_path / "in.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:02,000\n你好。\n", encoding="utf-8")
    cfg = DubbingConfig("gemini", "test", "", "test", trim_silence=False, max_speed=1.40, speed=1.0)
    pipeline = DubbingPipeline(cfg)
    for index in range(2):
        pipeline.run(str(srt), str(tmp_path / f"dub{index}.wav"), work_dir=str(tmp_path / "shared"))
    assert len(synth.calls) == 1 + extra
    report = json.loads((tmp_path / "dub1.dubbing.json").read_text(encoding="utf-8"))
    assert report["native_resynthesis_stats"]["candidates"] == extra
    assert report["native_resynthesis_stats"]["cache_hits"] == extra
    assert report["native_resynthesis_stats"]["synthesis_requests"] == 0


def test_native_resynthesis_uses_concurrent_single_pass(tmp_path, monkeypatch):
    import math
    import threading

    barrier = threading.Barrier(2)
    calls = []
    pipeline = DubbingPipeline(DubbingConfig("edge", "", "", "edge-tts", tts_workers=2, speed=1.0, max_speed=1.40))
    groups = [_pacing_group(1, 0, 1000, 1500), _pacing_group(2, 1000, 3000, 2600)]
    groups[1].tts_text = "再见。"

    def synthesize(grp, work, speed):
        from dataclasses import replace

        calls.append((grp.group_id, speed))
        barrier.wait(timeout=5)
        return replace(grp, trimmed_duration_ms=math.ceil(grp.trimmed_duration_ms / speed))

    monkeypatch.setattr(pipeline, "_synthesize_and_trim_group_at_speed", synthesize)
    stats = pipeline._apply_native_rate_resynthesis(groups, tmp_path)
    assert stats["accepted"] == 2
    assert sorted(gid for gid, _speed in calls) == [1, 2]


class FakeSynthesizer:
    def __init__(self):
        self.calls = []

    def synthesize(self, request):
        self.calls.append(request.text)
        audio = AudioSegment.silent(duration=350, frame_rate=24000)
        Path(request.output_path).parent.mkdir(parents=True, exist_ok=True)
        audio.export(request.output_path, format="wav")
        return SynthesisResult(
            output_path=request.output_path,
            voice=request.voice or "fake",
            format="wav",
            provider_metadata={},
        )


class PaddedToneSynthesizer:
    """Simulates Edge TTS raw output: 220ms head silence + speech tone + 950ms tail silence + WordBoundary."""

    def __init__(self, speech_ms_per_char: int = 130):
        self.calls = []
        self.speech_ms_per_char = speech_ms_per_char

    def synthesize(self, request):
        self.calls.append(request.text)
        head_ms = 220
        speech_ms = max(200, len(request.text) * self.speech_ms_per_char)
        tail_ms = 950
        tone = Sine(220).to_audio_segment(duration=speech_ms, volume=-16.0).set_frame_rate(24000)
        clip = (
            AudioSegment.silent(duration=head_ms, frame_rate=24000)
            + tone
            + AudioSegment.silent(duration=tail_ms, frame_rate=24000)
        )
        out = Path(request.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        clip.export(out, format="wav")

        # Emit character-level WordBoundary events inside [head_ms, head_ms + speech_ms]
        boundaries = []
        n = max(1, len(request.text))
        step = speech_ms / n
        for idx, ch in enumerate(request.text):
            if ch.strip() and ch not in "，。！？":
                boundaries.append(
                    {
                        "text": ch,
                        "offset_ms": round(head_ms + idx * step, 2),
                        "duration_ms": round(step, 2),
                    }
                )
        return SynthesisResult(
            output_path=str(out),
            voice=request.voice or "zh-CN-YunxiNeural",
            format="wav",
            provider_metadata={},
            word_boundaries=boundaries,
        )


def test_dubbing_pipeline_creates_timeline_audio(tmp_path, monkeypatch):
    srt = tmp_path / "input.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n[Alice] Hello\n\n"
        "2\n00:00:01,200 --> 00:00:02,000\nBob: Hi\n",
        encoding="utf-8",
    )
    output = tmp_path / "dub.wav"

    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: FakeSynthesizer(),
    )

    config = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="gemini-3.1-flash-tts-preview",
        voice="Kore",
    )
    result = DubbingPipeline(config).run(str(srt), str(output), work_dir=str(tmp_path / "parts"))

    assert output.exists()
    assert result.duration_ms == 2000
    assert len(result.segments) == 2
    assert result.segments[0].speaker == "Alice"
    assert result.segments[1].speaker == "Bob"
    assert result.subtitle_path is not None and result.subtitle_path.exists()
    assert output.with_suffix(".dubbing.json").exists()


def test_dubbing_pipeline_uses_configured_workers(tmp_path, monkeypatch):
    srt = tmp_path / "input.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nOne.\n\n"
        "2\n00:00:01,000 --> 00:00:02,000\nTwo.\n\n"
        "3\n00:00:02,000 --> 00:00:03,000\nThree.\n",
        encoding="utf-8",
    )
    output = tmp_path / "dub.wav"
    seen_workers = []

    class CapturingExecutor:
        def __init__(self, max_workers):
            seen_workers.append(max_workers)
            from concurrent.futures import ThreadPoolExecutor

            self._executor = ThreadPoolExecutor(max_workers=max_workers)

        def __enter__(self):
            return self._executor.__enter__()

        def __exit__(self, exc_type, exc, tb):
            return self._executor.__exit__(exc_type, exc, tb)

    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: FakeSynthesizer(),
    )
    monkeypatch.setattr("videocaptioner.core.dubbing.pipeline.ThreadPoolExecutor", CapturingExecutor)

    config = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="gemini-3.1-flash-tts-preview",
        voice="Kore",
        tts_workers=2,
    )
    DubbingPipeline(config).run(str(srt), str(output), work_dir=str(tmp_path / "parts"))

    assert seen_workers == [2]


def test_no_duration_retry_and_index_independent_raw_cache(tmp_path, monkeypatch):
    """A short but feasible tail must synthesize once and reuse cache across index shifts."""
    synth = PaddedToneSynthesizer(speech_ms_per_char=200)
    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: synth,
    )

    srt1 = tmp_path / "short.srt"
    srt1.write_text("1\n00:00:00,000 --> 00:00:00,680\n换句话说。\n", encoding="utf-8")

    cfg = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="test-model",
        voice="Kore",
        max_speed=2.0,
        use_cache=True,
    )
    work = tmp_path / "shared_parts"
    DubbingPipeline(cfg).run(str(srt1), str(tmp_path / "out1.wav"), work_dir=str(work))
    assert len(synth.calls) == 1  # Previously triggered 3 same-text attempts!

    # Prepend a new cue at index 1 so "换句话说。" shifts to index 2 -> must still hit raw cache!
    srt2 = tmp_path / "shifted.srt"
    srt2.write_text(
        "1\n00:00:00,000 --> 00:00:01,500\n新增前导句。\n\n"
        "2\n00:00:01,600 --> 00:00:02,080\n换句话说。\n",
        encoding="utf-8",
    )
    DubbingPipeline(cfg).run(str(srt2), str(tmp_path / "out2.wav"), work_dir=str(work))
    # Only the new first sentence should be synthesized; "换句话说。" is reused from cache!
    assert synth.calls == ["换句话说。", "新增前导句。"]


def test_phrase_grouping_silence_trim_and_word_boundary_subtitle_sync(tmp_path, monkeypatch):
    """Broken intra-sentence fragments merge into 1 phrase group, trim ~1.1s padding, avoid 2x rush, and map WordBoundary subtitles."""
    synth = PaddedToneSynthesizer(speech_ms_per_char=120)
    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: synth,
    )

    bilingual_json = tmp_path / "cues.json"
    bilingual_json.write_text(
        json.dumps(
            {
                "1": {
                    "start_time": 0,
                    "end_time": 1200,
                    "original_subtitle": "You get the most out of it",
                    "translated_subtitle": "想发挥它最大价值",
                },
                "2": {
                    "start_time": 1200,
                    "end_time": 3900,
                    "original_subtitle": "when you treat it like someone you would delegate to",
                    "translated_subtitle": "就把它当成团队里",
                },
                "3": {
                    "start_time": 3900,
                    "end_time": 4650,
                    "original_subtitle": "in your team.",
                    "translated_subtitle": "能分派任务的队友",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    cfg = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="test-model",
        voice="Kore",
        max_speed=2.0,
    )
    out_wav = tmp_path / "merged.wav"
    res = DubbingPipeline(cfg).run(str(bilingual_json), str(out_wav), work_dir=str(tmp_path / "parts"))

    # All 3 fragments merged into 1 single TTS request!
    assert len(synth.calls) == 1
    assert "就把它当成团队里，能分派任务的队友" in synth.calls[0]
    # Because padding was trimmed and fragments merged across 4.65s, speed_factor stays near 1.0x!
    assert all(seg.speed_factor <= 1.15 for seg in res.segments)
    assert all(seg.boundary_source == "edge_word_boundary" for seg in res.segments)
    # Monotonic non-overlapping synced subtitle timings
    assert res.segments[0].dubbed_start_ms < res.segments[0].dubbed_end_ms <= res.segments[1].dubbed_start_ms
    assert res.segments[1].dubbed_end_ms <= res.segments[2].dubbed_start_ms < res.segments[2].dubbed_end_ms
    assert res.subtitle_path is not None and res.subtitle_path.exists()


def _parse_srt_cues(srt_path: Path) -> list[tuple[int, int, str]]:
    """Parse an SRT file into (start_ms, end_ms, text) tuples."""
    content = srt_path.read_text(encoding="utf-8").strip()
    if not content:
        return []
    ts_re = re.compile(
        r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})"
    )

    def to_ms(h: str, m: str, s: str, ms: str) -> int:
        return ((int(h) * 60 + int(m)) * 60 + int(s)) * 1000 + int(ms)

    cues: list[tuple[int, int, str]] = []
    for block in re.split(r"\r?\n\r?\n", content):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 3:
            continue
        match = ts_re.match(lines[1])
        assert match is not None, f"Invalid SRT timestamp line: {lines[1]}"
        start_ms = to_ms(*match.groups()[:4])
        end_ms = to_ms(*match.groups()[4:])
        text = "\n".join(lines[2:])
        cues.append((start_ms, end_ms, text))
    return cues


class SkewedWordBoundarySynthesizer:
    """Synthesizes a fixed-duration tone with explicit non-uniform WordBoundary offsets."""

    def __init__(self, duration_ms: int, second_clause_idx: int, second_clause_offset_ms: float):
        self.calls: list[str] = []
        self.duration_ms = duration_ms
        self.second_clause_idx = second_clause_idx
        self.second_clause_offset_ms = second_clause_offset_ms

    def synthesize(self, request):
        self.calls.append(request.text)
        tone = (
            Sine(220)
            .to_audio_segment(duration=self.duration_ms, volume=-16.0)
            .set_frame_rate(24000)
        )
        out = Path(request.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tone.export(out, format="wav")

        boundaries = []
        first_part = request.text[: self.second_clause_idx]
        second_part = request.text[self.second_clause_idx :]
        first_step = (self.second_clause_offset_ms - 80.0) / max(1, len(first_part))
        second_step = (self.duration_ms - self.second_clause_offset_ms) / max(1, len(second_part))

        for idx, ch in enumerate(first_part):
            if ch.strip() and ch not in "，。！？":
                boundaries.append(
                    {
                        "text": ch,
                        "offset_ms": round(idx * first_step, 2),
                        "duration_ms": round(first_step, 2),
                    }
                )
        for idx, ch in enumerate(second_part):
            if ch.strip() and ch not in "，。！？":
                boundaries.append(
                    {
                        "text": ch,
                        "offset_ms": round(self.second_clause_offset_ms + idx * second_step, 2),
                        "duration_ms": round(second_step, 2),
                    }
                )
        return SynthesisResult(
            output_path=str(out),
            voice=request.voice or "zh-CN-YunxiNeural",
            format="wav",
            provider_metadata={},
            word_boundaries=boundaries,
        )


def test_post_word_boundary_display_split_pins_to_exact_offset_ms(tmp_path, monkeypatch):
    """36-char sentence stays 1 TTS call and 1 segment, while synced_srt splits into 2 cues pinned to WordBoundary offset_ms."""
    long_sentence = "今天我想跟大家分享一种全新规划方法，能够让智能体稳定完成任意规模的任务。"
    assert len(long_sentence) == 36
    split_idx = long_sentence.index("，") + 1
    assert split_idx == 18
    # Skewed timing: second clause begins at 3240ms (far from 50% proportional 2500ms)
    second_clause_offset_ms = 3240.0

    synth = SkewedWordBoundarySynthesizer(
        duration_ms=5000,
        second_clause_idx=split_idx,
        second_clause_offset_ms=second_clause_offset_ms,
    )
    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: synth,
    )

    srt = tmp_path / "long.srt"
    srt.write_text(f"1\n00:00:00,000 --> 00:00:06,000\n{long_sentence}\n", encoding="utf-8")
    out_wav = tmp_path / "long_dub.wav"

    cfg = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="test-model",
        voice="Kore",
        trim_silence=False,
        display_max_cjk=24,
        display_soft_tolerance=2,
    )
    result = DubbingPipeline(cfg).run(str(srt), str(out_wav), work_dir=str(tmp_path / "parts"))

    # TTS synthesized the complete sentence in 1 single call; result.segments remains 1
    assert synth.calls == [long_sentence]
    assert len(result.segments) == 1
    assert result.subtitle_path is not None and result.subtitle_path.exists()

    cues = _parse_srt_cues(result.subtitle_path)
    assert len(cues) == 2
    assert cues[0][2] == "今天我想跟大家分享一种全新规划方法"
    assert cues[1][2] == "能够让智能体稳定完成任意规模的任务"
    # Strictly monotonic, non-overlapping, and cue 2 start pinned to exact WordBoundary offset_ms
    assert cues[0][0] < cues[0][1] <= cues[1][0] < cues[1][1]
    assert cues[1][0] == int(round(second_clause_offset_ms))

    report = json.loads(out_wav.with_suffix(".dubbing.json").read_text(encoding="utf-8"))
    assert report["group_count"] == 1
    assert report["display_cue_count"] == 2
    assert report["display_timing_sources"] == {
        "word_boundary": 2,
        "intra_word_interpolated": 0,
        "group_estimated": 0,
        "group_exact": 0,
    }


def test_post_word_boundary_display_split_with_silence_trim(tmp_path, monkeypatch):
    """Single-segment group with default trim_silence=True still uses WordBoundary table for display cue flip."""
    long_sentence = "今天我想跟大家分享一种全新规划方法，能够让智能体稳定完成任意规模的任务。"
    synth = PaddedToneSynthesizer(speech_ms_per_char=120)
    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: synth,
    )

    srt = tmp_path / "long_trim.srt"
    srt.write_text(f"1\n00:00:00,000 --> 00:00:06,000\n{long_sentence}\n", encoding="utf-8")
    out_wav = tmp_path / "long_trim_dub.wav"

    cfg = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="test-model",
        voice="Kore",
        trim_silence=True,
        display_max_cjk=24,
    )
    result = DubbingPipeline(cfg).run(str(srt), str(out_wav), work_dir=str(tmp_path / "parts"))

    assert synth.calls == [long_sentence]
    assert len(result.segments) == 1
    assert result.subtitle_path is not None
    cues = _parse_srt_cues(result.subtitle_path)
    assert len(cues) == 2
    assert cues[0][0] < cues[0][1] <= cues[1][0] < cues[1][1]
    # head_ms=220, head_guard_ms=35 -> trim_start_ms ~= 185; char 18 offset = 220 + 18*120 = 2380 -> ~2195ms
    assert abs(cues[1][0] - (2380 - 185)) <= 15


def test_short_22_char_sentence_stays_intact_at_display_max_cjk_24(tmp_path, monkeypatch):
    """A 22-char fluent Chinese sentence stays intact as 1 display cue under display_max_cjk=24."""
    short_sentence = "今天我们来演示，如何用智能体高效完成任务吧。"
    assert len(short_sentence) == 22

    synth = PaddedToneSynthesizer(speech_ms_per_char=120)
    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: synth,
    )

    srt = tmp_path / "short22.srt"
    srt.write_text(f"1\n00:00:00,000 --> 00:00:04,000\n{short_sentence}\n", encoding="utf-8")
    out_wav = tmp_path / "short22_dub.wav"

    cfg = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="test-model",
        voice="Kore",
        display_max_cjk=24,
    )
    result = DubbingPipeline(cfg).run(str(srt), str(out_wav), work_dir=str(tmp_path / "parts"))

    assert synth.calls == [short_sentence]
    assert len(result.segments) == 1
    assert result.subtitle_path is not None
    cues = _parse_srt_cues(result.subtitle_path)
    assert len(cues) == 1
    assert cues[0][2] == "今天我们来演示，如何用智能体高效完成任务吧"

    report = json.loads(out_wav.with_suffix(".dubbing.json").read_text(encoding="utf-8"))
    assert report["display_cue_count"] == 1
    assert report["display_timing_sources"] == {
        "word_boundary": 0,
        "intra_word_interpolated": 0,
        "group_estimated": 0,
        "group_exact": 1,
    }


def test_display_max_cjk_zero_disables_display_splitting(tmp_path, monkeypatch):
    """Setting display_max_cjk=0 disables post-WordBoundary display splitting even for 36-char sentences."""
    long_sentence = "今天我想跟大家分享一种全新规划方法，能够让智能体稳定完成任意规模的任务。"
    assert len(long_sentence) == 36

    synth = PaddedToneSynthesizer(speech_ms_per_char=120)
    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: synth,
    )

    srt = tmp_path / "nosplit.srt"
    srt.write_text(f"1\n00:00:00,000 --> 00:00:06,000\n{long_sentence}\n", encoding="utf-8")
    out_wav = tmp_path / "nosplit_dub.wav"

    cfg = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="test-model",
        voice="Kore",
        display_max_cjk=0,
    )
    result = DubbingPipeline(cfg).run(str(srt), str(out_wav), work_dir=str(tmp_path / "parts"))

    assert synth.calls == [long_sentence]
    assert len(result.segments) == 1
    assert result.subtitle_path is not None
    cues = _parse_srt_cues(result.subtitle_path)
    assert len(cues) == 1
    assert cues[0][2] == "今天我想跟大家分享一种全新规划方法，能够让智能体稳定完成任意规模的任务"

    report = json.loads(out_wav.with_suffix(".dubbing.json").read_text(encoding="utf-8"))
    assert report["display_cue_count"] == 1


def test_build_dubbing_config_forwards_display_max_cjk():
    default_cfg = _build_dubbing_config({"dubbing": {"provider": "edge", "voice": "xiaoxiao"}}, {})
    assert default_cfg.display_max_cjk == 24
    assert default_cfg.display_soft_tolerance == 2

    custom_cfg = _build_dubbing_config(
        {"dubbing": {"provider": "edge", "voice": "xiaoxiao", "display_max_cjk": 15}}, {}
    )
    assert custom_cfg.display_max_cjk == 15

    disabled_cfg = _build_dubbing_config(
        {"dubbing": {"provider": "edge", "voice": "xiaoxiao", "display_max_cjk": 0}}, {}
    )
    assert disabled_cfg.display_max_cjk == 0


def _make_mock_group(
    group_id: int,
    start_ms: int,
    end_ms: int,
    text: str,
    *,
    word_boundaries: list[dict] | None = None,
    dubbed_start_ms: int | None = None,
    dubbed_end_ms: int | None = None,
) -> _PhraseGroup:
    seg = DubbingSegment(
        index=group_id,
        start_ms=start_ms,
        end_ms=end_ms,
        text=text,
        dubbed_start_ms=start_ms if dubbed_start_ms is None else dubbed_start_ms,
        dubbed_end_ms=end_ms if dubbed_end_ms is None else dubbed_end_ms,
        boundary_source="group_exact",
    )
    return _PhraseGroup(
        group_id=group_id,
        segments=[seg],
        tts_text=text,
        char_spans=[(0, len(text))],
        start_ms=start_ms,
        end_ms=end_ms,
        actual_start_ms=start_ms,
        actual_end_ms=end_ms,
        trim_start_ms=0,
        speed_factor=1.0,
        word_boundaries=list(word_boundaries or []),
    )


def _assert_cue_invariants(cues: list[tuple[int, int, str]], audio_end_ms: int) -> None:
    assert cues
    for idx, (s, e, text) in enumerate(cues):
        assert text
        assert 0 <= s < e, f"Cue {idx} invalid span: ({s}, {e})"
        assert e <= audio_end_ms, f"Cue {idx} end {e} exceeds audio_end_ms {audio_end_ms}"
        if idx > 0:
            prev_e = cues[idx - 1][1]
            assert prev_e <= s, f"Overlap between cue {idx - 1} end {prev_e} and cue {idx} start {s}"


def test_display_cues_zero_overlap_on_short_adjacent_and_degenerate_segments(monkeypatch):
    """Reproduces review #4: [0, 80] + [80, 230] must produce 0ms overlap and never stretch past bounds."""
    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: FakeSynthesizer(),
    )
    cfg = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="test-model",
        voice="Kore",
        display_max_cjk=24,
    )
    pipeline = DubbingPipeline(cfg)

    # Exact review #4 counterexample: [0, 80] followed by [80, 230]
    groups = [
        _make_mock_group(1, 0, 80, "是。"),
        _make_mock_group(2, 80, 230, "好。"),
    ]
    cues = pipeline._build_display_cues(groups)
    assert len(cues) == 2
    _assert_cue_invariants(cues, audio_end_ms=230)
    assert cues[0][0] == 0 and cues[0][1] <= 80
    assert cues[1][0] == 80 and cues[1][1] <= 230
    assert cues[0][1] <= cues[1][0]

    # Real overlap on short cues: [0, 95] + [80, 230]
    overlapping_short = [
        _make_mock_group(1, 0, 95, "是。"),
        _make_mock_group(2, 80, 230, "好。"),
    ]
    cues_ov = pipeline._build_display_cues(overlapping_short)
    assert len(cues_ov) == 2
    _assert_cue_invariants(cues_ov, audio_end_ms=230)
    assert cues_ov[0][1] == 70

    # Ultra-short overlap where s2 - 10 <= s1: [0, 15] + [8, 230]
    ultra_short = [
        _make_mock_group(1, 0, 15, "是。"),
        _make_mock_group(2, 8, 230, "好。"),
    ]
    cues_ultra = pipeline._build_display_cues(ultra_short)
    assert len(cues_ultra) == 2
    _assert_cue_invariants(cues_ultra, audio_end_ms=230)
    assert cues_ultra[0] == (0, 8, "是")

    # Degenerate same-start cues: [80, 120] + [80, 230] merge cleanly
    same_start = [
        _make_mock_group(1, 80, 120, "是。"),
        _make_mock_group(2, 80, 230, "好。"),
    ]
    cues_same = pipeline._build_display_cues(same_start)
    assert len(cues_same) == 1
    _assert_cue_invariants(cues_same, audio_end_ms=230)
    assert cues_same[0][0] == 80 and cues_same[0][1] == 230


def test_display_cues_merge_tiny_subcue_instead_of_exceeding_audio_bounds(monkeypatch):
    """Splitting a long sentence must never push a tiny tail sub-cue past seg.dubbed_end_ms / grp.actual_end_ms."""
    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: FakeSynthesizer(),
    )
    cfg = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="test-model",
        voice="Kore",
        display_max_cjk=24,
    )
    pipeline = DubbingPipeline(cfg)

    long_sentence = "今天我想跟大家分享一种全新规划方法，能够让智能体稳定完成任意规模的任务。"
    split_idx = long_sentence.index("，") + 1

    # Case 1: Second clause starts at 1940ms inside [0, 2000] -> 60ms tail (< 120ms) must merge, NOT stretch to 2060ms
    wbs = [
        {"text": long_sentence[: split_idx - 1], "offset_ms": 0.0, "duration_ms": 1900.0},
        {"text": long_sentence[split_idx:-1], "offset_ms": 1940.0, "duration_ms": 60.0},
    ]
    grp = _make_mock_group(1, 0, 2000, long_sentence, word_boundaries=wbs)
    cues, sources = pipeline._build_display_cues_with_provenance([grp])
    assert len(cues) == 1
    _assert_cue_invariants(cues, audio_end_ms=2000)
    assert cues[0] == (0, 2000, long_sentence.rstrip("。"))
    assert sources == {
        "word_boundary": 0,
        "intra_word_interpolated": 0,
        "group_estimated": 0,
        "group_exact": 1,
    }

    # Case 2: Total segment duration < 240ms ([0, 200]) stays unsplit inside [0, 200]
    short_grp = _make_mock_group(1, 0, 200, long_sentence, word_boundaries=[])
    cues_short = pipeline._build_display_cues([short_grp])
    assert len(cues_short) == 1
    _assert_cue_invariants(cues_short, audio_end_ms=200)
    assert cues_short[0][0] == 0 and cues_short[0][1] == 200


class CustomWordBoundarySynthesizer:
    """Emits fixed-duration audio with caller-provided WordBoundary events."""

    def __init__(self, duration_ms: int, word_boundaries: list[dict]):
        self.calls: list[str] = []
        self.duration_ms = duration_ms
        self.word_boundaries = word_boundaries

    def synthesize(self, request):
        self.calls.append(request.text)
        tone = (
            Sine(220)
            .to_audio_segment(duration=self.duration_ms, volume=-16.0)
            .set_frame_rate(24000)
        )
        out = Path(request.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tone.export(out, format="wav")
        return SynthesisResult(
            output_path=str(out),
            voice=request.voice or "zh-CN-YunxiNeural",
            format="wav",
            provider_metadata={},
            word_boundaries=list(self.word_boundaries),
        )


def test_display_timing_sources_report_distinguishes_wb_intra_word_and_estimated(
    tmp_path, monkeypatch
):
    """Verify report distinguishes word_boundary edges, intra_word_interpolated cuts, and group_estimated fallbacks."""
    # 1. Split falls strictly INSIDE a multi-character WordBoundary token -> intra_word_interpolated
    unpunctuated = "今天我想跟大家分享一种全新规划方法能够让智能体稳定完成任意规模的任务"
    # Single multi-char token spans the entire 34-char sentence, so any internal cut is intra-word interpolated
    intra_synth = CustomWordBoundarySynthesizer(
        duration_ms=4000,
        word_boundaries=[{"text": unpunctuated, "offset_ms": 0.0, "duration_ms": 4000.0}],
    )
    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: intra_synth,
    )
    srt_intra = tmp_path / "intra.srt"
    srt_intra.write_text(
        f"1\n00:00:00,000 --> 00:00:05,000\n{unpunctuated}\n",
        encoding="utf-8",
    )
    out_intra = tmp_path / "intra_dub.wav"
    cfg = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="test-model",
        voice="Kore",
        trim_silence=False,
        display_max_cjk=24,
    )
    res_intra = DubbingPipeline(cfg).run(
        str(srt_intra), str(out_intra), work_dir=str(tmp_path / "parts_intra")
    )
    assert res_intra.subtitle_path is not None
    cues_intra = _parse_srt_cues(res_intra.subtitle_path)
    assert len(cues_intra) == 2
    _assert_cue_invariants(cues_intra, audio_end_ms=4000)
    report_intra = json.loads(out_intra.with_suffix(".dubbing.json").read_text(encoding="utf-8"))
    assert report_intra["display_cue_count"] == 2
    assert report_intra["display_timing_sources"] == {
        "word_boundary": 0,
        "intra_word_interpolated": 2,
        "group_estimated": 0,
        "group_exact": 0,
    }
    assert sum(report_intra["display_timing_sources"].values()) == report_intra["display_cue_count"]

    # 2. Split falls on real multi-char WordBoundary token edges -> word_boundary
    long_sentence = "今天我想跟大家分享一种全新规划方法，能够让智能体稳定完成任意规模的任务。"
    split_idx = long_sentence.index("，") + 1
    edge_synth = CustomWordBoundarySynthesizer(
        duration_ms=5000,
        word_boundaries=[
            {"text": long_sentence[: split_idx - 1], "offset_ms": 0.0, "duration_ms": 2800.0},
            {"text": long_sentence[split_idx:-1], "offset_ms": 2900.0, "duration_ms": 2100.0},
        ],
    )
    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: edge_synth,
    )
    srt_edge = tmp_path / "edge.srt"
    srt_edge.write_text(
        f"1\n00:00:00,000 --> 00:00:06,000\n{long_sentence}\n",
        encoding="utf-8",
    )
    out_edge = tmp_path / "edge_dub.wav"
    res_edge = DubbingPipeline(cfg).run(
        str(srt_edge), str(out_edge), work_dir=str(tmp_path / "parts_edge")
    )
    assert res_edge.subtitle_path is not None
    cues_edge = _parse_srt_cues(res_edge.subtitle_path)
    assert len(cues_edge) == 2
    _assert_cue_invariants(cues_edge, audio_end_ms=5000)
    assert cues_edge[1][0] == 2900
    report_edge = json.loads(out_edge.with_suffix(".dubbing.json").read_text(encoding="utf-8"))
    assert report_edge["display_timing_sources"] == {
        "word_boundary": 2,
        "intra_word_interpolated": 0,
        "group_estimated": 0,
        "group_exact": 0,
    }

    # 3. TTS provider with NO word_boundaries -> group_estimated
    no_wb_synth = CustomWordBoundarySynthesizer(duration_ms=4000, word_boundaries=[])
    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: no_wb_synth,
    )
    out_est = tmp_path / "est_dub.wav"
    res_est = DubbingPipeline(cfg).run(
        str(srt_edge), str(out_est), work_dir=str(tmp_path / "parts_est")
    )
    assert res_est.subtitle_path is not None
    cues_est = _parse_srt_cues(res_est.subtitle_path)
    assert len(cues_est) == 2
    _assert_cue_invariants(cues_est, audio_end_ms=4000)
    report_est = json.loads(out_est.with_suffix(".dubbing.json").read_text(encoding="utf-8"))
    assert report_est["display_timing_sources"] == {
        "word_boundary": 0,
        "intra_word_interpolated": 0,
        "group_estimated": 2,
        "group_exact": 0,
    }
    assert sum(report_est["display_timing_sources"].values()) == report_est["display_cue_count"]


def test_diagnosis_sentence_pairs_never_glue_without_punctuation(monkeypatch):
    """Reproduces diagnosis.md #1: 对/去/地 complete clauses never run together with zero punctuation."""
    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: FakeSynthesizer(),
    )
    cfg = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="test-model",
        voice="Kore",
    )
    pipeline = DubbingPipeline(cfg)

    pairs = [
        (
            "这感觉不太对",
            "这个新方法就没有这种限制",
            "and it just felt wrong.",
            "This new approach has no such limit.",
        ),
        (
            "你可以直接奔着目标去",
            "但很多工作做完这步",
            "you can head straight toward the goal.",
            "But a lot of work still has fog after that step.",
        ),
        (
            "规划如何到达目的地",
            "这就是它叫 Wayfinder 的原因",
            "planning how to reach the destination.",
            "That is why it is called Wayfinder.",
        ),
    ]

    for left_zh, right_zh, left_en, right_en in pairs:
        # (a) With English source_text ending in '.', _build_phrase_groups keeps them separate
        segs = [
            DubbingSegment(
                index=1,
                start_ms=0,
                end_ms=1500,
                text=left_zh,
                source_text=left_en,
            ),
            DubbingSegment(
                index=2,
                start_ms=1550,
                end_ms=3200,
                text=right_zh,
                source_text=right_en,
            ),
        ]
        groups = pipeline._build_phrase_groups(segs)
        assert len(groups) == 2, f"Expected separate groups for {left_zh!r} + {right_zh!r}"

        # (b) Even with empty source_text, _join_spoken_clauses MUST NOT glue them with zero punct
        joined_no_src = _join_spoken_clauses(left_zh, right_zh, "")
        assert f"{left_zh}{right_zh}" not in joined_no_src
        assert joined_no_src == f"{left_zh}，{right_zh}"

        # (c) With sentence-ending source_left, _join_spoken_clauses inserts Chinese period '。'
        joined_with_src = _join_spoken_clauses(left_zh, right_zh, left_en)
        assert joined_with_src == f"{left_zh}。{right_zh}"

    # Unambiguous dangling particles still join short/tight modifiers without broken commas
    assert _join_spoken_clauses("这是一个很大的", "问题", "") == "这是一个很大的问题"
    assert _join_spoken_clauses("我们可以", "直接开始", "") == "我们可以直接开始"
    # Two long independent CJK clauses never glue with zero punctuation even if left ends in '在'
    long_left = "这就是整个方案最核心的问题所在"
    long_right = "所以接下来我们要重点解决它"
    assert _join_spoken_clauses(long_left, long_right, "") == f"{long_left}，{long_right}"


def test_quote_and_bracket_aware_sentence_boundaries_break_phrase_groups(monkeypatch):
    """Closing quotes/brackets after terminal punctuation close sentence boundaries cleanly."""
    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: FakeSynthesizer(),
    )
    cfg = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="test-model",
        voice="Kore",
    )
    pipeline = DubbingPipeline(cfg)

    for text in ("他说：“没问题。”", "它上面问：“要怎么改？”", 'He shouted "stop!"', 'She asked "why?"'):
        assert _ends_with_sentence_punct(text)
        assert _ends_with_clause_punct(text)

    assert _ends_with_clause_punct("（先做个补充，）")
    assert not _ends_with_sentence_punct("（先做个补充，）")

    quoted_cases = [
        ("他说：“这感觉不太对。”", "下一句应该单独成组", "", ""),
        ("它上面问：“你要选哪个？”", "我马上给出答复", "", ""),
        ("他大喊快停下", "然后大家立刻停了下来", 'He shouted "stop!"', "Everyone stopped right away."),
        ("她轻声问道", "没有人立刻回答", 'She asked "why?"', "Nobody answered at once."),
    ]
    for left_zh, right_zh, left_en, right_en in quoted_cases:
        segs = [
            DubbingSegment(index=1, start_ms=0, end_ms=1400, text=left_zh, source_text=left_en),
            DubbingSegment(index=2, start_ms=1450, end_ms=2900, text=right_zh, source_text=right_en),
        ]
        groups = pipeline._build_phrase_groups(segs)
        assert len(groups) == 2, f"Expected quote-terminated split for {(left_zh, left_en)!r}"


def test_mux_dubbed_audio_sets_192k_aac_bitrate_for_replace_and_mix(tmp_path, monkeypatch):
    """mux_dubbed_audio passes -c:a aac -b:a 192k in both replace-audio and mixed-audio modes."""
    recorded_cmds: list[list[str]] = []

    def fake_run(cmd, check=True, **_kwargs):
        recorded_cmds.append(list(cmd))

    monkeypatch.setattr("videocaptioner.core.dubbing.audio.subprocess.run", fake_run)
    monkeypatch.setattr("videocaptioner.core.dubbing.audio._video_has_audio", lambda _p: True)

    out_replace = tmp_path / "replace.mp4"
    mux_dubbed_audio("in.mp4", "dub.wav", str(out_replace), mix_original_audio=False)

    out_mix = tmp_path / "mix.mp4"
    mux_dubbed_audio("in.mp4", "dub.wav", str(out_mix), mix_original_audio=True)

    assert len(recorded_cmds) == 2
    for cmd in recorded_cmds:
        aac_idx = cmd.index("-c:a")
        assert cmd[aac_idx : aac_idx + 4] == ["-c:a", "aac", "-b:a", "192k"]


def test_long_sentence_dp_keeps_correlative_phrase_intact_and_avoids_overloaded_tail(monkeypatch):
    """Long (>12s) continuous sentence avoids splitting 'between A | and B' and overloaded tail."""
    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: FakeSynthesizer(),
    )
    cfg = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="test-model",
        voice="Kore",
        pause_aware_grouping=True,
    )
    pipeline = DubbingPipeline(cfg)
    segs = [
        DubbingSegment(
            index=143,
            start_ms=450480,
            end_ms=456240,
            text="而且，我们确实可以用科学的方法，来讨论人们如何解读图像，",
            source_text="And there are real scientific ways that we can talk about the way that people interpret images",
        ),
        DubbingSegment(
            index=144,
            start_ms=456240,
            end_ms=460720,
            text="以及杂乱、难以辨认的图像，",
            source_text="and the difference between something that's messy and not easy to recognize",
        ),
        DubbingSegment(
            index=145,
            start_ms=460720,
            end_ms=463040,
            text="和清晰、一目了然的图像之间有什么区别。",
            source_text="and something that's very clear and straightforward.",
        ),
    ]

    # (a) Without speech mask: syntax + density DP chooses [143] + [144, 145]
    groups_no_mask = pipeline._build_phrase_groups(segs)
    assert [[s.index for s in g.segments] for g in groups_no_mask] == [[143], [144, 145]]
    # Full text/word conservation across groups
    assert groups_no_mask[0].tts_text == segs[0].text
    assert segs[1].text in groups_no_mask[1].tts_text
    assert segs[2].text in groups_no_mask[1].tts_text

    # (b) With speech mask (224ms breath at 143->144, continuous speech at 144->145)
    import numpy as np

    mask = np.ones(15000, dtype=bool)
    # 7 frames = 224ms silence just before 456240ms
    boundary_frame = int(456240 // 32)
    mask[boundary_frame - 7 : boundary_frame] = False
    groups_with_mask = pipeline._build_phrase_groups(segs, speech_mask=mask, pause_gap_ms=322)
    assert [[s.index for s in g.segments] for g in groups_with_mask] == [[143], [144, 145]]


def test_long_sentence_dp_prefers_source_clause_comma_over_subject_verb_split(monkeypatch):
    """Source clause comma beats an unpunctuated subject-predicate split even if durations differ."""
    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: FakeSynthesizer(),
    )
    cfg = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="test-model",
        voice="Kore",
    )
    pipeline = DubbingPipeline(cfg)
    segs = [
        DubbingSegment(
            index=50,
            start_ms=0,
            end_ms=4000,
            text="这不是要贬低大家创作的这些出色作品，",
            source_text="That's not to take away from some of this really amazing art that people are doing,",
        ),
        DubbingSegment(
            index=51,
            start_ms=4000,
            end_ms=7520,
            text="而是说，刚开始学像素画的人，",
            source_text="but it is to say that people who are just starting out in pixel art",
        ),
        DubbingSegment(
            index=52,
            start_ms=7520,
            end_ms=10000,
            text="会很难进步，",
            source_text="are going to have a hard time progressing",
        ),
        DubbingSegment(
            index=53,
            start_ms=10000,
            end_ms=12160,
            text="如果一直只用小画布，",
            source_text="if they stay inside of small canvases",
        ),
        DubbingSegment(
            index=54,
            start_ms=12160,
            end_ms=15680,
            text="还拿自己的画跟右边这样的作品比较。",
            source_text="when they're comparing their art to work like this one on the right.",
        ),
    ]
    groups = pipeline._build_phrase_groups(segs)
    assert [[s.index for s in g.segments] for g in groups] == [[50], [51, 52, 53, 54]]

