import json
import math
import wave
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import videocaptioner.core.dubbing.pipeline as pipeline_module
from videocaptioner.core.dubbing import DubbingConfig, DubbingPipeline
from videocaptioner.core.dubbing.global_scheduler import (
    GlobalScheduleParams,
    GlobalScheduleResult,
    ScheduledGroup,
    ScheduleGroupInput,
    compute_perceptual_rate_bounds,
    solve_global_schedule,
)
from videocaptioner.core.dubbing.models import DubbingSegment
from videocaptioner.core.dubbing.pipeline import _PhraseGroup
from videocaptioner.core.speech import SynthesisResult


def _minimum_ms(duration_ms: int, max_rate: float) -> int:
    return math.ceil(Fraction(duration_ms) / Fraction(str(max_rate)))


def _maximum_ms(duration_ms: int, min_rate: float, minimum: int) -> int:
    return max(minimum, math.floor(Fraction(duration_ms) / Fraction(str(min_rate))))


def _objective(
    inputs: list[ScheduleGroupInput],
    scheduled: list[ScheduledGroup],
    *,
    w_start: float = 2.0,
    w_end: float = 0.0,
    w_overrun: float = 20.0,
    w_rate: float = 2.0,
    w_smooth: float = 3.0,
) -> float:
    t = [g.start_ms / 1000.0 for g in scheduled]
    lengths = [g.target_duration_ms / 1000.0 for g in scheduled]
    s = [g.source_start_ms / 1000.0 for g in inputs]
    e = [g.source_end_ms / 1000.0 for g in inputs]
    d = [g.base_duration_ms / 1000.0 for g in inputs]
    value = sum(w_start * (t[i] - s[i]) ** 2 for i in range(len(inputs)))
    value += sum(w_end * (t[i] + lengths[i] - e[i]) ** 2 for i in range(len(inputs)))
    value += sum(
        w_overrun * max(0.0, t[i] + lengths[i] - e[i]) ** 2
        for i in range(len(inputs))
    )
    rates = [lengths[i] / d[i] for i in range(len(inputs))]
    value += sum(w_rate * (rate - 1.0) ** 2 for rate in rates)
    value += sum(w_smooth * (rates[i + 1] - rates[i]) ** 2 for i in range(len(rates) - 1))
    return value


def _assert_feasible_schedule(
    inputs: list[ScheduleGroupInput],
    result,
    *,
    timeline_end: int | None = None,
) -> None:
    assert result.feasible
    assert result.max_constraint_violation_ms == 0.0
    assert len(result.groups) == len(inputs)
    assert result.timeline_end_ms == (
        timeline_end
        if timeline_end is not None
        else max(g.source_end_ms for g in inputs)
    )
    for index, (group, scheduled) in enumerate(zip(inputs, result.groups)):
        assert scheduled.group_id == group.group_id
        assert scheduled.start_ms >= 0
        assert scheduled.target_duration_ms > 0
        assert scheduled.end_ms == scheduled.start_ms + scheduled.target_duration_ms
        rmin = group.min_rate if group.min_rate is not None else 1.0
        rmax = group.max_rate if group.max_rate is not None else 1.20
        minimum = _minimum_ms(group.base_duration_ms, rmax)
        maximum = _maximum_ms(group.base_duration_ms, rmin, minimum)
        assert minimum <= scheduled.target_duration_ms <= maximum
        assert scheduled.target_rate == pytest.approx(
            group.base_duration_ms / scheduled.target_duration_ms
        )
        assert scheduled.overrun_ms == max(0, scheduled.end_ms - group.source_end_ms)
        if index + 1 < len(inputs):
            gap = inputs[index].min_gap_after_ms
            assert scheduled.end_ms + gap <= result.groups[index + 1].start_ms
            assert scheduled.end_ms <= result.groups[index + 1].start_ms
        else:
            assert result.timeline_end_ms is not None
            assert scheduled.end_ms <= result.timeline_end_ms


def test_isolated_short_group_stays_bounded_and_improves_on_naive_schedule():
    inputs = [ScheduleGroupInput(1, 0, 1000, 800, 0)]
    result = solve_global_schedule(inputs)
    _assert_feasible_schedule(inputs, result)
    group = result.groups[0]
    assert group.overrun_ms == 0
    assert group.start_ms == 0
    assert group.target_duration_ms == 800
    assert group.target_rate == 1.0
    assert result.iterations == 1
    assert result.converged is True
    assert result.termination_reason == "converged"
    assert result.final_primal_residual is not None
    assert result.final_primal_residual < 5e-4
    assert result.objective_value == 0.0
    naive = [
        ScheduledGroup(
            group_id=1,
            start_ms=150,
            target_duration_ms=800,
            end_ms=950,
            target_rate=1.0,
            overrun_ms=0,
        )
    ]
    assert result.objective_value < _objective(inputs, naive)


def test_explicit_min_rate_below_one_allows_slowdown_when_requested():
    inputs = [ScheduleGroupInput(1, 0, 1000, 800, 0, min_rate=0.90)]
    result = solve_global_schedule(
        inputs,
        GlobalScheduleParams(min_rate=0.90, w_end=0.35, tol=1e-7),
    )
    _assert_feasible_schedule(inputs, result)
    group = result.groups[0]
    assert group.target_duration_ms > 800
    assert group.target_duration_ms <= _maximum_ms(
        800, 0.90, _minimum_ms(800, 1.20)
    )
    assert group.target_rate < 1.0


def test_isolated_long_group_uses_hard_speed_cap_without_truncation():
    inputs = [ScheduleGroupInput(1, 0, 1000, 2000, 0)]
    result = solve_global_schedule(
        inputs, GlobalScheduleParams(timeline_end_ms=3000)
    )
    _assert_feasible_schedule(inputs, result, timeline_end=3000)
    group = result.groups[0]
    assert group.start_ms == 0
    assert group.target_duration_ms == _minimum_ms(2000, 1.20) == 1667
    assert group.target_rate == pytest.approx(2000 / 1667)
    assert group.overrun_ms == 667


def test_tight_chain_redistributes_slack_backward_and_forward():
    backward_inputs = [
        ScheduleGroupInput(1, 0, 2000, 2200, 0),
        ScheduleGroupInput(2, 2050, 3050, 1300, 50),
        ScheduleGroupInput(3, 3100, 5100, 2500, 0),
    ]
    backward = solve_global_schedule(backward_inputs, GlobalScheduleParams(tol=1e-7))
    _assert_feasible_schedule(backward_inputs, backward)
    assert backward.groups[1].start_ms < 2050
    assert backward.groups[1].end_ms + 50 <= backward.groups[2].start_ms
    assert backward.groups[0].end_ms <= backward.groups[1].start_ms
    assert backward.groups[-1].end_ms <= 5100
    assert backward.groups[0].target_rate > 1.0

    forward_inputs = [
        ScheduleGroupInput(1, 0, 800, 1200, 25),
        ScheduleGroupInput(2, 825, 2825, 800, 0),
    ]
    forward = solve_global_schedule(forward_inputs, GlobalScheduleParams(tol=1e-7))
    _assert_feasible_schedule(forward_inputs, forward)
    assert forward.groups[0].target_duration_ms == _minimum_ms(1200, 1.20)
    assert forward.groups[1].start_ms > 825
    assert forward.groups[0].end_ms + 25 <= forward.groups[1].start_ms


def test_smoothness_penalty_visibly_reduces_adjacent_rate_jumps():
    inputs = [
        ScheduleGroupInput(1, 0, 2000, 1300, 25),
        ScheduleGroupInput(2, 2050, 3050, 1500, 25),
        ScheduleGroupInput(3, 3100, 5100, 1400, 25),
        ScheduleGroupInput(4, 5150, 7150, 1700, 0),
    ]
    smooth = solve_global_schedule(
        inputs,
        GlobalScheduleParams(w_smooth=4.0, max_iter=800, tol=1e-7),
    )
    no_smooth = solve_global_schedule(
        inputs,
        GlobalScheduleParams(w_smooth=0.0, max_iter=800, tol=1e-7),
    )
    _assert_feasible_schedule(inputs, smooth)
    _assert_feasible_schedule(inputs, no_smooth)
    smooth_rates = [g.target_rate for g in smooth.groups]
    no_smooth_rates = [g.target_rate for g in no_smooth.groups]
    smooth_jumps = [abs(a - b) for a, b in zip(smooth_rates, smooth_rates[1:])]
    no_smooth_jumps = [abs(a - b) for a, b in zip(no_smooth_rates, no_smooth_rates[1:])]
    assert max(smooth_jumps) < max(no_smooth_jumps) * 0.5
    assert sum(smooth_jumps) < sum(no_smooth_jumps) * 0.5
    assert smooth.objective_value > no_smooth.objective_value


def test_global_solver_is_deterministic():
    inputs = [
        ScheduleGroupInput(1, 0, 1500, 1400, 25),
        ScheduleGroupInput(2, 1550, 3050, 2800, 25),
        ScheduleGroupInput(3, 3100, 4600, 1500, 0),
    ]
    first = solve_global_schedule(inputs)
    second = solve_global_schedule(inputs)
    assert first.groups == second.groups
    assert first.objective_value == second.objective_value
    assert first.iterations == second.iterations


def test_infeasible_timeline_fails_without_silent_truncation():
    inputs = [ScheduleGroupInput(1, 0, 1000, 2000, 0)]
    result = solve_global_schedule(inputs)
    assert result.feasible is False
    assert result.iterations == 0
    assert result.converged is False
    assert result.termination_reason == "infeasible_timeline"
    assert result.final_primal_residual is None
    assert result.final_dual_residual is None
    assert result.minimum_required_timeline_end_ms == _minimum_ms(2000, 1.20) == 1667
    assert result.timeline_end_ms == 1000
    assert result.infeasible_reason is not None
    assert "exceeds timeline end" in result.infeasible_reason
    assert result.max_constraint_violation_ms == 667.0
    assert all(
        group.target_duration_ms >= _minimum_ms(inputs[i].base_duration_ms, 1.20)
        for i, group in enumerate(result.groups)
    )


def _make_stress_case(rng: np.random.Generator, kind: str) -> list[ScheduleGroupInput]:
    if kind == "single":
        window = int(rng.integers(600, 3200))
        start = int(rng.integers(0, 500))
        duration = max(40, int(round(window * rng.uniform(0.4, 1.1))))
        return [ScheduleGroupInput(1, start, start + window, duration, 0)]
    if kind == "infeasible":
        groups: list[ScheduleGroupInput] = []
        cursor = 0
        for index in range(int(rng.integers(2, 6))):
            window = int(rng.integers(200, 700))
            gap = int(rng.integers(10, 80))
            duration = int(window * 1.45) + 120
            groups.append(
                ScheduleGroupInput(index + 1, cursor, cursor + window, duration, gap)
            )
            cursor += window + gap
        groups[-1] = ScheduleGroupInput(
            groups[-1].group_id,
            groups[-1].source_start_ms,
            groups[-1].source_end_ms,
            groups[-1].base_duration_ms,
            0,
        )
        return groups

    count = int(rng.integers(3, 14))
    if kind == "burst":
        gaps = rng.integers(0, 35, count)
        windows = rng.integers(500, 1600, count)
        durations = np.round(windows * rng.uniform(0.7, 1.2, count)).astype(int)
    elif kind == "silence":
        gaps = rng.integers(300, 1600, count)
        windows = rng.integers(500, 2200, count)
        durations = np.round(windows * rng.uniform(0.5, 1.1, count)).astype(int)
    elif kind == "short":
        gaps = rng.integers(10, 120, count)
        windows = rng.integers(180, 620, count)
        durations = np.round(windows * rng.uniform(0.35, 0.95, count)).astype(int)
    else:  # overrun mix: half 1.5x overruns, half very short cues
        gaps = rng.integers(5, 100, count)
        windows = rng.integers(500, 1800, count)
        durations = np.empty(count, dtype=int)
        for index in range(count):
            factor = 1.5 if index % 2 == 0 else 0.3
            durations[index] = max(30, int(round(windows[index] * factor)))
    gaps[-1] = 0
    starts = np.concatenate(([0], np.cumsum(windows[:-1] + gaps[:-1])))
    ends = starts + windows
    timeline_end = int(ends[-1])

    minimums = np.ceil(durations / 1.2).astype(int)
    total_gaps = int(gaps[:-1].sum())
    if int(minimums.sum()) + total_gaps > timeline_end:
        available_for_durations = max(1, timeline_end - total_gaps)
        scale = available_for_durations / max(1, int(minimums.sum())) * 0.97
        durations = np.maximum(20, np.floor(durations * scale).astype(int))
        minimums = np.ceil(durations / 1.2).astype(int)
        while int(minimums.sum()) + total_gaps > timeline_end:
            index = int(np.argmax(durations))
            if durations[index] <= 20:
                break
            durations[index] -= 1
            minimums = np.ceil(durations / 1.2).astype(int)

    return [
        ScheduleGroupInput(
            group_id=index + 1,
            source_start_ms=int(starts[index]),
            source_end_ms=int(ends[index]),
            base_duration_ms=int(durations[index]),
            min_gap_after_ms=int(gaps[index]),
        )
        for index in range(count)
    ]


def test_synthetic_property_based_stress_suite_has_56_cases():
    rng = np.random.default_rng(20261216)
    plan = (
        ["single"] * 4
        + ["burst"] * 12
        + ["silence"] * 12
        + ["short"] * 10
        + ["overrun"] * 12
        + ["infeasible"] * 6
    )
    assert len(plan) == 56
    feasible_cases = 0
    infeasible_cases = 0
    for kind in plan:
        inputs = _make_stress_case(rng, kind)
        result = solve_global_schedule(inputs)
        if kind == "infeasible":
            assert result.feasible is False
            assert result.infeasible_reason is not None
            assert result.minimum_required_timeline_end_ms is not None
            assert result.timeline_end_ms is not None
            assert result.minimum_required_timeline_end_ms > result.timeline_end_ms
            infeasible_cases += 1
            continue
        feasible_cases += 1
        _assert_feasible_schedule(inputs, result)
        for index, group in enumerate(inputs):
            assert result.groups[index].target_duration_ms >= _minimum_ms(
                group.base_duration_ms, 1.20
            )
            assert result.groups[index].target_duration_ms <= group.base_duration_ms
        if len(inputs) > 1:
            assert all(
                result.groups[i].end_ms <= result.groups[i + 1].start_ms
                for i in range(len(inputs) - 1)
            )
    assert feasible_cases == 50
    assert infeasible_cases == 6


def test_solver_speed_under_50ms_for_500_groups():
    rng = np.random.default_rng(11)
    count = 500
    gaps = rng.integers(200, 800, count)
    gaps[-1] = 0
    windows = rng.integers(1000, 1600, count)
    starts = np.concatenate(([0], np.cumsum(windows[:-1] + gaps[:-1])))
    ends = starts + windows
    durations = np.maximum(100, (windows * rng.uniform(0.25, 0.6, count)).astype(int))
    inputs = [
        ScheduleGroupInput(
            group_id=index + 1,
            source_start_ms=int(starts[index]),
            source_end_ms=int(ends[index]),
            base_duration_ms=int(durations[index]),
            min_gap_after_ms=int(gaps[index]),
        )
        for index in range(count)
    ]
    solve_global_schedule(inputs)  # warm up NumPy / BLAS paths
    timings = []
    result = None
    for _ in range(3):
        result = solve_global_schedule(inputs)
        assert result.feasible
        assert result.max_constraint_violation_ms == 0.0
        timings.append(result.solve_ms)
    assert sorted(timings)[1] < 50.0, f"N=500 median solve time {timings} ms"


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


class DeterministicSpeechSynthesizer:
    def __init__(
        self,
        *,
        supports_request_speed: bool = True,
        ms_per_char: float = 160.0,
    ):
        self.supports_request_speed = supports_request_speed
        self.ms_per_char = ms_per_char
        self.config = SimpleNamespace(speed=1.05)
        self.calls: list[SimpleNamespace] = []

    def synthesize(self, request):
        if request.speed is not None and self.supports_request_speed:
            requested_speed = float(request.speed)
        else:
            requested_speed = float(self.config.speed)
        duration_ms = max(60, int(round(len(request.text) * self.ms_per_char / requested_speed)))
        _write_tone_wav(request.output_path, duration_ms)
        self.calls.append(
            SimpleNamespace(
                text=request.text,
                speed=request.speed,
                requested_speed=requested_speed,
                duration_ms=duration_ms,
            )
        )
        return SynthesisResult(
            output_path=str(request.output_path),
            voice=request.voice or "mock",
            format="wav",
            provider_metadata={},
        )


def _install_mock_synthesizer(monkeypatch, synth: Any) -> None:
    def factory(config):
        synth.config = config
        return synth

    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer", factory
    )


def _format_ts(ms: int) -> str:
    hours, remainder = divmod(ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _write_srt(path: Path, groups: list[tuple[int, int, str]]) -> None:
    blocks = []
    for index, (start_ms, end_ms, text) in enumerate(groups, 1):
        blocks.append(
            f"{index}\n{_format_ts(start_ms)} --> {_format_ts(end_ms)}\n{text}\n"
        )
    path.write_text("\n".join(blocks), encoding="utf-8")


def _base_config(**options) -> DubbingConfig:
    defaults: dict[str, Any] = dict(
        provider="gemini",
        api_key="test",
        base_url="",
        model="mock-model",
        voice="Kore",
        speed=1.05,
        trim_silence=False,
        max_speed=1.20,
        tts_workers=2,
    )
    defaults.update(options)
    return DubbingConfig(**defaults)


def test_legacy_scheduler_remains_default_and_report_schema_unchanged(tmp_path, monkeypatch):
    synth = DeterministicSpeechSynthesizer(ms_per_char=100.0)
    _install_mock_synthesizer(monkeypatch, synth)
    subtitle = tmp_path / "legacy.srt"
    _write_srt(subtitle, [(0, 3000, "这是旧调度器的回归测试字幕。")])
    config = _base_config()
    assert config.scheduler == "legacy"
    assert config.pilot_speed_calibration is False
    assert config.global_qp_min_rate == 1.0
    assert config.global_qp_native_deadzone == 0.12
    output = tmp_path / "legacy.wav"
    DubbingPipeline(config).run(str(subtitle), str(output), work_dir=str(tmp_path / "parts"))
    report = json.loads(output.with_suffix(".dubbing.json").read_text(encoding="utf-8"))
    assert "scheduler" not in report
    assert "global_qp_stats" not in report
    assert "pilot_calibration_stats" not in report
    assert report["native_resynthesis_stats"]
    assert synth.calls[0].speed is None
    assert config.speed == 1.05
    group = report["groups"][0]
    assert group["actual_end_ms"] <= group["source_end_ms"]


def test_raw_cache_key_reuses_pilot_probe_and_separates_calibrated_speed():
    pipeline = DubbingPipeline(
        DubbingConfig("edge", "", "", "edge-tts", voice="voice", speed=1.05)
    )
    segment = DubbingSegment(
        index=1,
        start_ms=0,
        end_ms=1000,
        text="text",
        voice="voice",
        style_prompt="",
        clone_audio_path=None,
        clone_audio_text=None,
    )
    pilot = pipeline._raw_cache_key("text", segment, speed=1.0)
    base_at_one = pipeline._raw_cache_key("text", segment, speed=1.0)
    base_at_original = pipeline._raw_cache_key("text", segment, speed=1.05)
    calibrated = pipeline._raw_cache_key("text", segment, speed=0.95)
    assert pilot == base_at_one
    assert pilot != base_at_original
    assert calibrated != base_at_original
    assert calibrated != pilot


def test_global_qp_pilot_end_to_end_uses_unified_native_pass_and_hard_invariants(
    tmp_path, monkeypatch
):
    synth = DeterministicSpeechSynthesizer(ms_per_char=160.0)
    _install_mock_synthesizer(monkeypatch, synth)
    subtitle = tmp_path / "global.srt"
    cues = []
    for index in range(5):
        start = index * 2800 + (100 if index % 2 else 0)
        cues.append(
            (
                start,
                start + 2400,
                f"这是第{index + 1}组用于测试全局调度的中文字幕内容。",
            )
        )
    _write_srt(subtitle, cues)
    config = _base_config(
        scheduler="global_qp",
        pilot_speed_calibration=True,
        pilot_sample_size=3,
        global_qp_min_rate=0.90,
        global_qp_native_deadzone=0.05,
    )
    output = tmp_path / "global.wav"
    DubbingPipeline(config).run(str(subtitle), str(output), work_dir=str(tmp_path / "parts"))
    report = json.loads(output.with_suffix(".dubbing.json").read_text(encoding="utf-8"))

    assert config.speed == 1.05
    assert report["speed"] == 1.05
    assert report["scheduler"] == "global_qp"
    assert report["effective_base_speed"] == report["pilot_calibration_stats"]["calibrated_speed"]
    assert report["effective_base_speed"] == 1.12
    pilot = report["pilot_calibration_stats"]
    assert pilot["enabled"] is True
    assert pilot["candidates"] == 3
    assert pilot["synthesis_requests"] == 3
    assert pilot["calibrated_speed"] == 1.12
    assert pilot["clamped"] is True

    qp = report["global_qp_stats"]
    assert qp["pass_a"]["feasible"] is True
    assert qp["pass_b"]["feasible"] is True
    native = qp["native_resynthesis"]
    assert native["enabled"] is True
    assert native["candidates"] > 0
    assert native["accepted"] > 0
    assert native["accepted"] + native["fallback"] == native["candidates"]
    assert native["synthesis_requests"] == native["candidates"]
    assert len(native["groups"]) == native["candidates"]
    assert qp["native_slow_plus_atempo_count"] == 0
    assert qp["base_synthesis_requests"] == 5
    assert qp["total_tts_requests"] == 5 + pilot["synthesis_requests"] + native["synthesis_requests"]
    assert qp["actual_uncached_http_requests"] == qp["total_tts_requests"]
    assert qp["logical_tts_requests"] == (
        len(report["groups"]) + pilot["candidates"] + native["candidates"]
    )

    groups = report["groups"]
    for current, following in zip(groups, groups[1:]):
        assert current["actual_end_ms"] <= following["actual_start_ms"]
    assert groups[0]["actual_start_ms"] >= 0
    assert groups[-1]["actual_end_ms"] <= max(cue[1] for cue in cues)
    for group in groups:
        assert group["coverage_fill_rate"] == 1.0
        assert "native_slow+atempo" not in group["speed_method"]
        assert Fraction(
            group["initial_trimmed_duration_ms"], group["fitted_duration_ms"]
        ) <= Fraction("1.20")

    native_request_speeds = [
        detail["request_speed"] for detail in native["groups"]
    ]
    observed_native_calls = [
        call
        for call in synth.calls
        if call.requested_speed not in (1.0, report["effective_base_speed"])
    ]
    assert sorted(call.requested_speed for call in observed_native_calls) == sorted(
        native_request_speeds
    )


def test_elastic_net_l1_l2_dead_stop_and_outlier_escape():
    inputs = [
        ScheduleGroupInput(
            1, 0, 1072, 1304, 61, max_rate=1.35, soft_max_rate=1.20
        ),
        ScheduleGroupInput(
            2, 1133, 2540, 1666, 70, max_rate=1.35, soft_max_rate=1.20
        ),
        ScheduleGroupInput(
            3, 2610, 3732, 1338, 0, max_rate=1.35, soft_max_rate=1.20
        ),
    ]
    l2_only = solve_global_schedule(
        inputs,
        GlobalScheduleParams(
            max_rate=1.35,
            soft_max_rate=1.20,
            w_soft_speed=250.0,
            timeline_end_ms=3732,
            w_soft_speed_l1=0.0,
        ),
    )
    elastic_net = solve_global_schedule(
        inputs,
        GlobalScheduleParams(
            max_rate=1.35,
            soft_max_rate=1.20,
            w_soft_speed=250.0,
            timeline_end_ms=3732,
            w_soft_speed_l1=12.0,
        ),
    )
    _assert_feasible_schedule(inputs, l2_only, timeline_end=3732)
    _assert_feasible_schedule(inputs, elastic_net, timeline_end=3732)
    max_l2_rate = max(group.target_rate for group in l2_only.groups)
    max_elastic_net_rate = max(group.target_rate for group in elastic_net.groups)
    assert 1.20 < max_l2_rate <= 1.23
    assert max_elastic_net_rate <= 1.20 + 1e-9

    outlier_inputs = [
        ScheduleGroupInput(1, 0, 1200, 1500, 0, max_rate=1.35)
    ]
    outlier = solve_global_schedule(
        outlier_inputs,
        GlobalScheduleParams(
            max_rate=1.35,
            soft_max_rate=1.20,
            w_soft_speed=250.0,
            w_soft_speed_l1=12.0,
            timeline_end_ms=1200,
        ),
    )
    _assert_feasible_schedule(outlier_inputs, outlier, timeline_end=1200)
    assert outlier.groups[0].overrun_ms == 0
    assert 1.20 < outlier.groups[0].target_rate <= 1.35
    assert outlier.groups[0].target_duration_ms >= _minimum_ms(1500, 1.35)


def test_perceptual_dual_coordinate_bounds_and_feasibility_relaxation():
    fast = compute_perceptual_rate_bounds(
        [1000, 1200],
        [5.0, 7.8],
        [100, 0],
        2200,
        base_speed=1.12,
        min_rate=1.0,
        max_speed=1.35,
        soft_max_rate=1.20,
        abs_soft_speed=1.28,
        abs_hard_speed=1.40,
    )
    expected_abs_hard = 1.40 / 1.12
    expected_abs_soft = 1.28 / 1.12
    assert fast.hard_rates == pytest.approx(
        [expected_abs_hard, expected_abs_hard], abs=1e-9
    )
    assert fast.soft_rates == pytest.approx(
        [expected_abs_soft, expected_abs_soft], abs=1e-9
    )
    assert fast.stats["enabled"] is True
    assert fast.stats["hard_capped_by_abs_count"] == 2
    assert fast.stats["soft_capped_by_abs_count"] == 2
    assert fast.stats["perceptual_hard_cap_relaxed"] is False

    cps = compute_perceptual_rate_bounds(
        [1000, 1200],
        [5.0, 7.8],
        [100, 0],
        2200,
        base_speed=1.0,
        min_rate=1.0,
        max_speed=1.35,
        soft_max_rate=1.20,
        soft_max_cps=6.8,
        hard_max_cps=8.0,
    )
    assert cps.hard_rates[0] == pytest.approx(1.35, abs=1e-9)
    assert cps.soft_rates[0] == pytest.approx(1.20, abs=1e-9)
    assert cps.hard_rates[1] == pytest.approx(8.0 / 6.5, abs=1e-9)
    assert cps.soft_rates[1] == pytest.approx(6.8 / 6.5, abs=1e-9)
    assert cps.stats["hard_capped_by_cps_count"] == 1
    assert cps.stats["soft_capped_by_cps_count"] == 1

    single_tier = compute_perceptual_rate_bounds(
        [1000, 1200],
        [5.0, 7.8],
        [100, 0],
        2200,
        base_speed=1.12,
        min_rate=1.0,
        max_speed=1.35,
        soft_max_rate=None,
        abs_soft_speed=1.28,
        abs_hard_speed=1.40,
        soft_max_cps=6.8,
        hard_max_cps=8.0,
    )
    assert single_tier.hard_rates == [1.35, 1.35]
    assert single_tier.soft_rates == [None, None]
    assert single_tier.stats["enabled"] is False

    relaxed = compute_perceptual_rate_bounds(
        [1200, 1200],
        [1.0, 1.0],
        [250, 0],
        2200,
        base_speed=1.0,
        min_rate=1.0,
        max_speed=1.35,
        soft_max_rate=1.20,
        abs_hard_speed=1.20,
    )
    assert relaxed.hard_rates == [1.35, 1.35]
    assert relaxed.soft_rates == [1.20, 1.20]
    assert relaxed.stats["perceptual_hard_cap_relaxed"] is True
    assert relaxed.stats["minimum_required_before_relax_ms"] == 2250
    assert relaxed.stats["minimum_required_timeline_end_ms"] == 2028


def test_pause_weighted_smoothness_kernel():
    inputs = [
        ScheduleGroupInput(1, 0, 1000, 1100, 0, max_rate=1.35),
        ScheduleGroupInput(2, 1000, 2000, 1350, 0, max_rate=1.35),
        ScheduleGroupInput(3, 5000, 6000, 1100, 0, max_rate=1.35),
        ScheduleGroupInput(4, 9000, 10000, 1350, 0, max_rate=1.35),
    ]
    uniform = solve_global_schedule(
        inputs,
        GlobalScheduleParams(
            max_rate=1.35,
            w_smooth=3.0,
            smooth_pause_decay_ms=0.0,
            timeline_end_ms=10000,
        ),
    )
    paused = solve_global_schedule(
        inputs,
        GlobalScheduleParams(
            max_rate=1.35,
            w_smooth=3.0,
            smooth_pause_decay_ms=1000.0,
            timeline_end_ms=10000,
        ),
    )
    _assert_feasible_schedule(inputs, uniform, timeline_end=10000)
    _assert_feasible_schedule(inputs, paused, timeline_end=10000)
    uniform_rates = [group.target_rate for group in uniform.groups]
    paused_rates = [group.target_rate for group in paused.groups]
    back_to_back_jump = abs(paused_rates[1] - paused_rates[0])
    post_pause_jump = abs(paused_rates[3] - paused_rates[2])
    assert back_to_back_jump < post_pause_jump * 0.5
    uniform_post_pause_jump = abs(uniform_rates[3] - uniform_rates[2])
    assert uniform_post_pause_jump < post_pause_jump * 0.5
    assert uniform.objective_value == pytest.approx(
        _objective(inputs, uniform.groups), abs=1e-5
    )
    assert paused.objective_value < _objective(inputs, paused.groups) - 1e-3


def test_estimate_provider_rate_gain_beta_recovery_and_prior_fallback():
    beta_true = 0.92
    base_speed = 1.08
    probe_durations = [1000, 1200, 800, 1500, 900, 1100, 1000]
    base_durations = {
        index + 1: int(round(duration * base_speed ** (-beta_true)))
        for index, duration in enumerate(probe_durations)
    }
    base_durations[7] = 9000
    samples = [
        {"group_id": index + 1, "ok": True, "trimmed_duration_ms": duration}
        for index, duration in enumerate(probe_durations)
    ]
    samples.append(
        {"group_id": 99, "ok": False, "trimmed_duration_ms": 1000}
    )
    beta, source = pipeline_module.estimate_provider_rate_gain_beta(
        samples, base_durations, base_speed=base_speed
    )
    assert source == "pilot_empirical"
    assert beta == pytest.approx(beta_true, abs=0.01)

    prior_beta, prior_source = pipeline_module.estimate_provider_rate_gain_beta(
        samples[:3],
        {
            index + 1: int(round(duration * 1.02 ** (-beta_true)))
            for index, duration in enumerate(probe_durations[:3])
        },
        base_speed=1.02,
    )
    assert (prior_beta, prior_source) == (0.97, "prior")

    few_beta, few_source = pipeline_module.estimate_provider_rate_gain_beta(
        samples[:2], base_durations, base_speed=base_speed
    )
    assert (few_beta, few_source) == (0.97, "prior")

    slow_durations = {
        index + 1: int(round(duration * 0.96 ** (-0.92)))
        for index, duration in enumerate(probe_durations[:6])
    }
    slow_beta, slow_source = pipeline_module.estimate_provider_rate_gain_beta(
        samples[:6], slow_durations, base_speed=0.96
    )
    assert slow_source == "pilot_empirical"
    assert slow_beta == pytest.approx(0.92, abs=0.01)


class NonlinearSpeechSynthesizer:
    def __init__(self, *, beta: float = 0.92, ms_per_char: float = 95.0):
        self.supports_request_speed = True
        self.beta = beta
        self.ms_per_char = ms_per_char
        self.config = SimpleNamespace(speed=1.05)
        self.calls: list[SimpleNamespace] = []

    def synthesize(self, request):
        if request.speed is not None and self.supports_request_speed:
            requested_speed = float(request.speed)
        else:
            requested_speed = float(self.config.speed)
        base_duration_ms = max(60.0, len(request.text) * self.ms_per_char)
        duration_ms = max(
            60, int(round(base_duration_ms * (requested_speed ** (-self.beta))))
        )
        _write_tone_wav(request.output_path, duration_ms)
        self.calls.append(
            SimpleNamespace(
                text=request.text,
                speed=request.speed,
                requested_speed=requested_speed,
                duration_ms=duration_ms,
            )
        )
        return SynthesisResult(
            output_path=str(request.output_path),
            voice=request.voice or "mock",
            format="wav",
            provider_metadata={},
        )


def test_pipeline_empirical_rate_gain_beta_and_compensated_native_request(
    tmp_path, monkeypatch
):
    synth = NonlinearSpeechSynthesizer(beta=0.92, ms_per_char=95.0)
    _install_mock_synthesizer(monkeypatch, synth)
    subtitle = tmp_path / "beta.srt"
    template = "这是第{n}段用于测试非线性语速估计字幕内容"
    assert len(template.format(n=1)) == 20
    cues: list[tuple[int, int, str]] = []
    cursor = 0
    for index in range(1, 5):
        cues.append((cursor, cursor + 2000, template.format(n=index)))
        cursor += 2100
    cues.append((cursor, cursor + 1500, template.format(n=5)))
    _write_srt(subtitle, cues)
    config = _base_config(
        scheduler="global_qp",
        pilot_speed_calibration=True,
        pilot_sample_size=4,
        speed=1.05,
        max_speed=1.35,
        global_qp_native_deadzone=0.05,
        merge_phrases=False,
    )
    output = tmp_path / "beta.wav"
    DubbingPipeline(config).run(
        str(subtitle), str(output), work_dir=str(tmp_path / "parts")
    )
    report = json.loads(
        output.with_suffix(".dubbing.json").read_text(encoding="utf-8")
    )
    base_speed = float(report["effective_base_speed"])
    assert abs(base_speed - 1.0) >= 0.03
    qp = report["global_qp_stats"]
    assert qp["rate_gain_beta_source"] == "pilot_empirical"
    assert qp["rate_gain_beta"] == pytest.approx(0.92, abs=0.02)
    native = qp["native_resynthesis"]
    assert native["candidates"] >= 1
    compensated_difference_seen = False
    for detail in native["groups"]:
        target_rate = float(detail["target_rate"])
        expected = round(
            base_speed * target_rate ** (1.0 / 0.92), 2
        )
        assert detail["request_speed"] == pytest.approx(expected, abs=0.015)
        if detail["request_speed"] != detail["uncompensated_request_speed"]:
            compensated_difference_seen = True
    assert compensated_difference_seen
    groups = report["groups"]
    for current, following in zip(groups, groups[1:]):
        assert current["actual_end_ms"] <= following["actual_start_ms"]
    assert all(
        Fraction(group["initial_trimmed_duration_ms"], group["fitted_duration_ms"])
        <= Fraction("1.35")
        for group in groups
    )
    assert qp["perceptual_bounds_stats"]["enabled"] is False


def test_global_qp_native_only_deadzone_skips_tiny_atempo(
    tmp_path, monkeypatch
):
    synth = DeterministicSpeechSynthesizer(ms_per_char=94.3333333333)
    _install_mock_synthesizer(monkeypatch, synth)
    subtitle = tmp_path / "native_only.srt"
    _write_srt(
        subtitle,
        [
            (0, 1000, "这是一段测试语速的字幕啊"),
            (5000, 6000, "好的呀。"),
        ],
    )
    config = _base_config(
        scheduler="global_qp",
        pilot_speed_calibration=False,
        speed=1.0,
        max_speed=1.35,
        global_qp_native_deadzone=0.05,
        merge_phrases=False,
    )
    fitted_group_ids: list[int] = []
    real_fit = pipeline_module.DubbingPipeline._fit_group_audio

    def tracking_fit(self, grp, plan, work, tail_budget_ms, *, minimum_ms=None):
        fitted_group_ids.append(grp.group_id)
        return real_fit(
            self, grp, plan, work, tail_budget_ms, minimum_ms=minimum_ms
        )

    monkeypatch.setattr(
        pipeline_module.DubbingPipeline, "_fit_group_audio", tracking_fit
    )
    output = tmp_path / "native_only.wav"
    DubbingPipeline(config).run(
        str(subtitle), str(output), work_dir=str(tmp_path / "parts")
    )
    report = json.loads(
        output.with_suffix(".dubbing.json").read_text(encoding="utf-8")
    )
    qp = report["global_qp_stats"]
    assert qp["native_only_count"] >= 1
    assert qp["native_plus_atempo_count"] == 0
    assert 1 not in fitted_group_ids
    first = report["groups"][0]
    assert first["native_speed_factor"] > 1.0
    assert first["atempo_factor"] == 1.0
    assert first["fitted_duration_ms"] == first["trimmed_duration_ms"]
    assert first["speed_method"] == "native_rate"
    groups = report["groups"]
    for current, following in zip(groups, groups[1:]):
        assert current["actual_end_ms"] <= following["actual_start_ms"]
    for group in groups:
        assert Fraction(
            group["initial_trimmed_duration_ms"], group["fitted_duration_ms"]
        ) <= Fraction("1.35")
    assert qp["perceptual_bounds_stats"]["max_fitted_cps"] > 0
    assert qp["perceptual_bounds_stats"]["max_absolute_provider_speed"] > 0


def test_perceptual_config_validation_and_elastic_pipeline_stats(
    tmp_path, monkeypatch
):
    invalid_options = [
        {"global_qp_w_soft_speed_l1": -1.0},
        {"global_qp_abs_soft_speed": 0.95},
        {"global_qp_abs_soft_speed": 1.5, "global_qp_abs_hard_speed": 1.4},
        {"global_qp_soft_max_cps": 0.0},
        {"global_qp_soft_max_cps": 8.5, "global_qp_hard_max_cps": 8.0},
        {"global_qp_smooth_pause_decay_ms": -1.0},
    ]
    for options in invalid_options:
        with pytest.raises(ValueError):
            DubbingPipeline(_base_config(**options))

    synth = DeterministicSpeechSynthesizer(ms_per_char=95.0)
    _install_mock_synthesizer(monkeypatch, synth)
    subtitle = tmp_path / "perceptual.srt"
    _write_srt(
        subtitle,
        [
            (0, 1000, "这是一段测试语速的字幕啊"),
            (1500, 4500, "好的呀。"),
        ],
    )
    config = _base_config(
        scheduler="global_qp",
        pilot_speed_calibration=False,
        speed=1.12,
        max_speed=1.35,
        global_qp_soft_max_rate=1.20,
        global_qp_abs_soft_speed=1.28,
        global_qp_abs_hard_speed=1.40,
        global_qp_soft_max_cps=6.8,
        global_qp_hard_max_cps=8.0,
        global_qp_native_deadzone=0.05,
        merge_phrases=False,
    )
    output = tmp_path / "perceptual.wav"
    DubbingPipeline(config).run(
        str(subtitle), str(output), work_dir=str(tmp_path / "parts")
    )
    report = json.loads(
        output.with_suffix(".dubbing.json").read_text(encoding="utf-8")
    )
    qp = report["global_qp_stats"]
    bounds = qp["perceptual_bounds_stats"]
    assert bounds["enabled"] is True
    assert (
        bounds["hard_capped_by_abs_count"] + bounds["hard_capped_by_cps_count"]
        >= 1
    )
    assert bounds["hard_capped_by_cps_count"] >= 1
    assert bounds["max_fitted_cps"] > 0
    assert bounds["p95_fitted_cps"] > 0
    assert bounds["max_absolute_provider_speed"] > 0
    assert qp["rate_gain_beta"] == pytest.approx(0.97, abs=1e-9)
    assert qp["rate_gain_beta_source"] == "prior"
    groups = report["groups"]
    for current, following in zip(groups, groups[1:]):
        assert current["actual_end_ms"] <= following["actual_start_ms"]
    for group in groups:
        initial = int(group["initial_trimmed_duration_ms"])
        fitted = int(group["fitted_duration_ms"])
        assert Fraction(initial, fitted) <= Fraction(str(1.40 / 1.12))
        assert bounds["max_absolute_provider_speed"] <= 1.40 + 1e-6


def test_pilot_cache_is_reused_when_calibrated_speed_is_exactly_one(tmp_path, monkeypatch):
    synth = DeterministicSpeechSynthesizer(ms_per_char=100.0)
    _install_mock_synthesizer(monkeypatch, synth)
    subtitle = tmp_path / "reuse.srt"
    text_template = "这是第{i}组用于缓存复用测试的中文字幕。"
    window_ms = round(len(text_template.format(i=1)) * 100.0 / 0.88)
    cues = []
    cursor = 0
    for index in range(4):
        text = text_template.format(i=index + 1)
        cues.append((cursor, cursor + window_ms, text))
        cursor += window_ms + 200
    _write_srt(subtitle, cues)
    config = _base_config(
        scheduler="global_qp",
        pilot_speed_calibration=True,
        pilot_sample_size=2,
    )
    output = tmp_path / "reuse.wav"
    DubbingPipeline(config).run(str(subtitle), str(output), work_dir=str(tmp_path / "parts"))
    report = json.loads(output.with_suffix(".dubbing.json").read_text(encoding="utf-8"))
    pilot = report["pilot_calibration_stats"]
    qp = report["global_qp_stats"]
    assert report["effective_base_speed"] == 1.0
    assert pilot["candidates"] == 2
    assert pilot["synthesis_requests"] == 2
    assert qp["base_cache_hits"] == 2
    assert qp["base_synthesis_requests"] == 2
    assert len(synth.calls) == 4
    assert all(call.requested_speed == 1.0 for call in synth.calls)
    groups = report["groups"]
    assert all(g["actual_end_ms"] <= next_g["actual_start_ms"] for g, next_g in zip(groups, groups[1:]))
    assert all(Fraction(g["initial_trimmed_duration_ms"], g["fitted_duration_ms"]) <= Fraction("1.20") for g in groups)
    assert qp["native_slow_plus_atempo_count"] == 0


def test_global_qp_native_slowdown_does_not_stack_atempo_when_pinned(tmp_path, monkeypatch):
    synth = DeterministicSpeechSynthesizer(ms_per_char=100.0)
    _install_mock_synthesizer(monkeypatch, synth)
    subtitle = tmp_path / "slow.srt"
    _write_srt(subtitle, [(0, 6000, "今天的配音速度应该放慢一点。")])
    real_solve = pipeline_module.solve_global_schedule

    def force_explicit_slowdown(inputs, params=None):
        result = real_solve(inputs, params)
        if (
            params is not None
            and params.min_rate < 1.0
            and len(inputs) == 1
            and result.feasible
        ):
            base = inputs[0].base_duration_ms
            target = math.ceil(Fraction(base) / Fraction("0.87"))
            start = result.groups[0].start_ms
            source_end = inputs[0].source_end_ms
            return GlobalScheduleResult(
                groups=[
                    ScheduledGroup(
                        group_id=inputs[0].group_id,
                        start_ms=start,
                        target_duration_ms=target,
                        end_ms=start + target,
                        target_rate=base / target,
                        overrun_ms=max(0, start + target - source_end),
                    )
                ],
                feasible=True,
                iterations=result.iterations,
                objective_value=result.objective_value,
                max_constraint_violation_ms=result.max_constraint_violation_ms,
                solve_ms=result.solve_ms,
                infeasible_reason=result.infeasible_reason,
                minimum_required_timeline_end_ms=result.minimum_required_timeline_end_ms,
                timeline_end_ms=result.timeline_end_ms,
            )
        return result

    monkeypatch.setattr(
        pipeline_module, "solve_global_schedule", force_explicit_slowdown
    )
    config = _base_config(
        scheduler="global_qp",
        pilot_speed_calibration=False,
        global_qp_min_rate=0.85,
    )
    output = tmp_path / "slow.wav"
    DubbingPipeline(config).run(str(subtitle), str(output), work_dir=str(tmp_path / "parts"))
    report = json.loads(output.with_suffix(".dubbing.json").read_text(encoding="utf-8"))
    native = report["global_qp_stats"]["native_resynthesis"]
    assert native["accepted_slowdown"] >= 1
    group = report["groups"][0]
    assert group["coverage_fill_rate"] < 1.0
    assert group["native_speed_factor"] == 1.0
    assert group["atempo_factor"] == 1.0
    assert group["speed_method"] == "native_slow"
    assert report["global_qp_stats"]["native_slow_plus_atempo_count"] == 0
    assert report["global_qp_stats"]["pass_b"]["pinned_native_slow_feasible"] is True


def test_pilot_windows_are_clipped_to_next_group_start_minus_gap(
    tmp_path, monkeypatch
):
    synth = DeterministicSpeechSynthesizer(ms_per_char=100.0)
    _install_mock_synthesizer(monkeypatch, synth)
    config = _base_config(
        scheduler="global_qp",
        pilot_speed_calibration=True,
        pilot_sample_size=2,
        min_inter_group_gap_ms=100,
    )
    pipeline = DubbingPipeline(config)
    first_segment = DubbingSegment(
        index=1,
        start_ms=0,
        end_ms=2000,
        text="第一段用于测试窗口裁剪的中文字幕。",
        voice=config.voice,
    )
    second_segment = DubbingSegment(
        index=2,
        start_ms=1000,
        end_ms=3000,
        text="第二段用于测试相邻片段窗口的中文字幕。",
        voice=config.voice,
    )
    groups = [
        _PhraseGroup(
            group_id=1,
            segments=[first_segment],
            tts_text=first_segment.text,
            char_spans=[],
            start_ms=0,
            end_ms=2000,
        ),
        _PhraseGroup(
            group_id=2,
            segments=[second_segment],
            tts_text=second_segment.text,
            char_spans=[],
            start_ms=1000,
            end_ms=3000,
        ),
    ]
    _speed, stats = pipeline._run_pilot_calibration(groups, tmp_path)
    assert pipeline._group_gap_ms(groups, 0) == 65
    samples = {sample["group_id"]: sample for sample in stats["samples"]}
    assert samples[1]["source_window_ms"] == 935
    assert samples[2]["source_window_ms"] == 2000


@pytest.mark.parametrize(
    ("text", "expected_warning"),
    [
        ("这是九个字长度测试", False),
        ("这是十个字长度测试啊", True),
    ],
)
def test_global_qp_warning_threshold_matches_max_shift_ms(
    tmp_path, monkeypatch, text, expected_warning
):
    synth = DeterministicSpeechSynthesizer(ms_per_char=160.0)
    _install_mock_synthesizer(monkeypatch, synth)
    subtitle = tmp_path / "threshold.srt"
    _write_srt(
        subtitle,
        [
            (0, 1000, text),
            (2000, 3000, "短句测试"),
        ],
    )
    config = _base_config(
        scheduler="global_qp",
        pilot_speed_calibration=False,
        merge_phrases=False,
        max_shift_ms=220,
    )
    output = tmp_path / "threshold.wav"
    DubbingPipeline(config).run(str(subtitle), str(output), work_dir=str(tmp_path / "parts"))
    report = json.loads(output.with_suffix(".dubbing.json").read_text(encoding="utf-8"))
    qp_stats = report["global_qp_stats"]
    assert (len(report["warnings"]) > 0) is expected_warning
    assert qp_stats["pass_a"]["feasible"] is True
    assert qp_stats["pass_b"]["feasible"] is True


def test_global_qp_skips_pilot_when_provider_lacks_request_speed(tmp_path, monkeypatch):
    synth = DeterministicSpeechSynthesizer(
        supports_request_speed=False, ms_per_char=130.0
    )
    _install_mock_synthesizer(monkeypatch, synth)
    subtitle = tmp_path / "unsupported.srt"
    cues = []
    for index in range(3):
        start = index * 4000
        cues.append(
            (
                start,
                start + 1800,
                f"这是第{index + 1}组测试不具备请求速度能力的提供商。",
            )
        )
    _write_srt(subtitle, cues)
    config = _base_config(
        scheduler="global_qp",
        pilot_speed_calibration=True,
        pilot_sample_size=3,
    )
    output = tmp_path / "unsupported.wav"
    DubbingPipeline(config).run(str(subtitle), str(output), work_dir=str(tmp_path / "parts"))
    report = json.loads(output.with_suffix(".dubbing.json").read_text(encoding="utf-8"))
    pilot = report["pilot_calibration_stats"]
    qp = report["global_qp_stats"]
    assert pilot["supported"] is False
    assert pilot["skipped_reason"] == "provider_does_not_support_request_speed"
    assert pilot["synthesis_requests"] == 0
    assert report["effective_base_speed"] == 1.05
    assert qp["native_resynthesis"]["enabled"] is False
    assert qp["native_resynthesis"]["skipped_reason"] == "provider_does_not_support_request_speed"
    assert qp["second_pass_tts_requests"] == 0
    assert config.speed == 1.05
    groups = report["groups"]
    assert any("atempo" in group["speed_method"] for group in groups)
    for current, following in zip(groups, groups[1:]):
        assert current["actual_end_ms"] <= following["actual_start_ms"]
    for group in groups:
        assert Fraction(
            group["initial_trimmed_duration_ms"], group["fitted_duration_ms"]
        ) <= Fraction("1.20")


def test_global_qp_infeasible_timeline_raises_clear_error(tmp_path, monkeypatch):
    synth = DeterministicSpeechSynthesizer(ms_per_char=200.0)
    _install_mock_synthesizer(monkeypatch, synth)
    subtitle = tmp_path / "infeasible.srt"
    _write_srt(subtitle, [(0, 1000, "这是一条超过极限速度容量的超长字幕内容。")])
    config = _base_config(scheduler="global_qp", pilot_speed_calibration=False)
    output = tmp_path / "infeasible.wav"
    with pytest.raises(ValueError, match="global_qp Pass A infeasible.*exceeds timeline end"):
        DubbingPipeline(config).run(
            str(subtitle), str(output), work_dir=str(tmp_path / "parts")
        )
    assert not output.exists()


def _two_tier_mild_inputs() -> list[ScheduleGroupInput]:
    return [
        ScheduleGroupInput(1, 0, 1031, 1243, 77, max_rate=1.35),
        ScheduleGroupInput(2, 1108, 2186, 1258, 58, max_rate=1.35),
        ScheduleGroupInput(3, 2244, 3541, 1285, 0, max_rate=1.35),
    ]


def test_soft_max_rate_none_or_at_least_hard_matches_single_tier_exactly():
    inputs = _two_tier_mild_inputs()
    params = {"max_rate": 1.35, "timeline_end_ms": 3541}
    single = solve_global_schedule(inputs, GlobalScheduleParams(**params))
    soft_equal = solve_global_schedule(
        inputs, GlobalScheduleParams(**params, soft_max_rate=1.35)
    )
    soft_above = solve_global_schedule(
        inputs, GlobalScheduleParams(**params, soft_max_rate=1.50)
    )
    assert single.groups == soft_equal.groups == soft_above.groups
    assert single.objective_value == soft_equal.objective_value == soft_above.objective_value
    assert single.iterations == soft_equal.iterations == soft_above.iterations
    assert single.max_constraint_violation_ms == 0.0
    assert soft_equal.max_constraint_violation_ms == 0.0
    assert soft_above.max_constraint_violation_ms == 0.0


def test_two_tier_soft_cap_keeps_mild_groups_at_or_below_soft_rate():
    inputs = _two_tier_mild_inputs()
    single = solve_global_schedule(
        inputs, GlobalScheduleParams(max_rate=1.35, timeline_end_ms=3541)
    )
    elastic = solve_global_schedule(
        inputs,
        GlobalScheduleParams(
            max_rate=1.35,
            soft_max_rate=1.20,
            w_soft_speed=250.0,
            timeline_end_ms=3541,
        ),
    )
    _assert_feasible_schedule(inputs, single, timeline_end=3541)
    _assert_feasible_schedule(inputs, elastic, timeline_end=3541)
    assert max(group.target_rate for group in single.groups) > 1.20
    assert max(group.target_rate for group in elastic.groups) <= 1.20 + 1e-9


def test_two_tier_elastic_cap_uses_outlier_budget_when_hard_soft_is_infeasible():
    hard_soft_input = [ScheduleGroupInput(1, 0, 1200, 1500, 0, max_rate=1.20)]
    hard_soft = solve_global_schedule(
        hard_soft_input,
        GlobalScheduleParams(max_rate=1.20, timeline_end_ms=1200),
    )
    assert hard_soft.feasible is False
    assert hard_soft.max_constraint_violation_ms > 0.0
    assert hard_soft.groups[0].overrun_ms > 0

    elastic_input = [ScheduleGroupInput(1, 0, 1200, 1500, 0, max_rate=1.35)]
    elastic = solve_global_schedule(
        elastic_input,
        GlobalScheduleParams(
            max_rate=1.35,
            soft_max_rate=1.20,
            w_soft_speed=250.0,
            timeline_end_ms=1200,
        ),
    )
    _assert_feasible_schedule(elastic_input, elastic, timeline_end=1200)
    group = elastic.groups[0]
    assert elastic.max_constraint_violation_ms == 0.0
    assert 1.20 < group.target_rate <= 1.35
    assert group.target_duration_ms >= _minimum_ms(1500, 1.35)
    assert group.overrun_ms == 0


def test_solver_speed_under_100ms_for_500_groups_with_active_soft_cap():
    rng = np.random.default_rng(77)
    count = 500
    gaps = rng.integers(10, 80, count)
    gaps[-1] = 0
    windows = rng.integers(800, 1400, count)
    starts = np.concatenate(([0], np.cumsum(windows[:-1] + gaps[:-1])))
    ends = starts + windows
    durations = np.round(windows * rng.uniform(1.22, 1.32, count)).astype(int)
    inputs = [
        ScheduleGroupInput(
            group_id=index + 1,
            source_start_ms=int(starts[index]),
            source_end_ms=int(ends[index]),
            base_duration_ms=int(durations[index]),
            min_gap_after_ms=int(gaps[index]),
        )
        for index in range(count)
    ]
    params = GlobalScheduleParams(
        max_rate=1.35,
        soft_max_rate=1.20,
        w_soft_speed=250.0,
        timeline_end_ms=int(ends[-1]),
    )
    solve_global_schedule(inputs, params)
    timings: list[float] = []
    result = None
    for _ in range(3):
        result = solve_global_schedule(inputs, params)
        assert result.feasible
        assert result.max_constraint_violation_ms == 0.0
        timings.append(result.solve_ms)
    assert result is not None
    assert sorted(timings)[1] < 100.0, f"N=500 elastic median solve time {timings} ms"
    assert max(group.target_rate for group in result.groups) <= 1.35 + 1e-9
    assert max(group.target_rate for group in result.groups) > 1.20


def test_global_qp_elastic_pass_b_soft_limits_and_overrun_review_items(
    tmp_path, monkeypatch
):
    synth = DeterministicSpeechSynthesizer(ms_per_char=100.0)
    _install_mock_synthesizer(monkeypatch, synth)
    subtitle = tmp_path / "elastic.srt"
    _write_srt(
        subtitle,
        [
            (0, 1000, "这是一段非常非常长的演示字幕用来测试重写"),
            (1600, 6600, "好的呀。"),
        ],
    )
    config = _base_config(
        scheduler="global_qp",
        pilot_speed_calibration=False,
        speed=1.0,
        max_speed=1.35,
        global_qp_soft_max_rate=1.20,
        global_qp_w_soft_speed=250.0,
        global_qp_abs_soft_speed=None,
        global_qp_abs_hard_speed=None,
        global_qp_soft_max_cps=None,
        global_qp_hard_max_cps=None,
        merge_phrases=False,
    )
    calls: list[tuple[list[ScheduleGroupInput], GlobalScheduleParams]] = []
    real_solve = pipeline_module.solve_global_schedule

    def capture_solve(
        inputs: list[ScheduleGroupInput],
        params: GlobalScheduleParams | None = None,
    ) -> GlobalScheduleResult:
        if params is None:
            raise AssertionError("global scheduler params must be provided")
        calls.append((list(inputs), params))
        return real_solve(inputs, params)

    monkeypatch.setattr(pipeline_module, "solve_global_schedule", capture_solve)
    output = tmp_path / "elastic.wav"
    DubbingPipeline(config).run(
        str(subtitle), str(output), work_dir=str(tmp_path / "parts")
    )
    report = json.loads(output.with_suffix(".dubbing.json").read_text(encoding="utf-8"))
    assert len(calls) >= 2
    first_inputs, first_params = calls[0]
    assert first_params is not None
    assert first_params.soft_max_rate == 1.20
    assert first_params.max_rate == 1.35
    assert first_params.w_soft_speed == 250.0
    assert first_params.w_soft_speed_l1 == 12.0
    assert first_params.smooth_pause_decay_ms == 1000.0
    assert all(item.max_rate == 1.35 for item in first_inputs)

    pass_b_inputs, pass_b_params = calls[-1]
    assert pass_b_params is not None
    assert pass_b_params.soft_max_rate == 1.20
    report_groups = report["groups"]
    for item, group in zip(pass_b_inputs, report_groups):
        assert item.soft_max_rate is not None
        initial = int(group["initial_trimmed_duration_ms"])
        trimmed = int(group["trimmed_duration_ms"])
        prior_ratio = initial / trimmed
        expected = max(1.0, min(float(item.max_rate or 0.0), 1.20 / prior_ratio))
        assert item.soft_max_rate == pytest.approx(expected, abs=1e-9)

    qp = report["global_qp_stats"]
    assert qp["soft_max_rate"] == 1.20
    assert qp["hard_max_rate"] == 1.35
    above = qp["groups_above_soft_max_rate"]
    assert above["count"] >= 1
    assert len(above["groups"]) == above["count"]
    assert all(
        set(entry) >= {"group_id", "effective_speed_factor", "speed_method", "overrun_ms"}
        for entry in above["groups"]
    )
    review_items = qp["overrun_review_items"]
    assert review_items
    assert review_items[0]["group_id"] == report_groups[0]["group_id"]
    assert review_items[0]["overrun_ms"] > max(80, config.max_shift_ms)
    assert set(review_items[0]) >= {
        "group_id",
        "source_start_ms",
        "source_end_ms",
        "actual_start_ms",
        "actual_end_ms",
        "overrun_ms",
        "effective_speed_factor",
        "source_text",
        "tts_text",
    }
    groups = report["groups"]
    for current, following in zip(groups, groups[1:]):
        assert current["actual_end_ms"] <= following["actual_start_ms"]
    assert all(
        Fraction(group["initial_trimmed_duration_ms"], group["fitted_duration_ms"])
        <= Fraction("1.35")
        for group in groups
    )
    assert qp["native_slow_plus_atempo_count"] == 0


def _make_cap_hitting_chain() -> tuple[list[ScheduleGroupInput], GlobalScheduleParams]:
    """Tight 80-group chain with several continuation couplings; hits max_iter=800."""
    rng = np.random.default_rng(1)
    count = 80
    windows = rng.integers(1200, 4000, count)
    starts = np.concatenate(([0], np.cumsum(windows[:-1])))
    ends = starts + windows
    timeline_end = int(ends[-1])
    factors = rng.uniform(0.85, 1.15, count)
    durations = np.maximum(200, np.round(windows * factors).astype(int))
    minimum_sum = int(np.ceil(durations / 1.35).sum())
    target_minimum_sum = int(timeline_end * 0.98)
    if minimum_sum > 0 and target_minimum_sum > count * 200:
        durations = np.maximum(
            200,
            np.floor(durations * (target_minimum_sum / minimum_sum)).astype(int),
        )
    while int(np.ceil(durations / 1.35).sum()) > timeline_end:
        durations[int(np.argmax(durations))] -= 5
    every = 4
    inputs = [
        ScheduleGroupInput(
            group_id=index + 1,
            source_start_ms=int(starts[index]),
            source_end_ms=int(ends[index]),
            base_duration_ms=int(durations[index]),
            max_rate=1.35,
            soft_max_rate=1.20,
            start_weight=0.35 if index >= 1 and (index - 1) % every == 0 else None,
            max_natural_gap_after_ms=260
            if index % every == 0 and index + 1 < count
            else None,
            w_gap_after=3.5 if index % every == 0 and index + 1 < count else 0.0,
        )
        for index in range(count)
    ]
    params = GlobalScheduleParams(
        min_rate=1.0,
        max_rate=1.35,
        soft_max_rate=1.20,
        w_soft_speed=250.0,
        w_soft_speed_l1=12.0,
        smooth_pause_decay_ms=1000.0,
        timeline_end_ms=timeline_end,
    )
    return inputs, params


def _fake_schedule_result(
    *,
    feasible: bool = True,
    iterations: int = 10,
    converged: bool = True,
    termination_reason: str | None = "converged",
    objective_value: float = 1.0,
    max_constraint_violation_ms: float = 0.0,
    final_primal_residual: float | None = 1e-5,
    final_dual_residual: float | None = 0.0,
) -> GlobalScheduleResult:
    return GlobalScheduleResult(
        groups=[
            ScheduledGroup(
                group_id=1,
                start_ms=0,
                target_duration_ms=800,
                end_ms=800,
                target_rate=1.0,
                overrun_ms=0,
            )
        ],
        feasible=feasible,
        iterations=iterations,
        objective_value=objective_value,
        max_constraint_violation_ms=max_constraint_violation_ms,
        solve_ms=1.0,
        infeasible_reason=None if feasible else "infeasible",
        minimum_required_timeline_end_ms=800,
        timeline_end_ms=1000,
        converged=converged,
        termination_reason=termination_reason,
        final_primal_residual=final_primal_residual,
        final_dual_residual=final_dual_residual,
    )


def test_bounded_solve_retry_skips_retry_when_first_round_converges(monkeypatch):
    calls: list[int] = []
    first = _fake_schedule_result(
        iterations=17, converged=True, termination_reason="converged"
    )

    def fake_solve(inputs, params):
        calls.append(params.max_iter)
        return first

    monkeypatch.setattr(pipeline_module, "solve_global_schedule", fake_solve)
    result, attempts, adopted_attempt, retry_rejected_reason = (
        DubbingPipeline._solve_global_schedule_bounded(
            [ScheduleGroupInput(1, 0, 1000, 800, 0)], GlobalScheduleParams()
        )
    )
    assert calls == [800]
    assert result is first
    assert adopted_attempt == 1
    assert retry_rejected_reason is None
    assert len(attempts) == 1
    assert attempts[0]["attempt"] == 1
    assert attempts[0]["max_iter"] == 800
    assert attempts[0]["iterations"] == 17
    assert attempts[0]["converged"] is True
    assert attempts[0]["termination_reason"] == "converged"
    assert attempts[0]["final_primal_residual"] == pytest.approx(1e-5)
    assert attempts[0]["final_dual_residual"] == pytest.approx(0.0)
    stats = DubbingPipeline._schedule_result_stats(
        result, attempts, adopted_attempt, retry_rejected_reason
    )
    assert stats["adopted_attempt"] == 1
    assert stats["retry_rejected_reason"] is None
    assert stats["max_iter"] == 800
    assert stats["iterations"] == 17


def test_bounded_solve_retry_retries_once_and_adopts_converged_result(monkeypatch):
    calls: list[int] = []
    first = _fake_schedule_result(
        iterations=800,
        converged=False,
        termination_reason="max_iter",
        objective_value=20.5,
        final_primal_residual=1e-4,
        final_dual_residual=1e-2,
    )
    second = _fake_schedule_result(
        iterations=1221,
        converged=True,
        termination_reason="converged",
        objective_value=20.4,
        final_primal_residual=5e-5,
        final_dual_residual=4e-3,
    )
    responses = [first, second]

    def fake_solve(inputs, params):
        calls.append(params.max_iter)
        return responses[len(calls) - 1]

    monkeypatch.setattr(pipeline_module, "solve_global_schedule", fake_solve)
    result, attempts, adopted_attempt, retry_rejected_reason = (
        DubbingPipeline._solve_global_schedule_bounded(
            [ScheduleGroupInput(1, 0, 1000, 800, 0)], GlobalScheduleParams()
        )
    )
    assert calls == [800, 3200]
    assert result is second
    assert adopted_attempt == 2
    assert retry_rejected_reason is None
    assert len(attempts) == 2
    assert [item["max_iter"] for item in attempts] == [800, 3200]
    assert [item["iterations"] for item in attempts] == [800, 1221]
    assert [item["termination_reason"] for item in attempts] == [
        "max_iter",
        "converged",
    ]
    assert attempts[0]["final_dual_residual"] == pytest.approx(1e-2)
    assert attempts[1]["final_primal_residual"] == pytest.approx(5e-5)
    stats = DubbingPipeline._schedule_result_stats(
        result, attempts, adopted_attempt, retry_rejected_reason
    )
    assert stats["iterations"] == 1221
    assert stats["converged"] is True
    assert stats["termination_reason"] == "converged"
    assert stats["objective_value"] == pytest.approx(20.4)
    assert stats["solve_attempts"] == 2
    assert stats["adopted_attempt"] == 2
    assert stats["retry_rejected_reason"] is None
    assert stats["max_iter"] == 3200
    assert stats["attempts"] == attempts
    assert (
        DubbingPipeline._unconverged_schedule_warning(
            "Pass A", result, attempts, adopted_attempt, retry_rejected_reason
        )
        is None
    )


def test_bounded_solve_both_attempts_exhausted_keeps_feasible_and_warns(monkeypatch):
    calls: list[int] = []
    first = _fake_schedule_result(
        iterations=800,
        converged=False,
        termination_reason="max_iter",
        objective_value=20.5,
        final_primal_residual=1e-4,
        final_dual_residual=1e-2,
    )
    second = _fake_schedule_result(
        iterations=3200,
        converged=False,
        termination_reason="max_iter",
        objective_value=20.45,
        final_primal_residual=8e-5,
        final_dual_residual=6e-3,
    )
    responses = [first, second]

    def fake_solve(inputs, params):
        calls.append(params.max_iter)
        return responses[len(calls) - 1]

    monkeypatch.setattr(pipeline_module, "solve_global_schedule", fake_solve)
    result, attempts, adopted_attempt, retry_rejected_reason = (
        DubbingPipeline._solve_global_schedule_bounded(
            [ScheduleGroupInput(1, 0, 1000, 800, 0)], GlobalScheduleParams()
        )
    )
    assert calls == [800, 3200]
    assert result is second
    assert adopted_attempt == 2
    assert retry_rejected_reason is None
    assert result.feasible is True
    assert result.max_constraint_violation_ms == 0.0
    warning = DubbingPipeline._unconverged_schedule_warning(
        "Pass A", result, attempts, adopted_attempt, retry_rejected_reason
    )
    assert warning is not None
    assert "Pass A" in warning
    assert "did not converge" in warning
    assert "adopted attempt 2/2" in warning
    assert "max_iter=3200" in warning
    assert "keeping constraint-feasible schedule" in warning
    stats = DubbingPipeline._schedule_result_stats(
        result, attempts, adopted_attempt, retry_rejected_reason
    )
    assert stats["solve_attempts"] == 2
    assert stats["adopted_attempt"] == 2
    assert stats["retry_rejected_reason"] is None
    assert stats["max_iter"] == 3200
    assert stats["converged"] is False
    assert stats["termination_reason"] == "max_iter"
    assert [item["max_iter"] for item in stats["attempts"]] == [800, 3200]
    assert all(
        set(item)
        >= {
            "attempt",
            "max_iter",
            "iterations",
            "converged",
            "termination_reason",
            "final_primal_residual",
            "final_dual_residual",
        }
        for item in stats["attempts"]
    )


def test_bounded_solve_does_not_retry_infeasible(monkeypatch):
    calls: list[int] = []
    first = _fake_schedule_result(
        feasible=False,
        iterations=0,
        converged=False,
        termination_reason="infeasible_timeline",
        max_constraint_violation_ms=667.0,
        final_primal_residual=None,
        final_dual_residual=None,
    )

    def fake_solve(inputs, params):
        calls.append(params.max_iter)
        return first

    monkeypatch.setattr(pipeline_module, "solve_global_schedule", fake_solve)
    result, attempts, adopted_attempt, retry_rejected_reason = (
        DubbingPipeline._solve_global_schedule_bounded(
            [ScheduleGroupInput(1, 0, 1000, 800, 0)], GlobalScheduleParams()
        )
    )
    assert calls == [800]
    assert result is first
    assert adopted_attempt == 1
    assert retry_rejected_reason is None
    assert len(attempts) == 1
    assert attempts[0]["feasible"] is False
    assert attempts[0]["termination_reason"] == "infeasible_timeline"


def test_bounded_solve_does_not_retry_unknown_termination_reason(monkeypatch):
    calls: list[int] = []
    legacy_like = _fake_schedule_result(
        iterations=5, converged=False, termination_reason=None
    )

    def fake_solve(inputs, params):
        calls.append(params.max_iter)
        return legacy_like

    monkeypatch.setattr(pipeline_module, "solve_global_schedule", fake_solve)
    result, attempts, adopted_attempt, retry_rejected_reason = (
        DubbingPipeline._solve_global_schedule_bounded(
            [ScheduleGroupInput(1, 0, 1000, 800, 0)], GlobalScheduleParams()
        )
    )
    assert calls == [800]
    assert result is legacy_like
    assert adopted_attempt == 1
    assert retry_rejected_reason is None
    assert len(attempts) == 1
    assert attempts[0]["termination_reason"] is None
    assert attempts[0]["converged"] is False


def test_bounded_solve_rejects_retry_candidate_that_violates_constraints(monkeypatch):
    calls: list[int] = []
    first = _fake_schedule_result(
        iterations=800,
        converged=False,
        termination_reason="max_iter",
        objective_value=20.5,
        final_primal_residual=1e-4,
        final_dual_residual=1e-2,
    )
    unsafe_retry = _fake_schedule_result(
        feasible=True,
        iterations=1221,
        converged=True,
        termination_reason="converged",
        objective_value=20.4,
        max_constraint_violation_ms=3.0,
    )
    responses = [first, unsafe_retry]

    def fake_solve(inputs, params):
        calls.append(params.max_iter)
        return responses[len(calls) - 1]

    monkeypatch.setattr(pipeline_module, "solve_global_schedule", fake_solve)
    result, attempts, adopted_attempt, retry_rejected_reason = (
        DubbingPipeline._solve_global_schedule_bounded(
            [ScheduleGroupInput(1, 0, 1000, 800, 0)], GlobalScheduleParams()
        )
    )
    assert calls == [800, 3200]
    assert result is first
    assert adopted_attempt == 1
    assert retry_rejected_reason == "constraint_violation"
    assert len(attempts) == 2
    assert attempts[1]["max_constraint_violation_ms"] == pytest.approx(3.0)
    stats = DubbingPipeline._schedule_result_stats(
        result, attempts, adopted_attempt, retry_rejected_reason
    )
    assert stats["max_iter"] == 800
    assert stats["iterations"] == 800
    assert stats["adopted_attempt"] == 1
    assert stats["solve_attempts"] == 2
    assert len(stats["attempts"]) == 2
    assert stats["retry_rejected_reason"] == "constraint_violation"
    warning = DubbingPipeline._unconverged_schedule_warning(
        "Pass A", result, attempts, adopted_attempt, retry_rejected_reason
    )
    assert warning is not None
    assert "did not converge" in warning
    assert "adopted attempt 1/2" in warning
    assert "max_iter=800" in warning
    assert "iterations=800" in warning
    assert "retry attempt rejected" in warning
    assert "constraint_violation" in warning
    assert "max_constraint_violation_ms=3.0" in warning
    assert "max_iter=3200" not in warning


def test_bounded_solve_rejects_infeasible_retry_and_keeps_first_round_stats(
    monkeypatch,
):
    calls: list[int] = []
    first = _fake_schedule_result(
        iterations=800,
        converged=False,
        termination_reason="max_iter",
        objective_value=20.5,
        final_primal_residual=1e-4,
        final_dual_residual=1e-2,
    )
    infeasible_retry = _fake_schedule_result(
        feasible=False,
        iterations=0,
        converged=False,
        termination_reason="infeasible_timeline",
        max_constraint_violation_ms=12.0,
        final_primal_residual=None,
        final_dual_residual=None,
    )
    responses = [first, infeasible_retry]

    def fake_solve(inputs, params):
        calls.append(params.max_iter)
        return responses[len(calls) - 1]

    monkeypatch.setattr(pipeline_module, "solve_global_schedule", fake_solve)
    result, attempts, adopted_attempt, retry_rejected_reason = (
        DubbingPipeline._solve_global_schedule_bounded(
            [ScheduleGroupInput(1, 0, 1000, 800, 0)], GlobalScheduleParams()
        )
    )
    assert calls == [800, 3200]
    assert result is first
    assert adopted_attempt == 1
    assert retry_rejected_reason == "infeasible"
    stats = DubbingPipeline._schedule_result_stats(
        result, attempts, adopted_attempt, retry_rejected_reason
    )
    assert stats["max_iter"] == 800
    assert stats["iterations"] == 800
    assert stats["adopted_attempt"] == 1
    assert stats["solve_attempts"] == 2
    assert len(stats["attempts"]) == 2
    assert stats["retry_rejected_reason"] == "infeasible"
    assert stats["attempts"][1]["feasible"] is False
    warning = DubbingPipeline._unconverged_schedule_warning(
        "Pass A", result, attempts, adopted_attempt, retry_rejected_reason
    )
    assert warning is not None
    assert "did not converge" in warning
    assert "adopted attempt 1/2" in warning
    assert "max_iter=800" in warning
    assert "retry attempt rejected (infeasible)" in warning
    assert "max_iter=3200" not in warning


def test_max_iter_exhaustion_is_reported_separately_from_constraint_feasibility():
    inputs, params = _make_cap_hitting_chain()
    default = solve_global_schedule(inputs, params)
    assert default.feasible is True
    assert default.max_constraint_violation_ms == 0.0
    _assert_feasible_schedule(inputs, default, timeline_end=params.timeline_end_ms)
    assert default.iterations == params.max_iter == 800
    assert default.converged is False
    assert default.termination_reason == "max_iter"
    assert default.final_primal_residual is not None
    assert default.final_dual_residual is not None
    assert (
        default.final_primal_residual >= params.tol
        or default.final_dual_residual >= 10.0 * params.tol
    )

    higher = solve_global_schedule(inputs, replace(params, max_iter=4000))
    assert higher.feasible is True
    assert higher.max_constraint_violation_ms == 0.0
    _assert_feasible_schedule(inputs, higher, timeline_end=params.timeline_end_ms)
    assert higher.converged is True
    assert higher.termination_reason == "converged"
    assert higher.iterations < 4000
    assert higher.final_primal_residual is not None
    assert higher.final_primal_residual < params.tol
    assert higher.final_dual_residual is not None
    assert higher.final_dual_residual < 10.0 * params.tol
    assert higher.objective_value < default.objective_value


def test_continuation_gap_coupling_closes_mid_sentence_dead_air_and_avoids_rush():
    """Continuation boundary penalty + relaxed start anchor closes dead air and avoids G79->G80 rush."""
    baseline_inputs = [
        ScheduleGroupInput(79, 0, 10240, 7892, 25, max_rate=1.35, soft_max_rate=1.20),
        ScheduleGroupInput(80, 10240, 12560, 3642, 0, max_rate=1.35, soft_max_rate=1.20),
    ]
    coupled_inputs = [
        ScheduleGroupInput(
            79,
            0,
            10240,
            7892,
            25,
            max_rate=1.35,
            soft_max_rate=1.20,
            max_natural_gap_after_ms=260,
            w_gap_after=3.5,
        ),
        ScheduleGroupInput(
            80,
            10240,
            12560,
            3642,
            0,
            max_rate=1.35,
            soft_max_rate=1.20,
            start_weight=0.35,
        ),
    ]
    params = GlobalScheduleParams(
        min_rate=1.0,
        max_rate=1.35,
        soft_max_rate=1.20,
        timeline_end_ms=12560,
    )
    baseline = solve_global_schedule(baseline_inputs, params)
    coupled = solve_global_schedule(coupled_inputs, params)
    _assert_feasible_schedule(baseline_inputs, baseline, timeline_end=12560)
    _assert_feasible_schedule(coupled_inputs, coupled, timeline_end=12560)

    baseline_gap = baseline.groups[1].start_ms - baseline.groups[0].end_ms
    coupled_gap = coupled.groups[1].start_ms - coupled.groups[0].end_ms
    assert baseline_gap > 1500
    assert coupled_gap < 550
    assert coupled.groups[1].target_rate < 1.02
    assert baseline.groups[1].target_rate > 1.15
    assert coupled.groups[1].overrun_ms == 0


def test_continuation_schedule_input_validation_rejects_invalid_weights():
    with pytest.raises(ValueError, match="start_weight"):
        solve_global_schedule([ScheduleGroupInput(1, 0, 1000, 800, start_weight=-0.1)])
    with pytest.raises(ValueError, match="w_gap_after"):
        solve_global_schedule([ScheduleGroupInput(1, 0, 1000, 800, w_gap_after=-1.0)])
    with pytest.raises(ValueError, match="max_natural_gap_after_ms"):
        solve_global_schedule(
            [ScheduleGroupInput(1, 0, 1000, 800, max_natural_gap_after_ms=-10, w_gap_after=2.0)]
        )


def test_global_qp_pipeline_closes_mid_sentence_dead_air_and_skips_slack_tiny_atempo(
    tmp_path, monkeypatch
):
    """End-to-end global_qp closes mid-sentence dead air and avoids atempo on slack groups."""

    class _MappedSynthesizer:
        supports_request_speed = False

        def __init__(self, durations: dict[str, int]):
            self.durations = durations
            self.config = SimpleNamespace(speed=1.0)

        def synthesize(self, request):
            duration_ms = self.durations[request.text]
            _write_tone_wav(request.output_path, duration_ms)
            return SynthesisResult(
                output_path=str(request.output_path),
                voice=request.voice or "mock",
                format="wav",
                provider_metadata={},
            )

    synth = _MappedSynthesizer(
        {
            "而且我们可以讨论前半句，": 3200,
            "以及后半句清晰的区别。": 2200,
            "下一句正常语速说完。": 1800,
        }
    )
    _install_mock_synthesizer(monkeypatch, synth)
    subtitle = tmp_path / "cont.json"
    subtitle.write_text(
        json.dumps(
            {
                "1": {
                    "start_time": 0,
                    "end_time": 6000,
                    "original_subtitle": "And we can discuss the first clause,",
                    "translated_subtitle": "而且我们可以讨论前半句，",
                },
                "2": {
                    "start_time": 6400,
                    "end_time": 8200,
                    "original_subtitle": "and the clear distinction after it.",
                    "translated_subtitle": "以及后半句清晰的区别。",
                },
                "3": {
                    "start_time": 8200,
                    "end_time": 10300,
                    "original_subtitle": "Next sentence arrives at normal pace.",
                    "translated_subtitle": "下一句正常语速说完。",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    config = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="mock",
        speed=1.0,
        trim_silence=False,
        fit_mode="tempo",
        max_speed=1.35,
        scheduler="global_qp",
        global_qp_soft_max_rate=1.20,
    )
    out = tmp_path / "dub.wav"
    DubbingPipeline(config).run(str(subtitle), str(out), work_dir=str(tmp_path / "parts"))
    report = json.loads(out.with_suffix(".dubbing.json").read_text(encoding="utf-8"))
    qp = report["global_qp_stats"]
    groups = report["groups"]
    assert len(groups) == 3
    assert qp["continuation_boundaries_count"] == 1
    for key in ("pass_a", "pass_b"):
        stats = qp[key]
        assert stats["feasible"] is True
        assert isinstance(stats["converged"], bool)
        assert stats["termination_reason"] in {
            "converged",
            "max_iter",
            "infeasible_timeline",
            "empty",
        }
        assert "final_primal_residual" in stats
        assert "final_dual_residual" in stats
    assert qp["pass_a"]["converged"] is True
    mid_gap = groups[1]["actual_start_ms"] - groups[0]["actual_end_ms"]
    assert mid_gap < 1000
    assert groups[0]["atempo_factor"] == 1.0
    assert groups[1]["effective_speed_factor"] <= 1.02
    assert all(a["actual_end_ms"] <= b["actual_start_ms"] for a, b in zip(groups, groups[1:]))


def test_global_qp_pipeline_retry_adopts_converged_pass_a_result(tmp_path, monkeypatch):
    synth = DeterministicSpeechSynthesizer(supports_request_speed=False, ms_per_char=100.0)
    _install_mock_synthesizer(monkeypatch, synth)
    subtitle = tmp_path / "retry_ok.srt"
    _write_srt(
        subtitle,
        [(0, 2500, "第一句测试字幕。"), (2800, 5300, "第二句测试字幕。")],
    )
    config = _base_config(
        scheduler="global_qp", pilot_speed_calibration=False, speed=1.0
    )
    real_solve = pipeline_module.solve_global_schedule
    calls: list[int] = []

    def fake_solve(inputs, params=None):
        assert params is not None
        calls.append(params.max_iter)
        result = real_solve(inputs, params)
        if len(calls) == 1:
            return replace(
                result,
                iterations=params.max_iter,
                converged=False,
                termination_reason="max_iter",
                final_primal_residual=1e-4,
                final_dual_residual=1e-2,
            )
        return result

    monkeypatch.setattr(pipeline_module, "solve_global_schedule", fake_solve)
    output = tmp_path / "retry_ok.wav"
    DubbingPipeline(config).run(
        str(subtitle), str(output), work_dir=str(tmp_path / "parts")
    )
    report = json.loads(output.with_suffix(".dubbing.json").read_text(encoding="utf-8"))
    qp = report["global_qp_stats"]
    assert calls == [800, 3200, 800]
    pass_a = qp["pass_a"]
    assert pass_a["solve_attempts"] == 2
    assert pass_a["adopted_attempt"] == 2
    assert pass_a["retry_rejected_reason"] is None
    assert pass_a["max_iter"] == 3200
    assert [item["max_iter"] for item in pass_a["attempts"]] == [800, 3200]
    assert pass_a["attempts"][0]["termination_reason"] == "max_iter"
    assert pass_a["attempts"][1]["termination_reason"] == "converged"
    assert pass_a["converged"] is True
    assert pass_a["termination_reason"] == "converged"
    assert pass_a["iterations"] == pass_a["attempts"][1]["iterations"]
    assert pass_a["objective_value"] == pass_a["attempts"][1]["objective_value"]
    assert qp["pass_b"]["solve_attempts"] == 1
    assert qp["pass_b"]["adopted_attempt"] == 1
    assert qp["pass_b"]["retry_rejected_reason"] is None
    assert qp["pass_b"]["converged"] is True
    assert not any("did not converge" in warning for warning in report["warnings"])


def test_global_qp_pipeline_warns_when_both_attempts_exhausted(tmp_path, monkeypatch):
    synth = DeterministicSpeechSynthesizer(supports_request_speed=False, ms_per_char=100.0)
    _install_mock_synthesizer(monkeypatch, synth)
    subtitle = tmp_path / "retry_exhausted.srt"
    _write_srt(
        subtitle,
        [(0, 2500, "第一句测试字幕。"), (2800, 5300, "第二句测试字幕。")],
    )
    config = _base_config(
        scheduler="global_qp", pilot_speed_calibration=False, speed=1.0
    )
    real_solve = pipeline_module.solve_global_schedule
    calls: list[int] = []

    def fake_solve(inputs, params=None):
        assert params is not None
        calls.append(params.max_iter)
        result = real_solve(inputs, params)
        if result.feasible:
            return replace(
                result,
                iterations=params.max_iter,
                converged=False,
                termination_reason="max_iter",
                final_primal_residual=1e-4,
                final_dual_residual=1e-2,
            )
        return result

    monkeypatch.setattr(pipeline_module, "solve_global_schedule", fake_solve)
    output = tmp_path / "retry_exhausted.wav"
    DubbingPipeline(config).run(
        str(subtitle), str(output), work_dir=str(tmp_path / "parts")
    )
    report = json.loads(output.with_suffix(".dubbing.json").read_text(encoding="utf-8"))
    qp = report["global_qp_stats"]
    assert calls == [800, 3200, 800, 3200]
    for key, label in (("pass_a", "Pass A"), ("pass_b", "Pass B")):
        stats = qp[key]
        assert stats["solve_attempts"] == 2
        assert stats["adopted_attempt"] == 2
        assert stats["retry_rejected_reason"] is None
        assert stats["max_iter"] == 3200
        assert [item["max_iter"] for item in stats["attempts"]] == [800, 3200]
        assert [item["iterations"] for item in stats["attempts"]] == [800, 3200]
        assert all(
            item["termination_reason"] == "max_iter"
            for item in stats["attempts"]
        )
        assert stats["converged"] is False
        assert stats["termination_reason"] == "max_iter"
        assert stats["iterations"] == stats["attempts"][1]["iterations"]
        assert stats["objective_value"] == stats["attempts"][1]["objective_value"]
        assert any(
            label in warning
            and "did not converge" in warning
            and "adopted attempt 2/2" in warning
            and "max_iter=3200" in warning
            for warning in report["warnings"]
        )
    groups = report["groups"]
    assert all(
        current["actual_end_ms"] <= following["actual_start_ms"]
        for current, following in zip(groups, groups[1:])
    )


def test_global_qp_pipeline_retry_rejected_keeps_first_round_stats(
    tmp_path, monkeypatch
):
    synth = DeterministicSpeechSynthesizer(supports_request_speed=False, ms_per_char=100.0)
    _install_mock_synthesizer(monkeypatch, synth)
    subtitle = tmp_path / "retry_rejected.srt"
    _write_srt(
        subtitle,
        [(0, 2500, "第一句测试字幕。"), (2800, 5300, "第二句测试字幕。")],
    )
    config = _base_config(
        scheduler="global_qp", pilot_speed_calibration=False, speed=1.0
    )
    real_solve = pipeline_module.solve_global_schedule
    calls: list[int] = []

    def fake_solve(inputs, params=None):
        assert params is not None
        calls.append(params.max_iter)
        result = real_solve(inputs, params)
        if len(calls) == 1:
            return replace(
                result,
                iterations=params.max_iter,
                converged=False,
                termination_reason="max_iter",
                final_primal_residual=1e-4,
                final_dual_residual=1e-2,
            )
        if len(calls) == 2:
            return replace(
                result,
                feasible=True,
                max_constraint_violation_ms=3.0,
                converged=True,
                termination_reason="converged",
                final_primal_residual=5e-5,
                final_dual_residual=4e-3,
            )
        return result

    monkeypatch.setattr(pipeline_module, "solve_global_schedule", fake_solve)
    output = tmp_path / "retry_rejected.wav"
    DubbingPipeline(config).run(
        str(subtitle), str(output), work_dir=str(tmp_path / "parts")
    )
    report = json.loads(output.with_suffix(".dubbing.json").read_text(encoding="utf-8"))
    qp = report["global_qp_stats"]
    assert calls == [800, 3200, 800]
    pass_a = qp["pass_a"]
    assert pass_a["solve_attempts"] == 2
    assert pass_a["adopted_attempt"] == 1
    assert pass_a["max_iter"] == 800
    assert pass_a["iterations"] == 800
    assert pass_a["converged"] is False
    assert pass_a["termination_reason"] == "max_iter"
    assert pass_a["retry_rejected_reason"] == "constraint_violation"
    assert len(pass_a["attempts"]) == 2
    assert pass_a["attempts"][1]["max_iter"] == 3200
    assert pass_a["attempts"][1]["max_constraint_violation_ms"] == pytest.approx(3.0)
    warnings_a = [warning for warning in report["warnings"] if "Pass A" in warning]
    assert warnings_a
    assert any(
        "adopted attempt 1/2" in warning
        and "max_iter=800" in warning
        and "retry attempt rejected" in warning
        and "constraint_violation" in warning
        and "max_iter=3200" not in warning
        for warning in warnings_a
    )
    assert qp["pass_b"]["solve_attempts"] == 1
    assert qp["pass_b"]["converged"] is True


def test_global_qp_pipeline_keeps_slack_continuation_anchored(tmp_path, monkeypatch):
    """A continuation that already fits its source span keeps source alignment."""

    class _MappedSynthesizer:
        supports_request_speed = False

        def __init__(self, durations: dict[str, int]):
            self.durations = durations
            self.config = SimpleNamespace(speed=1.0)

        def synthesize(self, request):
            duration_ms = self.durations[request.text]
            _write_tone_wav(request.output_path, duration_ms)
            return SynthesisResult(
                output_path=str(request.output_path),
                voice=request.voice or "mock",
                format="wav",
                provider_metadata={},
            )

    synth = _MappedSynthesizer(
        {
            "而且我们可以讨论前半句，": 3200,
            "以及后半句清晰的区别。": 1500,
        }
    )
    _install_mock_synthesizer(monkeypatch, synth)
    subtitle = tmp_path / "slack_cont.json"
    subtitle.write_text(
        json.dumps(
            {
                "1": {
                    "start_time": 0,
                    "end_time": 6000,
                    "original_subtitle": "And we can discuss the first clause,",
                    "translated_subtitle": "而且我们可以讨论前半句，",
                },
                "2": {
                    "start_time": 6400,
                    "end_time": 8200,
                    "original_subtitle": "and the clear distinction after it.",
                    "translated_subtitle": "以及后半句清晰的区别。",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    config = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="mock",
        speed=1.0,
        trim_silence=False,
        fit_mode="tempo",
        max_speed=1.35,
        scheduler="global_qp",
        global_qp_soft_max_rate=1.20,
    )
    out = tmp_path / "dub.wav"
    DubbingPipeline(config).run(str(subtitle), str(out), work_dir=str(tmp_path / "parts"))
    report = json.loads(out.with_suffix(".dubbing.json").read_text(encoding="utf-8"))
    qp = report["global_qp_stats"]
    groups = report["groups"]
    assert len(groups) == 2
    assert qp["continuation_boundaries_count"] == 0
    assert groups[1]["actual_start_ms"] >= 6000
    assert groups[1]["effective_speed_factor"] == pytest.approx(1.0)

