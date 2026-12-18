"""Deterministic, bounded pilot base-speed calibration for dubbing."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Literal, Sequence

PilotEstimator = Literal["trimmed_total_ratio", "median"]


@dataclass(frozen=True)
class PilotCalibrationParams:
    sample_size: int = 20
    probe_speed: float = 1.0
    target_occupancy: float = 0.88
    min_base_speed: float = 0.92
    max_base_speed: float = 1.12
    speed_step: float = 0.01
    min_window_ms: int = 800
    min_spoken_units: float = 4.0
    estimator: PilotEstimator = "trimmed_total_ratio"


@dataclass(frozen=True)
class PilotCalibrationResult:
    calibrated_speed: float
    raw_speed: float
    median_occupancy: float
    trimmed_total_occupancy: float
    estimator: str
    clamped: bool
    sample_ratios: list[float]
    sample_count: int
    probe_speed: float
    target_occupancy: float
    min_base_speed: float
    max_base_speed: float
    speed_step: float


def _validate_params(params: PilotCalibrationParams) -> None:
    if params.sample_size < 1:
        raise ValueError("sample_size must be at least 1")
    if not math.isfinite(params.probe_speed) or params.probe_speed <= 0:
        raise ValueError("probe_speed must be finite and positive")
    if not math.isfinite(params.target_occupancy) or params.target_occupancy <= 0:
        raise ValueError("target_occupancy must be finite and positive")
    if not math.isfinite(params.min_base_speed) or params.min_base_speed <= 0:
        raise ValueError("min_base_speed must be finite and positive")
    if not math.isfinite(params.max_base_speed) or params.max_base_speed < params.min_base_speed:
        raise ValueError("max_base_speed must be finite and at least min_base_speed")
    if not math.isfinite(params.speed_step) or params.speed_step <= 0:
        raise ValueError("speed_step must be finite and positive")
    if params.min_window_ms < 0:
        raise ValueError("min_window_ms must be non-negative")
    if params.min_spoken_units < 0:
        raise ValueError("min_spoken_units must be non-negative")
    if params.estimator not in {"trimmed_total_ratio", "median"}:
        raise ValueError("estimator must be 'trimmed_total_ratio' or 'median'")


def select_pilot_indices(
    windows_ms: Sequence[int],
    spoken_units: Sequence[float],
    sample_size: int = 20,
    min_window_ms: int = 800,
    min_spoken_units: float = 4.0,
) -> list[int]:
    """Deterministically pick stratified pilot groups ordered by window size."""
    if len(windows_ms) != len(spoken_units):
        raise ValueError("windows_ms and spoken_units must have the same length")
    if sample_size < 1:
        raise ValueError("sample_size must be at least 1")
    eligible = [
        index
        for index, (window, units) in enumerate(zip(windows_ms, spoken_units))
        if window >= min_window_ms and units >= min_spoken_units
    ]
    if len(eligible) < sample_size:
        eligible = [index for index, window in enumerate(windows_ms) if window > 0]
    if not eligible:
        return []
    eligible.sort(key=lambda index: (int(windows_ms[index]), index))
    count = len(eligible)
    pick = min(sample_size, count)
    if pick == 1:
        return [eligible[count // 2]]
    if pick == count:
        return list(eligible)
    lo = int(windows_ms[eligible[0]])
    hi = int(windows_ms[eligible[-1]])
    picked: list[int] = []
    used: set[int] = set()
    for slot in range(pick):
        target = lo + (hi - lo) * slot / (pick - 1)
        remaining = [index for index in eligible if index not in used]
        chosen = min(
            remaining,
            key=lambda index: (abs(int(windows_ms[index]) - target), index),
        )
        picked.append(chosen)
        used.add(chosen)
    return picked


def compute_calibrated_speed(
    sample_durations_ms: Sequence[int],
    sample_windows_ms: Sequence[int],
    params: PilotCalibrationParams | None = None,
) -> PilotCalibrationResult:
    """Compute a robust, bounded, 0.01-quantized base speed from pilot probes."""
    params = params or PilotCalibrationParams()
    _validate_params(params)
    if len(sample_durations_ms) != len(sample_windows_ms):
        raise ValueError("sample_durations_ms and sample_windows_ms must have the same length")

    ratios: list[float] = []
    samples: list[tuple[float, int, int]] = []
    for duration, window in zip(sample_durations_ms, sample_windows_ms):
        if duration > 0 and window > 0:
            ratios.append(float(duration) / float(window))
            samples.append((float(duration) / float(window), int(duration), int(window)))
    if not ratios:
        raise ValueError("No valid pilot calibration samples with positive duration and window")

    median_occupancy = float(statistics.median(ratios))
    samples.sort(key=lambda item: (item[0], item[1], item[2]))
    trimmed = samples
    if len(samples) >= 10:
        trim_count = max(1, len(samples) // 10)
        trimmed = samples[trim_count : len(samples) - trim_count]
    trimmed_total_occupancy = sum(item[1] for item in trimmed) / sum(
        item[2] for item in trimmed
    )
    selected_occupancy = (
        median_occupancy
        if params.estimator == "median"
        else trimmed_total_occupancy
    )
    raw_speed = params.probe_speed * (selected_occupancy / params.target_occupancy)
    clamped = raw_speed < params.min_base_speed or raw_speed > params.max_base_speed
    bounded = min(max(raw_speed, params.min_base_speed), params.max_base_speed)

    step = params.speed_step
    quantized = round(bounded / step) * step
    if quantized < params.min_base_speed - 1e-12:
        quantized = math.ceil(params.min_base_speed / step - 1e-12) * step
    if quantized > params.max_base_speed + 1e-12:
        quantized = math.floor(params.max_base_speed / step + 1e-12) * step
    calibrated_speed = round(quantized, 4)

    return PilotCalibrationResult(
        calibrated_speed=calibrated_speed,
        raw_speed=round(raw_speed, 6),
        median_occupancy=round(median_occupancy, 6),
        trimmed_total_occupancy=round(trimmed_total_occupancy, 6),
        estimator=params.estimator,
        clamped=clamped,
        sample_ratios=[round(ratio, 6) for ratio in ratios],
        sample_count=len(ratios),
        probe_speed=params.probe_speed,
        target_occupancy=params.target_occupancy,
        min_base_speed=params.min_base_speed,
        max_base_speed=params.max_base_speed,
        speed_step=params.speed_step,
    )
