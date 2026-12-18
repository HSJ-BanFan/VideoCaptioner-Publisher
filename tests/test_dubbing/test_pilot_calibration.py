import pytest

from videocaptioner.core.dubbing.pilot_calibration import (
    PilotCalibrationParams,
    compute_calibrated_speed,
    select_pilot_indices,
)


def test_select_pilot_indices_is_deterministic_and_stratified():
    windows = [200, 900, 1200, 300, 810, 1800, 860, 500, 2500, 1100]
    units = [2.0, 5.0, 8.0, 3.0, 4.0, 12.0, 4.5, 1.0, 20.0, 6.0]
    first = select_pilot_indices(windows, units, sample_size=4)
    second = select_pilot_indices(windows, units, sample_size=4)
    assert first == second
    assert len(first) == 4
    eligible_sorted = sorted(
        [i for i in range(len(windows)) if windows[i] >= 800 and units[i] >= 4.0],
        key=lambda i: (windows[i], i),
    )
    assert first == [eligible_sorted[0], eligible_sorted[4], eligible_sorted[5], eligible_sorted[6]]
    assert all(windows[i] >= 800 and units[i] >= 4.0 for i in first)
    assert len(set(first)) == len(first)


def test_select_pilot_indices_is_stable_under_small_window_perturbation():
    windows = [900 + 120 * index for index in range(40)]
    units = [8.0] * len(windows)
    baseline = select_pilot_indices(windows, units, sample_size=8)
    perturbed_windows = list(windows)
    perturbed_windows[5] += 37
    perturbed_windows[17] -= 53
    perturbed = select_pilot_indices(perturbed_windows, units, sample_size=8)
    assert len(set(baseline) & set(perturbed)) >= 6


def test_select_pilot_indices_falls_back_to_positive_windows_when_too_few_eligible():
    windows = [0, 300, 500, 900, 0, 700]
    units = [10.0, 1.0, 1.0, 10.0, 10.0, 2.0]
    picked = select_pilot_indices(windows, units, sample_size=4)
    assert picked == [1, 2, 5, 3]
    assert all(windows[i] > 0 for i in picked)


def test_select_pilot_indices_handles_single_and_empty_inputs():
    assert select_pilot_indices([], []) == []
    assert select_pilot_indices([0, 0], [10.0, 10.0]) == []
    assert select_pilot_indices([2000, 1000], [5.0, 5.0], sample_size=1) == [0]
    assert select_pilot_indices([1000, 2000], [5.0, 5.0], sample_size=10) == [0, 1]


def test_compute_calibrated_speed_is_outlier_resistant_median():
    params = PilotCalibrationParams(
        min_base_speed=0.5, max_base_speed=2.0, estimator="median"
    )
    ratios = [0.80, 0.82, 0.84, 0.83, 3.5]
    durations = [round(ratio * 1000) for ratio in ratios]
    windows = [1000] * len(ratios)
    result = compute_calibrated_speed(durations, windows, params)
    assert result.median_occupancy == pytest.approx(0.83)
    assert result.trimmed_total_occupancy == pytest.approx(sum(ratios) / len(ratios))
    assert result.estimator == "median"
    assert result.raw_speed == pytest.approx(0.83 / 0.88)
    assert result.sample_ratios == pytest.approx(ratios)
    assert result.sample_count == 5
    assert not result.clamped


def test_compute_calibrated_speed_clamps_and_quantizes_to_one_percent():
    params = PilotCalibrationParams()
    low = compute_calibrated_speed([300], [1000], params)
    assert low.calibrated_speed == 0.92
    assert low.clamped is True
    assert low.raw_speed < 0.92

    high = compute_calibrated_speed([1500], [1000], params)
    assert high.calibrated_speed == 1.12
    assert high.clamped is True
    assert high.raw_speed > 1.12

    middle = compute_calibrated_speed([830, 835, 840], [1000, 1000, 1000], params)
    assert middle.calibrated_speed == pytest.approx(0.95)
    assert middle.calibrated_speed * 100 == pytest.approx(round(middle.calibrated_speed * 100))


@pytest.mark.parametrize(
    "duration,expected_direction",
    [(600, -1), (880, 0), (1200, 1)],
)
def test_compute_calibrated_speed_direction_sanity(duration, expected_direction):
    params = PilotCalibrationParams(
        target_occupancy=0.88,
        min_base_speed=0.5,
        max_base_speed=2.0,
    )
    result = compute_calibrated_speed([duration], [1000], params)
    if expected_direction < 0:
        assert result.calibrated_speed < 1.0
    elif expected_direction > 0:
        assert result.calibrated_speed > 1.0
    else:
        assert result.calibrated_speed == pytest.approx(1.0)


def test_compute_calibrated_speed_filters_invalid_samples_and_rejects_none():
    params = PilotCalibrationParams(target_occupancy=0.88, min_base_speed=0.5, max_base_speed=2.0)
    result = compute_calibrated_speed([0, 880, -10, 880], [1000, 1000, 1000, 0], params)
    assert result.sample_count == 1
    assert result.sample_ratios == [0.88]
    assert result.calibrated_speed == 1.0
    with pytest.raises(ValueError, match="No valid pilot calibration samples"):
        compute_calibrated_speed([], [], params)
    with pytest.raises(ValueError, match="same length"):
        compute_calibrated_speed([1000], [1000, 1000], params)


def test_pilot_defaults_and_trimmed_total_ratio_estimator():
    assert PilotCalibrationParams().sample_size == 20
    assert PilotCalibrationParams().estimator == "trimmed_total_ratio"
    params = PilotCalibrationParams(min_base_speed=0.5, max_base_speed=2.0)
    ratios = [0.40] + [0.70 + 0.02 * index for index in range(9)] + [0.98, 1.80]
    durations = [round(ratio * 1000) for ratio in ratios]
    windows = [1000] * len(ratios)
    result = compute_calibrated_speed(durations, windows, params)
    trimmed = sorted(zip(ratios, durations, windows), key=lambda item: item[0])[1:-1]
    expected_trimmed = sum(item[1] for item in trimmed) / sum(item[2] for item in trimmed)
    assert result.estimator == "trimmed_total_ratio"
    assert result.trimmed_total_occupancy == pytest.approx(expected_trimmed)
    assert result.median_occupancy == pytest.approx(0.79)
    assert result.trimmed_total_occupancy != pytest.approx(result.median_occupancy)
    assert result.raw_speed == pytest.approx(0.80 / 0.88)


def test_pilot_trimmed_total_ratio_keeps_small_samples_untrimmed():
    params = PilotCalibrationParams(min_base_speed=0.5, max_base_speed=2.0)
    result = compute_calibrated_speed([800, 1000, 1200], [1000, 1000, 1000], params)
    assert result.trimmed_total_occupancy == pytest.approx(1.0)
    assert result.median_occupancy == pytest.approx(1.0)
    assert result.raw_speed == pytest.approx(1.0 / 0.88)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sample_size": 0},
        {"probe_speed": 0.0},
        {"target_occupancy": 0.0},
        {"min_base_speed": 0.0},
        {"min_base_speed": 1.2, "max_base_speed": 1.1},
        {"speed_step": 0.0},
        {"estimator": "unknown"},
    ],
)
def test_invalid_pilot_params_raise(kwargs):
    with pytest.raises(ValueError):
        compute_calibrated_speed([900], [1000], PilotCalibrationParams(**kwargs))
