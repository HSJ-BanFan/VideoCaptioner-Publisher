"""Pure convex scheduling for dubbing phrase groups.

The scheduler jointly chooses integer start times and target durations for every
phrase group on one shared timeline.  It uses ADMM with a pre-factored 2x2
block-tridiagonal linear system so each iteration is linear in the number of
groups and never depends on external solvers.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Optional

import numpy as np

_SCALE_MS = 1000.0
_OVER_RELAXATION = 1.5


@dataclass(frozen=True)
class ScheduleGroupInput:
    group_id: int
    source_start_ms: int
    source_end_ms: int
    base_duration_ms: int
    min_gap_after_ms: int = 0
    min_rate: Optional[float] = None
    max_rate: Optional[float] = None
    soft_max_rate: Optional[float] = None
    start_weight: Optional[float] = None
    max_natural_gap_after_ms: Optional[int] = None
    w_gap_after: float = 0.0


@dataclass(frozen=True)
class GlobalScheduleParams:
    min_rate: float = 1.0
    max_rate: float = 1.20
    soft_max_rate: Optional[float] = None
    timeline_end_ms: Optional[int] = None
    enforce_timeline_end: bool = True
    w_start: float = 2.0
    w_end: float = 0.0
    w_overrun: float = 20.0
    w_rate: float = 2.0
    w_smooth: float = 3.0
    w_soft_speed: float = 250.0
    w_soft_speed_l1: float = 12.0
    smooth_pause_decay_ms: float = 1000.0
    max_iter: int = 800
    tol: float = 5e-4


@dataclass(frozen=True)
class ScheduledGroup:
    group_id: int
    start_ms: int
    target_duration_ms: int
    end_ms: int
    target_rate: float
    overrun_ms: int


@dataclass
class GlobalScheduleResult:
    groups: list[ScheduledGroup]
    feasible: bool
    iterations: int
    objective_value: float
    max_constraint_violation_ms: float
    solve_ms: float
    infeasible_reason: Optional[str] = None
    minimum_required_timeline_end_ms: Optional[int] = None
    timeline_end_ms: Optional[int] = None
    # ADMM termination diagnostics. ``feasible`` only describes whether the
    # projected integer schedule satisfies its constraints; ``converged``
    # reports whether the ADMM loop met its stopping criterion before
    # ``max_iter``. ``final_primal_residual`` is the primal max-residual in
    # seconds; ``final_dual_residual`` is the stopping-condition proxy
    # ``rho * dual_step`` (tracked only when a continuation gap penalty enables
    # dual checking). These are termination diagnostics, not a full KKT
    # optimality certificate.
    converged: bool = False
    termination_reason: Optional[str] = None
    final_primal_residual: Optional[float] = None
    final_dual_residual: Optional[float] = None


@dataclass
class PerceptualBoundsResult:
    hard_rates: list[float]
    soft_rates: list[Optional[float]]
    stats: dict[str, Any]


@dataclass
class _ReductionLevel:
    size: int
    even: np.ndarray
    odd: np.ndarray
    even_count: int
    forward_pq: np.ndarray
    forward_nbr: np.ndarray
    backward_dec: np.ndarray
    backward_nbr: np.ndarray


def _minimum_fitted_duration_ms(duration_ms: int, max_speed: float) -> int:
    return math.ceil(Fraction(duration_ms) / Fraction(str(max_speed)))


def _maximum_fitted_duration_ms(duration_ms: int, min_speed: float, minimum_ms: int) -> int:
    return max(
        minimum_ms,
        math.floor(Fraction(duration_ms) / Fraction(str(min_speed))),
    )


def _validate_params(params: GlobalScheduleParams) -> None:
    if not math.isfinite(params.min_rate) or params.min_rate <= 0:
        raise ValueError("min_rate must be finite and positive")
    if not math.isfinite(params.max_rate) or params.max_rate <= 0:
        raise ValueError("max_rate must be finite and positive")
    if params.min_rate > params.max_rate:
        raise ValueError("min_rate must not exceed max_rate")
    if params.soft_max_rate is not None:
        if not math.isfinite(params.soft_max_rate) or params.soft_max_rate <= 0:
            raise ValueError("soft_max_rate must be finite and positive")
        if params.soft_max_rate < params.min_rate:
            raise ValueError("soft_max_rate must be at least min_rate")
    if params.timeline_end_ms is not None and params.timeline_end_ms < 0:
        raise ValueError("timeline_end_ms must be non-negative")
    for name in (
        "w_start",
        "w_end",
        "w_overrun",
        "w_rate",
        "w_smooth",
        "w_soft_speed",
        "w_soft_speed_l1",
        "smooth_pause_decay_ms",
    ):
        value = getattr(params, name)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if params.max_iter < 0:
        raise ValueError("max_iter must be non-negative")
    if not math.isfinite(params.tol) or params.tol <= 0:
        raise ValueError("tol must be finite and positive")


def compute_perceptual_rate_bounds(
    base_durations_ms: list[int],
    spoken_units: list[float],
    gaps_ms: list[int],
    timeline_end_ms: int,
    *,
    base_speed: float,
    min_rate: float,
    max_speed: float,
    soft_max_rate: Optional[float] = None,
    abs_soft_speed: Optional[float] = None,
    abs_hard_speed: Optional[float] = None,
    soft_max_cps: Optional[float] = None,
    hard_max_cps: Optional[float] = None,
) -> PerceptualBoundsResult:
    """Translate relative speed caps into absolute-speed and articulation bounds."""
    count = len(base_durations_ms)
    if len(spoken_units) != count:
        raise ValueError("spoken_units must match base_durations_ms")
    if not math.isfinite(base_speed) or base_speed <= 0:
        raise ValueError("base_speed must be finite and positive")
    if not math.isfinite(min_rate) or min_rate <= 0:
        raise ValueError("min_rate must be finite and positive")
    if not math.isfinite(max_speed) or max_speed <= 0:
        raise ValueError("max_speed must be finite and positive")
    if not math.isfinite(timeline_end_ms) or timeline_end_ms < 0:
        raise ValueError("timeline_end_ms must be non-negative")
    for name, value in (
        ("soft_max_rate", soft_max_rate),
        ("abs_soft_speed", abs_soft_speed),
        ("abs_hard_speed", abs_hard_speed),
        ("soft_max_cps", soft_max_cps),
        ("hard_max_cps", hard_max_cps),
    ):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be finite and positive")
    if soft_max_rate is not None and soft_max_rate > max_speed + 1e-12:
        raise ValueError("soft_max_rate must not exceed max_speed")
    if (
        abs_soft_speed is not None
        and abs_hard_speed is not None
        and abs_soft_speed > abs_hard_speed + 1e-12
    ):
        raise ValueError("abs_soft_speed must not exceed abs_hard_speed")
    if (
        soft_max_cps is not None
        and hard_max_cps is not None
        and soft_max_cps > hard_max_cps + 1e-12
    ):
        raise ValueError("soft_max_cps must not exceed hard_max_cps")

    min_floor = max(1.0, float(min_rate))
    gap_list = [max(0, int(g)) for g in gaps_ms]
    total_gap_ms = sum(gap_list[: max(0, count - 1)])
    if count == 0:
        return PerceptualBoundsResult(
            hard_rates=[],
            soft_rates=[],
            stats={
                "enabled": soft_max_rate is not None,
                "base_speed": base_speed,
                "hard_capped_by_abs_count": 0,
                "hard_capped_by_cps_count": 0,
                "soft_capped_by_abs_count": 0,
                "soft_capped_by_cps_count": 0,
                "perceptual_hard_cap_relaxed": False,
                "minimum_required_timeline_end_ms": 0,
                "minimum_required_before_relax_ms": 0,
                "max_planned_soft_cps": 0.0,
                "max_planned_hard_cps": 0.0,
            },
        )

    if soft_max_rate is None:
        hard_rates = [float(max_speed)] * count
        minimum_required = (
            sum(
                _minimum_fitted_duration_ms(int(duration), float(max_speed))
                for duration in base_durations_ms
            )
            + total_gap_ms
        )
        return PerceptualBoundsResult(
            hard_rates=hard_rates,
            soft_rates=[None] * count,
            stats={
                "enabled": False,
                "base_speed": base_speed,
                "hard_capped_by_abs_count": 0,
                "hard_capped_by_cps_count": 0,
                "soft_capped_by_abs_count": 0,
                "soft_capped_by_cps_count": 0,
                "perceptual_hard_cap_relaxed": False,
                "minimum_required_timeline_end_ms": minimum_required,
                "minimum_required_before_relax_ms": minimum_required,
                "max_planned_soft_cps": 0.0,
                "max_planned_hard_cps": 0.0,
            },
        )

    hard_rates: list[float] = []
    soft_rates: list[Optional[float]] = []
    hard_abs_count = 0
    hard_cps_count = 0
    soft_abs_count = 0
    soft_cps_count = 0
    planned_soft_cps: list[float] = []
    planned_hard_cps: list[float] = []
    for index in range(count):
        duration_ms = int(base_durations_ms[index])
        if duration_ms <= 0:
            raise ValueError(
                f"base_durations_ms[{index}] must be positive, got {duration_ms}"
            )
        units = float(spoken_units[index])
        if not math.isfinite(units) or units < 0:
            raise ValueError(
                f"spoken_units[{index}] must be finite and non-negative"
            )
        cps = units / (duration_ms / 1000.0) if units > 0 else 0.0

        abs_hard_bound = (
            float(abs_hard_speed) / base_speed
            if abs_hard_speed is not None
            else None
        )
        cps_hard_bound = (
            float(hard_max_cps) / cps
            if hard_max_cps is not None and cps > 0
            else None
        )
        hard_candidates = [float(max_speed)]
        if abs_hard_bound is not None:
            hard_candidates.append(abs_hard_bound)
        if cps_hard_bound is not None:
            hard_candidates.append(cps_hard_bound)
        hard_i = min(float(max_speed), max(min_floor, min(hard_candidates)))
        hard_without_abs = min(
            [float(max_speed)]
            + ([cps_hard_bound] if cps_hard_bound is not None else [])
        )
        hard_i_without_abs = min(
            float(max_speed), max(min_floor, hard_without_abs)
        )
        hard_without_cps = min(
            [float(max_speed)]
            + ([abs_hard_bound] if abs_hard_bound is not None else [])
        )
        hard_i_without_cps = min(
            float(max_speed), max(min_floor, hard_without_cps)
        )
        if hard_i < hard_i_without_abs - 1e-12:
            hard_abs_count += 1
        if hard_i < hard_i_without_cps - 1e-12:
            hard_cps_count += 1

        abs_soft_bound = (
            float(abs_soft_speed) / base_speed
            if abs_soft_speed is not None
            else None
        )
        cps_soft_bound = (
            float(soft_max_cps) / cps
            if soft_max_cps is not None and cps > 0
            else None
        )
        soft_candidates = [float(soft_max_rate)]
        if abs_soft_bound is not None:
            soft_candidates.append(abs_soft_bound)
        if cps_soft_bound is not None:
            soft_candidates.append(cps_soft_bound)
        soft_i = min(
            hard_i, max(min_floor, min(soft_candidates))
        )
        soft_without_abs = min(
            [float(soft_max_rate), hard_i]
            + ([cps_soft_bound] if cps_soft_bound is not None else [])
        )
        soft_i_without_abs = min(
            hard_i, max(min_floor, soft_without_abs)
        )
        soft_without_cps = min(
            [float(soft_max_rate), hard_i]
            + ([abs_soft_bound] if abs_soft_bound is not None else [])
        )
        soft_i_without_cps = min(
            hard_i, max(min_floor, soft_without_cps)
        )
        if soft_i < soft_i_without_abs - 1e-12:
            soft_abs_count += 1
        if soft_i < soft_i_without_cps - 1e-12:
            soft_cps_count += 1

        hard_rates.append(float(hard_i))
        soft_rates.append(float(soft_i))
        planned_soft_cps.append(cps * soft_i)
        planned_hard_cps.append(cps * hard_i)

    minimum_required = (
        sum(
            _minimum_fitted_duration_ms(int(duration), float(rate))
            for duration, rate in zip(base_durations_ms, hard_rates)
        )
        + total_gap_ms
    )
    relaxed = False
    minimum_after_relax = minimum_required
    if minimum_required > int(timeline_end_ms):
        hard_rates = [float(max_speed)] * count
        soft_rates = [
            min(float(max_speed), float(rate)) if rate is not None else None
            for rate in soft_rates
        ]
        relaxed = True
        minimum_after_relax = (
            sum(
                _minimum_fitted_duration_ms(int(duration), float(rate))
                for duration, rate in zip(base_durations_ms, hard_rates)
            )
            + total_gap_ms
        )

    return PerceptualBoundsResult(
        hard_rates=hard_rates,
        soft_rates=soft_rates,
        stats={
            "enabled": True,
            "base_speed": base_speed,
            "hard_capped_by_abs_count": hard_abs_count,
            "hard_capped_by_cps_count": hard_cps_count,
            "soft_capped_by_abs_count": soft_abs_count,
            "soft_capped_by_cps_count": soft_cps_count,
            "perceptual_hard_cap_relaxed": relaxed,
            "minimum_required_timeline_end_ms": minimum_after_relax,
            "minimum_required_before_relax_ms": minimum_required,
            "max_planned_soft_cps": round(max(planned_soft_cps), 4),
            "max_planned_hard_cps": round(max(planned_hard_cps), 4),
        },
    )


def _inv2(matrix: np.ndarray) -> np.ndarray:
    a = matrix[..., 0, 0]
    b = matrix[..., 0, 1]
    c = matrix[..., 1, 0]
    d = matrix[..., 1, 1]
    det = a * d - b * c
    if np.any(np.abs(det) < 1e-15):
        raise ValueError("singular block in global scheduler factorization")
    out = np.empty_like(matrix)
    out[..., 0, 0] = d / det
    out[..., 0, 1] = -b / det
    out[..., 1, 0] = -c / det
    out[..., 1, 1] = a / det
    return out


def _mm2(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.einsum("...ij,...jk->...ik", left, right)


def _mv2(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    return np.einsum("...ij,...j->...i", matrix, vector)


class _BlockTridiagonalFactor:
    """Constant-factor solver for a symmetric block-tridiagonal system.

    The factorization uses vectorized block cyclic reduction.  All level
    operators are prepared once; each solve only applies linear maps over
    O(log N) vectorized levels.
    """

    def __init__(self, diag: np.ndarray, upper: np.ndarray):
        size = diag.shape[0]
        levels: list[_ReductionLevel] = []
        a = diag.copy()
        b = upper.copy()
        while size > 1:
            even = np.arange(0, size, 2)
            odd = np.arange(1, size, 2)
            even_count = len(even)
            lower = np.zeros_like(b)
            lower[1:] = np.swapaxes(b[:-1], 1, 2)

            right_mask = even + 1 < size
            left_mask = even - 1 >= 0
            p = np.zeros((even_count, 2, 2), dtype=np.float64)
            q = np.zeros((even_count, 2, 2), dtype=np.float64)
            if np.any(right_mask):
                ev = even[right_mask]
                p[right_mask] = _mm2(b[ev], _inv2(a[ev + 1]))
            if np.any(left_mask):
                ev = even[left_mask]
                q[left_mask] = _mm2(lower[ev], _inv2(a[ev - 1]))

            next_a = a[even].copy()
            if np.any(right_mask):
                ev = even[right_mask]
                next_a[right_mask] -= _mm2(p[right_mask], lower[ev + 1])
            if np.any(left_mask):
                ev = even[left_mask]
                next_a[left_mask] -= _mm2(q[left_mask], b[ev - 1])

            next_b = np.zeros((even_count, 2, 2), dtype=np.float64)
            has_next_right = even + 2 < size
            if np.any(has_next_right):
                idx = np.flatnonzero(has_next_right)
                next_b[idx] = -_mm2(p[idx], b[even[idx] + 1])

            rpos = even + 1
            rpos[~right_mask] = size
            lpos = even - 1
            lpos[~left_mask] = size
            p[~right_mask] = 0.0
            q[~left_mask] = 0.0

            odd_left = odd // 2
            odd_right = odd // 2 + 1
            odd_right[odd + 1 >= size] = even_count

            odd_inv_a = _inv2(a[odd])
            odd_b = b[odd].copy()
            odd_c = lower[odd].copy()
            forward_pq = np.concatenate((p, q), axis=2)
            forward_nbr = np.stack((rpos, lpos), axis=1)
            backward_dec = np.concatenate(
                (odd_inv_a, -_mm2(odd_inv_a, odd_c), -_mm2(odd_inv_a, odd_b)),
                axis=2,
            )
            backward_nbr = np.stack((odd_left, odd_right), axis=1)
            levels.append(
                _ReductionLevel(
                    size=size,
                    even=even,
                    odd=odd,
                    even_count=even_count,
                    forward_pq=forward_pq,
                    forward_nbr=forward_nbr,
                    backward_dec=backward_dec,
                    backward_nbr=backward_nbr,
                )
            )
            a, b = next_a, next_b
            size = even_count
        self._levels = levels
        self._final_inv_a = _inv2(a)

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        current = rhs
        saved: list[np.ndarray] = []
        for level in self._levels:
            size = level.size
            padded = np.empty((size + 1, 2), dtype=np.float64)
            padded[:size] = current
            padded[size] = 0.0
            neighbors = padded[level.forward_nbr]
            neighbors = neighbors.reshape(neighbors.shape[0], 4)
            next_rhs = current[level.even] - _mv2(level.forward_pq, neighbors)
            saved.append(current[level.odd].copy())
            current = next_rhs

        result = _mv2(self._final_inv_a, current)
        for li in range(len(self._levels) - 1, -1, -1):
            level = self._levels[li]
            size = level.size
            even_count = level.even_count
            padded_x = np.empty((even_count + 1, 2), dtype=np.float64)
            padded_x[:even_count] = result
            padded_x[even_count] = 0.0
            neighbors_x = padded_x[level.backward_nbr]
            neighbors_x = neighbors_x.reshape(neighbors_x.shape[0], 4)
            backward_vec = np.empty((neighbors_x.shape[0], 6), dtype=np.float64)
            backward_vec[:, :2] = saved[li]
            backward_vec[:, 2:] = neighbors_x
            odd_x = _mv2(level.backward_dec, backward_vec)
            full = np.empty((size, 2), dtype=np.float64)
            full[level.even] = result
            full[level.odd] = odd_x
            result = full
        return result


def _round_ms(values: np.ndarray) -> np.ndarray:
    return np.rint(values * _SCALE_MS).astype(np.int64)


def _project_starts(
    raw_starts: np.ndarray,
    durations: np.ndarray,
    gaps: np.ndarray,
    timeline_end_ms: int,
    enforce_timeline_end: bool,
) -> np.ndarray:
    size = len(durations)
    earliest = np.zeros(size, dtype=np.int64)
    if size > 1:
        earliest[1:] = np.cumsum(durations[:-1] + gaps[:-1])
    starts = np.empty(size, dtype=np.int64)
    if enforce_timeline_end:
        upper_last = timeline_end_ms - int(durations[-1])
        if upper_last < int(earliest[-1]):
            raise ValueError("integer timeline cannot fit after rounding")
        starts[-1] = min(max(int(raw_starts[-1]), int(earliest[-1])), int(upper_last))
    else:
        starts[-1] = max(int(raw_starts[-1]), int(earliest[-1]))
    for i in range(size - 2, -1, -1):
        upper = int(starts[i + 1] - durations[i] - gaps[i])
        starts[i] = min(max(int(raw_starts[i]), int(earliest[i])), upper)
    return starts


def _evaluate_objective(
    starts_ms: np.ndarray,
    durations_ms: np.ndarray,
    source_starts_ms: np.ndarray,
    source_ends_ms: np.ndarray,
    base_durations_ms: np.ndarray,
    params: GlobalScheduleParams,
    *,
    soft_rates: Optional[np.ndarray] = None,
    soft_active: Optional[np.ndarray] = None,
    smooth_weights: Optional[np.ndarray] = None,
    start_weights: Optional[np.ndarray] = None,
    w_gap_after: Optional[np.ndarray] = None,
    max_natural_gaps_ms: Optional[np.ndarray] = None,
) -> float:
    starts_s = starts_ms / _SCALE_MS
    durations_s = durations_ms / _SCALE_MS
    source_starts_s = source_starts_ms / _SCALE_MS
    source_ends_s = source_ends_ms / _SCALE_MS
    base_s = base_durations_ms / _SCALE_MS
    end_delta = starts_s + durations_s - source_ends_s
    rates = durations_s / base_s
    if start_weights is not None:
        value = float(np.sum(start_weights * ((starts_s - source_starts_s) ** 2)))
    else:
        value = params.w_start * float(np.sum((starts_s - source_starts_s) ** 2))
    value += params.w_end * float(np.sum(end_delta**2))
    value += params.w_overrun * float(np.sum(np.maximum(0.0, end_delta) ** 2))
    value += params.w_rate * float(np.sum((rates - 1.0) ** 2))
    if len(rates) > 1:
        weights = (
            smooth_weights
            if smooth_weights is not None
            else np.full(len(rates) - 1, params.w_smooth, dtype=np.float64)
        )
        value += float(np.sum(weights * (rates[1:] - rates[:-1]) ** 2))
        if (
            w_gap_after is not None
            and max_natural_gaps_ms is not None
            and bool(np.any(w_gap_after[:-1] > 0.0))
        ):
            actual_gaps_s = starts_s[1:] - starts_s[:-1] - durations_s[:-1]
            max_natural_s = max_natural_gaps_ms[:-1] / _SCALE_MS
            excess_gap_s = np.maximum(0.0, actual_gaps_s - max_natural_s)
            value += float(np.sum(w_gap_after[:-1] * (excess_gap_s**2)))
    if (
        (params.w_soft_speed > 0.0 or params.w_soft_speed_l1 > 0.0)
        and soft_rates is not None
        and soft_active is not None
        and bool(np.any(soft_active))
    ):
        soft_mins_s = base_s / soft_rates
        soft_excess = np.where(
            soft_active,
            np.maximum(0.0, soft_mins_s - durations_s) / base_s,
            0.0,
        )
        value += params.w_soft_speed_l1 * float(np.sum(soft_excess))
        value += params.w_soft_speed * float(np.sum(soft_excess**2))
    return float(value)


def _trim_to_timeline(
    durations: np.ndarray,
    minimums: np.ndarray,
    timeline_end_ms: int,
    total_gaps_ms: int,
    starts_ms: np.ndarray,
    source_ends_ms: np.ndarray,
    base_durations_ms: np.ndarray,
    params: GlobalScheduleParams,
    *,
    soft_rates: Optional[np.ndarray] = None,
    soft_active: Optional[np.ndarray] = None,
    smooth_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    excess = int(np.sum(durations)) + total_gaps_ms - timeline_end_ms
    if excess <= 0:
        return durations
    durations = durations.copy()
    while excess > 0:
        slack = durations - minimums
        if not np.any(slack > 0):
            raise ValueError("integer timeline cannot fit after timeline repair")
        rates = durations / base_durations_ms
        marginal = 2.0 * params.w_rate * (rates - 1.0) / base_durations_ms
        end_delta = starts_ms + durations - source_ends_ms
        marginal += 2.0 * params.w_end * end_delta / 1_000_000.0
        marginal += np.where(
            end_delta > 0.0,
            2.0 * params.w_overrun * end_delta / 1_000_000.0,
            0.0,
        )
        if (
            (params.w_soft_speed > 0.0 or params.w_soft_speed_l1 > 0.0)
            and soft_rates is not None
            and soft_active is not None
            and bool(np.any(soft_active))
        ):
            soft_limits_ms = base_durations_ms / soft_rates
            current_gap = np.maximum(0.0, soft_limits_ms - durations)
            next_gap = np.maximum(0.0, soft_limits_ms - (durations - 1.0))
            soft_l2_delta = (
                params.w_soft_speed
                * (next_gap**2 - current_gap**2)
                / (base_durations_ms**2)
            )
            soft_l1_delta = (
                params.w_soft_speed_l1
                * (next_gap - current_gap)
                / base_durations_ms
            )
            marginal += np.where(soft_active, soft_l1_delta + soft_l2_delta, 0.0)
        if len(durations) > 1:
            weights = (
                smooth_weights
                if smooth_weights is not None
                else np.full(len(durations) - 1, params.w_smooth, dtype=np.float64)
            )
            marginal[1:] += (
                2.0 * weights * (rates[1:] - rates[:-1]) / base_durations_ms[1:]
            )
            marginal[:-1] += (
                2.0 * weights * (rates[:-1] - rates[1:]) / base_durations_ms[:-1]
            )
        marginal = np.where(slack > 0, marginal, np.inf)
        index = int(np.argmin(marginal))
        step = 1 if excess <= len(durations) else max(1, excess // len(durations))
        step = min(step, int(slack[index]), excess)
        durations[index] -= step
        excess -= step
    return durations


def solve_global_schedule(
    groups: list[ScheduleGroupInput],
    params: Optional[GlobalScheduleParams] = None,
) -> GlobalScheduleResult:
    """Solve the global 1D timing/rate QP and return an exact integer schedule."""
    started = time.perf_counter()
    params = params or GlobalScheduleParams()
    _validate_params(params)

    if not groups:
        return GlobalScheduleResult(
            groups=[],
            feasible=True,
            iterations=0,
            objective_value=0.0,
            max_constraint_violation_ms=0.0,
            solve_ms=round((time.perf_counter() - started) * 1000.0, 3),
            timeline_end_ms=params.timeline_end_ms,
            converged=True,
            termination_reason="empty",
            final_primal_residual=0.0,
            final_dual_residual=0.0,
        )

    count = len(groups)
    source_starts = np.array([int(g.source_start_ms) for g in groups], dtype=np.float64)
    source_ends = np.array([int(g.source_end_ms) for g in groups], dtype=np.float64)
    base_durations = np.array([int(g.base_duration_ms) for g in groups], dtype=np.float64)
    gaps = np.array([max(0, int(g.min_gap_after_ms)) for g in groups], dtype=np.int64)
    gaps[-1] = 0

    for group in groups:
        if int(group.base_duration_ms) <= 0:
            raise ValueError(f"group {group.group_id} base_duration_ms must be positive")
        if int(group.min_gap_after_ms) < 0:
            raise ValueError(f"group {group.group_id} min_gap_after_ms must be non-negative")
        if group.start_weight is not None and (
            not math.isfinite(group.start_weight) or group.start_weight < 0
        ):
            raise ValueError(f"group {group.group_id} start_weight must be finite and non-negative")
        if not math.isfinite(group.w_gap_after) or group.w_gap_after < 0:
            raise ValueError(f"group {group.group_id} w_gap_after must be finite and non-negative")
        if group.max_natural_gap_after_ms is not None and int(group.max_natural_gap_after_ms) < 0:
            raise ValueError(
                f"group {group.group_id} max_natural_gap_after_ms must be non-negative"
            )

    start_weights = np.array(
        [
            params.w_start if g.start_weight is None else float(g.start_weight)
            for g in groups
        ],
        dtype=np.float64,
    )
    w_gap_after = np.array(
        [
            float(g.w_gap_after) if g.max_natural_gap_after_ms is not None else 0.0
            for g in groups
        ],
        dtype=np.float64,
    )
    w_gap_after[-1] = 0.0
    max_natural_gaps_ms = np.array(
        [
            max(int(gaps[index]), int(g.max_natural_gap_after_ms))
            if g.max_natural_gap_after_ms is not None
            else int(gaps[index])
            for index, g in enumerate(groups)
        ],
        dtype=np.float64,
    )
    has_gap_penalty = count > 1 and bool(np.any(w_gap_after[:-1] > 0.0))

    min_rates = np.array(
        [
            params.min_rate if g.min_rate is None else float(g.min_rate)
            for g in groups
        ],
        dtype=np.float64,
    )
    max_rates = np.array(
        [
            params.max_rate if g.max_rate is None else float(g.max_rate)
            for g in groups
        ],
        dtype=np.float64,
    )
    soft_rates = np.empty(count, dtype=np.float64)
    for index in range(count):
        rmin = min_rates[index]
        rmax = max_rates[index]
        if not math.isfinite(rmin) or rmin <= 0 or not math.isfinite(rmax) or rmax <= 0:
            raise ValueError(f"group {groups[index].group_id} has invalid rate bounds")
        if rmin > rmax:
            raise ValueError(f"group {groups[index].group_id} min_rate exceeds max_rate")
        group_soft = groups[index].soft_max_rate
        soft_raw = (
            params.soft_max_rate if group_soft is None else float(group_soft)
        )
        if soft_raw is None:
            soft_rates[index] = rmax
        else:
            if not math.isfinite(soft_raw) or soft_raw <= 0:
                raise ValueError(
                    f"group {groups[index].group_id} has invalid soft_max_rate"
                )
            if soft_raw < rmin:
                raise ValueError(
                    f"group {groups[index].group_id} soft_max_rate must be at least min_rate"
                )
            soft_rates[index] = min(soft_raw, rmax)
    soft_active = (soft_rates < max_rates - 1e-12) & (
        params.w_soft_speed > 0.0 or params.w_soft_speed_l1 > 0.0
    )

    minimums = np.empty(count, dtype=np.int64)
    maximums = np.empty(count, dtype=np.int64)
    max_rate_fractions: dict[float, Fraction] = {}
    min_rate_fractions: dict[float, Fraction] = {}
    for index, group in enumerate(groups):
        duration = int(group.base_duration_ms)
        rmax = float(max_rates[index])
        rmin = float(min_rates[index])
        max_fraction = max_rate_fractions.get(rmax)
        if max_fraction is None:
            max_fraction = Fraction(str(rmax))
            max_rate_fractions[rmax] = max_fraction
        min_fraction = min_rate_fractions.get(rmin)
        if min_fraction is None:
            min_fraction = Fraction(str(rmin))
            min_rate_fractions[rmin] = min_fraction
        lmin = (
            duration * max_fraction.denominator + max_fraction.numerator - 1
        ) // max_fraction.numerator
        minimums[index] = lmin
        lmax = duration * min_fraction.denominator // min_fraction.numerator
        maximums[index] = max(lmin, lmax)

    timeline_end = (
        int(params.timeline_end_ms)
        if params.timeline_end_ms is not None
        else int(max(int(g.source_end_ms) for g in groups))
    )
    total_minimum = int(np.sum(minimums)) + int(np.sum(gaps[:-1]))
    if params.enforce_timeline_end and total_minimum > timeline_end:
        earliest = np.zeros(count, dtype=np.int64)
        if count > 1:
            earliest[1:] = np.cumsum(minimums[:-1] + gaps[:-1])
        fallback_groups = []
        for index, group in enumerate(groups):
            duration = int(minimums[index])
            start = int(earliest[index])
            end = start + duration
            fallback_groups.append(
                ScheduledGroup(
                    group_id=group.group_id,
                    start_ms=start,
                    target_duration_ms=duration,
                    end_ms=end,
                    target_rate=float(group.base_duration_ms / duration),
                    overrun_ms=max(0, end - int(group.source_end_ms)),
                )
            )
        reason = (
            f"minimum required timeline end {total_minimum} ms "
            f"exceeds timeline end {timeline_end} ms"
        )
        return GlobalScheduleResult(
            groups=fallback_groups,
            feasible=False,
            iterations=0,
            objective_value=float("inf"),
            max_constraint_violation_ms=float(total_minimum - timeline_end),
            solve_ms=round((time.perf_counter() - started) * 1000.0, 3),
            infeasible_reason=reason,
            minimum_required_timeline_end_ms=total_minimum,
            timeline_end_ms=timeline_end,
            converged=False,
            termination_reason="infeasible_timeline",
        )

    scale = _SCALE_MS
    source_starts_s = source_starts / scale
    source_ends_s = source_ends / scale
    base_s = base_durations / scale
    gaps_s = gaps / scale
    timeline_end_s = timeline_end / scale
    minimums_s = minimums / scale
    maximums_s = maximums / scale
    soft_mins_s = base_s / soft_rates
    soft_c = np.where(
        soft_active,
        2.0 * params.w_soft_speed / (base_s**2),
        0.0,
    )
    soft_tau = np.where(
        soft_active,
        params.w_soft_speed_l1 / base_s,
        0.0,
    )
    if params.w_smooth > 0.0 and count > 1:
        if params.smooth_pause_decay_ms > 0.0:
            source_pauses_ms = np.maximum(
                0.0, source_starts[1:] - source_ends[:-1]
            )
            smooth_weights = params.w_smooth * np.exp(
                -source_pauses_ms / params.smooth_pause_decay_ms
            )
        else:
            smooth_weights = np.full(
                count - 1, params.w_smooth, dtype=np.float64
            )
    else:
        smooth_weights = np.zeros(max(0, count - 1), dtype=np.float64)

    rate_curvature = float(np.mean(1.0 / (base_s**2)))
    max_w_start = float(np.max(start_weights))
    overrun_stiffness = min(
        0.5 * params.w_overrun,
        max_w_start + params.w_rate,
    )
    rho = max(
        1e-3,
        4.0
        * (
            max_w_start
            + params.w_end
            + params.w_rate
            + overrun_stiffness
            + 0.1 * rate_curvature
        ),
    )

    diag = np.zeros((count, 2, 2), dtype=np.float64)
    upper = np.zeros((count, 2, 2), dtype=np.float64)
    rhs_t = np.zeros(count, dtype=np.float64)
    rhs_l = np.zeros(count, dtype=np.float64)

    diag[:, 0, 0] += 2.0 * (start_weights + params.w_end)
    diag[:, 0, 1] += 2.0 * params.w_end
    diag[:, 1, 0] += 2.0 * params.w_end
    diag[:, 1, 1] += 2.0 * params.w_end + 2.0 * params.w_rate / (base_s**2)
    rhs_t += 2.0 * start_weights * source_starts_s + 2.0 * params.w_end * source_ends_s
    rhs_l += 2.0 * params.w_end * source_ends_s + 2.0 * params.w_rate / base_s

    if params.w_smooth > 0 and count > 1:
        diag[:-1, 1, 1] += 2.0 * smooth_weights / (base_s[:-1] ** 2)
        diag[1:, 1, 1] += 2.0 * smooth_weights / (base_s[1:] ** 2)
        upper[:-1, 1, 1] -= 2.0 * smooth_weights / (base_s[:-1] * base_s[1:])

    if count > 1:
        diag[:-1, 0, 0] += rho
        diag[:-1, 0, 1] += rho
        diag[:-1, 1, 0] += rho
        diag[:-1, 1, 1] += rho
        diag[1:, 0, 0] += rho
        upper[:-1, 0, 0] -= rho
        upper[:-1, 1, 0] -= rho

    diag[:, 0, 0] += rho
    diag[:, 0, 1] += rho
    diag[:, 1, 0] += rho
    diag[:, 1, 1] += rho
    diag[:, 1, 1] += rho
    diag[0, 0, 0] += rho
    if params.enforce_timeline_end:
        diag[-1, 0, 0] += rho
        diag[-1, 0, 1] += rho
        diag[-1, 1, 0] += rho
        diag[-1, 1, 1] += rho

    factor = _BlockTridiagonalFactor(diag, upper)
    t0 = np.maximum(0.0, source_starts_s)
    l0 = np.clip(base_s, minimums_s, maximums_s)
    z_slack = np.maximum(0.0, t0[1:] - t0[:-1] - l0[:-1] - gaps_s[:-1])
    z_hinge = t0 + l0 - source_ends_s
    z_box = l0.copy()
    z_start_boundary = float(t0[0])
    z_end_boundary = min(timeline_end_s, float(t0[-1] + l0[-1]))
    u_slack = np.zeros(max(0, count - 1), dtype=np.float64)
    u_hinge = np.zeros(count, dtype=np.float64)
    u_box = np.zeros(count, dtype=np.float64)
    u_start_boundary = 0.0
    u_end_boundary = 0.0
    hinge_scale = rho / (rho + 2.0 * params.w_overrun)
    allow_slack_s = (
        np.maximum(0.0, (max_natural_gaps_ms[:-1] - gaps[:-1]) / scale)
        if count > 1
        else np.zeros(0, dtype=np.float64)
    )
    gap_scale = (
        rho / (rho + 2.0 * w_gap_after[:-1])
        if count > 1
        else np.zeros(0, dtype=np.float64)
    )

    x = np.column_stack((t0, l0))
    iterations = 0
    converged = False
    termination_reason = "max_iter"
    final_primal: Optional[float] = None
    final_dual: Optional[float] = None
    for iteration in range(params.max_iter):
        iterations = iteration + 1
        rt = rhs_t.copy()
        rl = rhs_l.copy()
        if count > 1:
            slack_a = gaps_s[:-1] + z_slack - u_slack
            rt[:-1] -= rho * slack_a
            rl[:-1] -= rho * slack_a
            rt[1:] += rho * slack_a
        hinge_a = source_ends_s + z_hinge - u_hinge
        rt += rho * hinge_a
        rl += rho * hinge_a
        rl += rho * (z_box - u_box)
        rt[0] += rho * (z_start_boundary - u_start_boundary)
        if params.enforce_timeline_end:
            end_a = z_end_boundary - u_end_boundary
            rt[-1] += rho * end_a
            rl[-1] += rho * end_a

        x = factor.solve(np.stack([rt, rl], axis=1))
        starts_s = x[:, 0]
        durations_s = x[:, 1]

        primal = 0.0
        dual_step = 0.0
        if count > 1:
            prev_z_slack = z_slack if has_gap_penalty else None
            nonoverlap = starts_s[1:] - starts_s[:-1] - durations_s[:-1] - gaps_s[:-1]
            relaxed = _OVER_RELAXATION * nonoverlap + (1.0 - _OVER_RELAXATION) * z_slack
            slack_target = relaxed + u_slack
            if has_gap_penalty:
                z_slack = np.where(
                    slack_target <= 0.0,
                    0.0,
                    np.where(
                        slack_target <= allow_slack_s,
                        slack_target,
                        allow_slack_s + (slack_target - allow_slack_s) * gap_scale,
                    ),
                )
                assert prev_z_slack is not None
                dual_step = max(dual_step, float(np.max(np.abs(z_slack - prev_z_slack))))
            else:
                z_slack = np.maximum(0.0, slack_target)
            u_slack += relaxed - z_slack
            primal = max(primal, float(np.max(np.abs(nonoverlap - z_slack))))

        prev_z_hinge = z_hinge if has_gap_penalty else None
        hinge = starts_s + durations_s - source_ends_s
        relaxed = _OVER_RELAXATION * hinge + (1.0 - _OVER_RELAXATION) * z_hinge
        target = relaxed + u_hinge
        z_hinge = np.where(target > 0.0, target * hinge_scale, target)
        if prev_z_hinge is not None:
            dual_step = max(dual_step, float(np.max(np.abs(z_hinge - prev_z_hinge))))
        u_hinge += relaxed - z_hinge
        primal = max(primal, float(np.max(np.abs(hinge - z_hinge))))

        prev_z_box = z_box if has_gap_penalty else None
        relaxed = _OVER_RELAXATION * durations_s + (1.0 - _OVER_RELAXATION) * z_box
        box_target = relaxed + u_box
        if bool(np.any(soft_active)):
            soft_gap = np.maximum(0.0, soft_mins_s - box_target)
            soft_delta = np.maximum(
                0.0, rho * soft_gap - soft_tau
            ) / (rho + soft_c)
            soft_target = soft_mins_s - soft_delta
            box_target = np.where(
                (box_target < soft_mins_s) & soft_active,
                soft_target,
                box_target,
            )
        z_box = np.clip(box_target, minimums_s, maximums_s)
        if prev_z_box is not None:
            dual_step = max(dual_step, float(np.max(np.abs(z_box - prev_z_box))))
        u_box += relaxed - z_box
        primal = max(primal, float(np.max(np.abs(durations_s - z_box))))

        relaxed = (
            _OVER_RELAXATION * float(starts_s[0])
            + (1.0 - _OVER_RELAXATION) * z_start_boundary
        )
        z_start_boundary = max(0.0, relaxed + u_start_boundary)
        u_start_boundary += relaxed - z_start_boundary
        primal = max(primal, abs(float(starts_s[0]) - z_start_boundary))

        if params.enforce_timeline_end:
            end_value = float(starts_s[-1] + durations_s[-1])
            relaxed = _OVER_RELAXATION * end_value + (1.0 - _OVER_RELAXATION) * z_end_boundary
            z_end_boundary = min(timeline_end_s, relaxed + u_end_boundary)
            u_end_boundary += relaxed - z_end_boundary
            primal = max(primal, abs(end_value - z_end_boundary))

        final_primal = primal
        final_dual = rho * dual_step
        if final_primal < params.tol and (
            not has_gap_penalty or final_dual < 10.0 * params.tol
        ):
            converged = True
            termination_reason = "converged"
            break

    durations_int = np.clip(
        _round_ms(x[:, 1]),
        minimums,
        maximums,
    )
    raw_starts_int = _round_ms(x[:, 0])
    if params.enforce_timeline_end:
        durations_int = _trim_to_timeline(
            durations_int,
            minimums,
            timeline_end,
            int(np.sum(gaps[:-1])),
            raw_starts_int.astype(np.float64),
            source_ends,
            base_durations,
            params,
            soft_rates=soft_rates,
            soft_active=soft_active,
            smooth_weights=smooth_weights,
        )
    starts_int = _project_starts(
        raw_starts_int,
        durations_int,
        gaps,
        timeline_end,
        params.enforce_timeline_end,
    )

    max_violation = 0.0
    max_violation = max(max_violation, float(max(0, -int(starts_int[0]))))
    if count > 1:
        violation = starts_int[:-1] + durations_int[:-1] + gaps[:-1] - starts_int[1:]
        max_violation = max(max_violation, float(np.max(np.maximum(0, violation))))
    if params.enforce_timeline_end:
        max_violation = max(
            max_violation,
            float(max(0, int(starts_int[-1] + durations_int[-1] - timeline_end))),
        )

    objective = _evaluate_objective(
        starts_int.astype(np.float64),
        durations_int.astype(np.float64),
        source_starts,
        source_ends,
        base_durations,
        params,
        soft_rates=soft_rates,
        soft_active=soft_active,
        smooth_weights=smooth_weights,
        start_weights=start_weights,
        w_gap_after=w_gap_after,
        max_natural_gaps_ms=max_natural_gaps_ms,
    )
    scheduled: list[ScheduledGroup] = []
    for index, group in enumerate(groups):
        start = int(starts_int[index])
        duration = int(durations_int[index])
        end = start + duration
        scheduled.append(
            ScheduledGroup(
                group_id=group.group_id,
                start_ms=start,
                target_duration_ms=duration,
                end_ms=end,
                target_rate=float(group.base_duration_ms / duration),
                overrun_ms=max(0, end - int(group.source_end_ms)),
            )
        )
    return GlobalScheduleResult(
        groups=scheduled,
        feasible=True,
        iterations=iterations,
        objective_value=objective,
        max_constraint_violation_ms=max_violation,
        solve_ms=round((time.perf_counter() - started) * 1000.0, 3),
        minimum_required_timeline_end_ms=total_minimum,
        timeline_end_ms=timeline_end,
        converged=converged,
        termination_reason=termination_reason,
        final_primal_residual=final_primal,
        final_dual_residual=final_dual,
    )
