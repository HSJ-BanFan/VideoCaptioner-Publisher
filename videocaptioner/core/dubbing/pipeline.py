"""End-to-end subtitle dubbing pipeline with phrase grouping and synced subtitle output."""

import hashlib
import json
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Literal, Optional

import numpy as np

from videocaptioner.core.speech import (
    SpeechProviderConfig,
    SynthesisRequest,
    create_speech_synthesizer,
)
from videocaptioner.core.split.sentence_grouper import split_chinese_clauses_balanced
from videocaptioner.core.utils.text_utils import ending_punctuation

from .audio import (
    change_tempo,
    create_timeline_audio,
    get_audio_duration_ms,
    mux_dubbed_audio,
    trim_speech_padding,
)
from .global_scheduler import (
    GlobalScheduleParams,
    GlobalScheduleResult,
    ScheduleGroupInput,
    compute_perceptual_rate_bounds,
    solve_global_schedule,
)
from .models import DubbingConfig, DubbingResult, DubbingSegment, SpeakerProfile
from .pause_aware import (
    compute_adaptive_pause_gap_ms,
    extract_source_speech_mask,
    has_acoustic_silence_barrier,
    longest_boundary_silence_ms,
    refine_segments_with_speech_mask,
    resolve_vad_method,
)
from .pilot_calibration import (
    PilotCalibrationParams,
    compute_calibrated_speed,
    select_pilot_indices,
)
from .rewriter import rewrite_segments_if_needed
from .subtitle_parser import load_dubbing_segments

ProgressCallback = Callable[[int, str], None]

_OPEN_END_CHARS = set("的得从在把被向给往于和与及或而但并让将由按比")
_EN_OPEN_END_WORDS = frozenset(
    {
        "a", "an", "the", "of", "to", "in", "for", "with", "on", "at", "from", "by",
        "about", "into", "onto", "over", "under", "between", "among", "through",
        "across", "against", "toward", "towards", "without", "within", "that",
        "which", "who", "whom", "whose", "where", "when", "while", "if", "because",
        "although", "though", "unless", "until", "since", "than", "as", "and", "or",
        "but", "nor", "is", "are", "was", "were", "be", "been", "being", "have",
        "has", "had", "do", "does", "did", "can", "could", "will", "would", "shall",
        "should", "may", "might", "must", "my", "your", "his", "her", "its", "our",
        "their", "this", "these", "those", "very", "quite", "really", "not",
    }
)
_EN_PREDICATE_START_WORDS = frozenset(
    {
        "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did",
        "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    }
)
_EN_CORRELATIVE_PAIRS: tuple[tuple[re.Pattern[str], frozenset[str]], ...] = (
    (re.compile(r"\bbetween\b", re.IGNORECASE), frozenset({"and"})),
    (re.compile(r"\bboth\b", re.IGNORECASE), frozenset({"and"})),
    (re.compile(r"\beither\b", re.IGNORECASE), frozenset({"or"})),
    (re.compile(r"\bneither\b", re.IGNORECASE), frozenset({"nor"})),
    (re.compile(r"\bnot\s+only\b", re.IGNORECASE), frozenset({"but"})),
)
_TRAILING_CLOSERS = "\"'”’）)]】》」』"
_PUNC_END = tuple("，。！？；：、—…,.!?;:-")
_SENTENCE_END = (".", "?", "!", "。", "！", "？")
_CLAUSE_END = (".", "?", "!", ",", ";", ":", "—", "--", "，", "。", "！", "？", "；", "：", "、")
_MIN_DISPLAY_CUE_MS = 120
_DISPLAY_GAP_MS = 10
_TIMING_PROVENANCE_RANK = {
    "group_exact": 0,
    "word_boundary": 1,
    "intra_word_interpolated": 2,
    "group_estimated": 3,
}


def _combine_timing_provenance(a: str, b: str) -> str:
    return a if _TIMING_PROVENANCE_RANK.get(a, 3) >= _TIMING_PROVENANCE_RANK.get(b, 3) else b


def _clean_display_text(text: str) -> str:
    stripped = text.strip()
    return re.sub(r"[，。]+$", "", stripped).strip() or stripped


def _join_display_texts(left: str, right: str) -> str:
    left_s = left.strip()
    right_s = right.strip()
    if not left_s:
        return right_s
    if not right_s:
        return left_s
    if left_s.endswith(_PUNC_END):
        return left_s + right_s
    if re.search(r"[\u4e00-\u9fff]", left_s + right_s):
        return left_s + "，" + right_s
    return left_s + " " + right_s


def _strip_trailing_closers(text: str) -> str:
    return text.strip().rstrip(_TRAILING_CLOSERS).rstrip()


def _ends_with_sentence_punct(text: str) -> bool:
    core = _strip_trailing_closers(text)
    return bool(core) and core.endswith(_SENTENCE_END)


def _ends_with_clause_punct(text: str) -> bool:
    core = _strip_trailing_closers(text)
    return bool(core) and core.endswith(_CLAUSE_END)


def _ends_with_punc(text: str) -> bool:
    core = _strip_trailing_closers(text)
    return bool(core) and core.endswith(_PUNC_END)


def _spoken_units(text: str) -> float:
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    latin_words = len(re.findall(r"[A-Za-z0-9]+", text))
    return cjk + latin_words * 1.5


def _en_words_lower(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", text.lower())


def _boundary_split_cost(
    left: DubbingSegment,
    right: DubbingSegment,
    *,
    speech_mask: Optional[np.ndarray] = None,
    frame_ms: float = 32.0,
) -> float:
    """Score splitting a long continuous sentence between ``left`` and ``right`` (lower is better)."""
    src_l = (left.source_text or "").strip()
    src_r = (right.source_text or "").strip()
    zh_l = left.text_for_tts.strip()
    src_cp = _ends_with_clause_punct(src_l)
    zh_cp = _ends_with_clause_punct(zh_l)
    if src_cp:
        cost = 0.0
    elif zh_cp:
        cost = 18.0
    else:
        cost = 30.0

    if not src_cp and src_l and src_r:
        wl = _en_words_lower(src_l)
        wr = _en_words_lower(src_r)
        if wl and wl[-1] in _EN_OPEN_END_WORDS:
            cost += 25.0
        if wr and wr[0] in _EN_PREDICATE_START_WORDS:
            cost += 20.0
        if wr:
            first_r = wr[0]
            for pattern, partners in _EN_CORRELATIVE_PAIRS:
                if first_r in partners and pattern.search(src_l):
                    cost += 20.0
                    break
    if zh_l and zh_l[-1] in _OPEN_END_CHARS:
        cost += 25.0

    if speech_mask is not None:
        sil_ms = longest_boundary_silence_ms(
            speech_mask,
            int(left.end_ms),
            int(right.start_ms),
            frame_ms=frame_ms,
        )
    else:
        sil_ms = float(max(0, int(right.start_ms) - int(left.end_ms)))
    if sil_ms <= 0.0:
        cost += 6.0
    else:
        cost -= min(6.0, sil_ms / 40.0)
    return cost


def _partition_long_sentence_span(
    span_segs: list[DubbingSegment],
    *,
    max_span_ms: int,
    max_units: float,
    speech_mask: Optional[np.ndarray] = None,
    frame_ms: float = 32.0,
) -> list[list[DubbingSegment]]:
    """Partition an over-limit continuous sentence span via exact DP.

    Preserves clean source clause boundaries, avoids splitting tight English/Chinese
    phrases (e.g. correlative ``between A and B`` or subject-predicate pairs),
    prefers real acoustic breaths, and avoids overloaded/orphan tail fragments.
    """
    k = len(span_segs)
    if k <= 1:
        return [span_segs] if span_segs else []
    total_span = int(span_segs[-1].end_ms) - int(span_segs[0].start_ms)
    unit_list = [_spoken_units(seg.text_for_tts) for seg in span_segs]
    total_units = sum(unit_list)
    if total_span <= max_span_ms and total_units <= max_units:
        return [span_segs]

    min_groups = max(
        2,
        math.ceil(max(1, total_span) / max(1, max_span_ms)),
        math.ceil(max(0.0, total_units) / max(1.0, max_units)),
    )
    ideal_dur = total_span / min_groups
    boundary_costs = [
        _boundary_split_cost(
            span_segs[idx],
            span_segs[idx + 1],
            speech_mask=speech_mask,
            frame_ms=frame_ms,
        )
        for idx in range(k - 1)
    ]

    dp = [float("inf")] * (k + 1)
    prev = [-1] * (k + 1)
    dp[0] = 0.0
    for j in range(1, k + 1):
        units_acc = 0.0
        for i in range(j - 1, -1, -1):
            units_acc += unit_list[i]
            dur_ms = int(span_segs[j - 1].end_ms) - int(span_segs[i].start_ms)
            if j - 1 > i and (dur_ms > max_span_ms or units_acc > max_units):
                break
            dur_s = max(0.1, dur_ms / 1000.0)
            density = units_acc / dur_s
            group_cost = 10.0
            if density > 5.2:
                group_cost += 18.0 * ((density - 5.2) ** 2)
            if dur_ms < 2400:
                group_cost += 6.0 * (((2400 - dur_ms) / 1000.0) ** 2)
            group_cost += 0.15 * (((dur_ms - ideal_dur) / 1000.0) ** 2)
            split_cost = boundary_costs[i - 1] if i > 0 else 0.0
            candidate = dp[i] + group_cost + split_cost
            if candidate < dp[j]:
                dp[j] = candidate
                prev[j] = i

    groups: list[list[DubbingSegment]] = []
    cursor = k
    while cursor > 0:
        start = prev[cursor]
        if start < 0:
            start = cursor - 1
        groups.append(span_segs[start:cursor])
        cursor = start
    groups.reverse()
    return groups


def estimate_provider_rate_gain_beta(
    pilot_samples: list[dict[str, Any]],
    base_durations_ms: dict[int, int],
    *,
    base_speed: float,
    probe_speed: float = 1.0,
    prior_beta: float = 0.97,
    min_samples: int = 3,
    min_speed_delta: float = 0.03,
) -> tuple[float, str]:
    """Estimate the provider's power-law rate gain beta from paired pilot/base clips."""
    if (
        not math.isfinite(base_speed)
        or base_speed <= 0
        or not math.isfinite(probe_speed)
        or probe_speed <= 0
    ):
        return prior_beta, "prior"
    if abs(base_speed - probe_speed) < min_speed_delta - 1e-12:
        return prior_beta, "prior"
    log_speed_ratio = math.log(base_speed / probe_speed)
    if abs(log_speed_ratio) < 1e-9:
        return prior_beta, "prior"
    estimates: list[float] = []
    for sample in pilot_samples or []:
        if not isinstance(sample, dict) or not sample.get("ok", False):
            continue
        try:
            raw_group_id = sample.get("group_id")
            raw_probe_duration = sample.get("trimmed_duration_ms")
            if raw_group_id is None or raw_probe_duration is None:
                continue
            group_id = int(raw_group_id)
            probe_duration = int(raw_probe_duration)
            base_duration = int(base_durations_ms.get(group_id, 0))
        except (TypeError, ValueError):
            continue
        if probe_duration <= 0 or base_duration <= 0:
            continue
        estimate = math.log(probe_duration / base_duration) / log_speed_ratio
        if math.isfinite(estimate):
            estimates.append(estimate)
    if len(estimates) < max(1, min_samples):
        return prior_beta, "prior"
    beta = float(np.median(np.asarray(estimates, dtype=np.float64)))
    if not math.isfinite(beta):
        return prior_beta, "prior"
    return max(0.85, min(1.05, beta)), "pilot_empirical"


def _minimum_fitted_duration_ms(duration_ms: int, max_speed: float) -> int:
    return math.ceil(Fraction(duration_ms) / Fraction(str(max_speed)))


def _source_sentence_ends(segment: DubbingSegment) -> bool:
    reference = segment.source_text or segment.text_for_tts
    return _ends_with_sentence_punct(reference) or ending_punctuation(segment.text_for_tts) in {
        "?",
        "!",
        "？",
        "！",
    }


def _join_spoken_clauses(left: str, right: str, source_left: str) -> str:
    left_s = left.strip()
    right_s = right.strip()
    if not left_s:
        return right_s
    if not right_s:
        return left_s

    is_cjk = bool(re.search(r"[\u4e00-\u9fff]", left_s + right_s))
    if source_left and not _ends_with_sentence_punct(source_left) and left_s.endswith("。"):
        left_s = left_s[:-1] + ("，" if is_cjk else ",")
    if _ends_with_punc(left_s):
        return left_s + right_s if is_cjk else left_s + " " + right_s

    src_core = _strip_trailing_closers(source_left)
    comma = "，" if is_cjk else ", "
    period = "。" if is_cjk else ". "
    dash = "——" if is_cjk else " — "

    if _ends_with_sentence_punct(source_left):
        return left_s + period + right_s
    if src_core.endswith((",", ";", ":", "，", "；", "：", "、")):
        return left_s + comma + right_s
    if src_core.endswith(("—", "--")):
        return left_s + dash + right_s
    if is_cjk:
        left_units = _spoken_units(left_s)
        right_units = _spoken_units(right_s)
        last_clause = re.split(r"[，。！？；：、—…,.!?;:]+", left_s)[-1].strip()
        last_clause_units = _spoken_units(last_clause)
        if left_units <= 4.5:
            return left_s + right_s
        if left_s[-1] in _OPEN_END_CHARS and not (last_clause_units >= 8.0 and right_units >= 8.0):
            return left_s + right_s
        return left_s + "，" + right_s
    return left_s + " " + right_s


def _ms_to_srt_time(ms: int) -> str:
    ms = max(0, int(round(ms)))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


@dataclass
class _PhraseGroup:
    group_id: int
    segments: list[DubbingSegment]
    tts_text: str
    char_spans: list[tuple[int, int]]
    start_ms: int
    end_ms: int
    raw_path: str = ""
    trimmed_path: str = ""
    fitted_path: str = ""
    raw_duration_ms: int = 0
    trim_start_ms: int = 0
    trimmed_duration_ms: int = 0
    fitted_duration_ms: int = 0
    placed_start_ms: int = 0
    actual_start_ms: int = 0
    actual_end_ms: int = 0
    speed_factor: float = 1.0
    word_boundaries: list[dict[str, Any]] = field(default_factory=list)
    warning: Optional[str] = None
    initial_trimmed_duration_ms: int = 0
    native_speed_factor: float = 1.0
    coverage_fill_rate: float = 1.0
    atempo_factor: float = 1.0
    effective_speed_factor: float = 1.0
    speed_method: str = "none"
    borrowed_early_ms: int = 0
    borrowed_push_ms: int = 0
    raw_cache_hit: bool = False


@dataclass(frozen=True)
class _GroupPlan:
    start_ms: int
    speed: float
    gap_ms: int
    natural_end_ms: int
    hard_end_ms: int
    borrowed_early_ms: int
    borrowed_push_ms: int
    effective_push_ms: int


@dataclass
class _DisplaySubCue:
    start_ms: int
    end_ms: int
    rel_s: int
    rel_e: int
    text: str
    start_prov: str
    end_prov: str


class DubbingPipeline:
    """Create a dubbed audio track, synced subtitle track, and optional muxed video."""

    def __init__(self, config: DubbingConfig):
        if not math.isfinite(config.max_speed) or config.max_speed < 1.0:
            raise ValueError("Dubbing hard speed limit must be finite and at least 1.0")
        if config.scheduler not in {"legacy", "global_qp"}:
            raise ValueError(f"Unsupported dubbing scheduler: {config.scheduler}")
        if (
            not math.isfinite(config.global_qp_min_rate)
            or config.global_qp_min_rate <= 0
            or config.global_qp_min_rate > config.max_speed
        ):
            raise ValueError(
                "global_qp_min_rate must be finite, positive, and no larger than max_speed"
            )
        if config.global_qp_soft_max_rate is not None:
            soft_rate = config.global_qp_soft_max_rate
            if (
                not math.isfinite(soft_rate)
                or soft_rate < 1.0
                or soft_rate < config.global_qp_min_rate
                or soft_rate > config.max_speed
            ):
                raise ValueError(
                    "global_qp_soft_max_rate must be finite, at least 1.0, "
                    "at least global_qp_min_rate, and no larger than max_speed"
                )
        if (
            not math.isfinite(config.global_qp_w_soft_speed)
            or config.global_qp_w_soft_speed < 0
        ):
            raise ValueError("global_qp_w_soft_speed must be finite and non-negative")
        if (
            not math.isfinite(config.global_qp_w_soft_speed_l1)
            or config.global_qp_w_soft_speed_l1 < 0
        ):
            raise ValueError(
                "global_qp_w_soft_speed_l1 must be finite and non-negative"
            )
        for name in (
            "global_qp_abs_soft_speed",
            "global_qp_abs_hard_speed",
        ):
            value = getattr(config, name)
            if value is not None and (
                not math.isfinite(value) or value < 1.0
            ):
                raise ValueError(
                    f"{name} must be finite and at least 1.0 when set"
                )
        if (
            config.global_qp_abs_soft_speed is not None
            and config.global_qp_abs_hard_speed is not None
            and config.global_qp_abs_soft_speed > config.global_qp_abs_hard_speed
        ):
            raise ValueError(
                "global_qp_abs_soft_speed must not exceed global_qp_abs_hard_speed"
            )
        for name in (
            "global_qp_soft_max_cps",
            "global_qp_hard_max_cps",
        ):
            value = getattr(config, name)
            if value is not None and (
                not math.isfinite(value) or value <= 0
            ):
                raise ValueError(
                    f"{name} must be finite and positive when set"
                )
        if (
            config.global_qp_soft_max_cps is not None
            and config.global_qp_hard_max_cps is not None
            and config.global_qp_soft_max_cps > config.global_qp_hard_max_cps
        ):
            raise ValueError(
                "global_qp_soft_max_cps must not exceed global_qp_hard_max_cps"
            )
        if (
            not math.isfinite(config.global_qp_smooth_pause_decay_ms)
            or config.global_qp_smooth_pause_decay_ms < 0
        ):
            raise ValueError(
                "global_qp_smooth_pause_decay_ms must be finite and non-negative"
            )
        if (
            not math.isfinite(config.global_qp_native_deadzone)
            or config.global_qp_native_deadzone < 0
            or config.global_qp_native_deadzone >= 1.0
        ):
            raise ValueError("global_qp_native_deadzone must be in [0, 1)")
        if (
            not math.isfinite(config.global_qp_w_continuation_gap)
            or config.global_qp_w_continuation_gap < 0
        ):
            raise ValueError(
                "global_qp_w_continuation_gap must be finite and non-negative"
            )
        if (
            not math.isfinite(config.global_qp_continuation_start_weight)
            or config.global_qp_continuation_start_weight < 0
        ):
            raise ValueError(
                "global_qp_continuation_start_weight must be finite and non-negative"
            )
        if config.global_qp_continuation_gap_pad_ms < 0:
            raise ValueError(
                "global_qp_continuation_gap_pad_ms must be non-negative"
            )
        if config.pilot_sample_size < 1:
            raise ValueError("pilot_sample_size must be at least 1")
        if (
            not math.isfinite(config.pilot_target_occupancy)
            or config.pilot_target_occupancy <= 0
        ):
            raise ValueError("pilot_target_occupancy must be finite and positive")
        if not math.isfinite(config.pilot_min_speed) or config.pilot_min_speed <= 0:
            raise ValueError("pilot_min_speed must be finite and positive")
        if (
            not math.isfinite(config.pilot_max_speed)
            or config.pilot_max_speed < config.pilot_min_speed
        ):
            raise ValueError("pilot_max_speed must be finite and at least pilot_min_speed")
        if config.pause_silence_break_ms <= 0:
            raise ValueError("pause_silence_break_ms must be positive")
        self.config = config
        speech_config = SpeechProviderConfig(
            provider=config.provider,
            api_key=config.api_key,
            base_url=config.base_url,
            model=config.model,
            default_voice=config.voice,
            response_format=self._provider_response_format(config),
            sample_rate=config.sample_rate,
            speed=config.speed,
            gain=config.gain,
            timeout=config.timeout,
            style_prompt=config.style_prompt,
        )
        self.synthesizer = create_speech_synthesizer(speech_config)
        self._clone_digest_cache: dict[str, str] = {}

    def run(
        self,
        subtitle_path: str,
        output_audio_path: str,
        *,
        video_path: Optional[str] = None,
        output_video_path: Optional[str] = None,
        text_track: str = "auto",
        work_dir: Optional[str] = None,
        callback: Optional[ProgressCallback] = None,
    ) -> DubbingResult:
        cb = callback or (lambda _progress, _message: None)
        out_audio = Path(output_audio_path)
        work = Path(work_dir) if work_dir else out_audio.parent / f"{out_audio.stem}_parts"
        work.mkdir(parents=True, exist_ok=True)

        cb(2, "loading subtitles")
        segments = load_dubbing_segments(subtitle_path, text_track=text_track)
        if not segments:
            raise ValueError("No subtitle lines found for dubbing")
        self._apply_speakers(segments)

        cb(8, "rewriting long lines")
        rewrite_segments_if_needed(segments, self.config)

        speech_mask: Optional[np.ndarray] = None
        pause_aware_stats: dict[str, Any] = {}
        pause_gap_ms: Optional[int] = None
        if self.config.pause_aware_grouping:
            cb(8, "refining pause-aware source timing")
            speech_mask, pause_aware_stats = self._prepare_pause_aware_segments(
                segments, video_path
            )
            if speech_mask is not None:
                pause_gap_ms = compute_adaptive_pause_gap_ms(segments)
                pause_aware_stats["adaptive_pause_gap_ms"] = pause_gap_ms
        groups, silence_barrier_breaks = self._build_phrase_groups_with_stats(
            segments,
            speech_mask=speech_mask,
            pause_gap_ms=pause_gap_ms,
        )
        if pause_aware_stats:
            pause_aware_stats["silence_barrier_breaks"] = silence_barrier_breaks
        total_groups = len(groups)
        workers = max(1, min(self.config.tts_workers, len(segments)))
        effective_base_speed = float(self.config.speed)
        pilot_stats: dict[str, Any] = {}
        if self.config.scheduler == "global_qp":
            cb(9, "calibrating pilot voice speed")
            effective_base_speed, pilot_stats = self._run_pilot_calibration(groups, work)

        completed = 0
        with ThreadPoolExecutor(max_workers=workers) as executor:
            base_speed_arg = effective_base_speed if self.config.scheduler == "global_qp" else None
            future_to_pos = {
                executor.submit(
                    self._synthesize_and_trim_group, grp, work, speed=base_speed_arg
                ): pos
                for pos, grp in enumerate(groups)
            }
            ordered_groups: list[_PhraseGroup | None] = [None] * total_groups
            for future in as_completed(future_to_pos):
                pos = future_to_pos[future]
                ordered_groups[pos] = future.result()
                completed += 1
                cb(
                    10 + int(completed / total_groups * 70),
                    f"synthesizing {completed}/{total_groups}",
                )

        groups = [grp for grp in ordered_groups if grp is not None]

        base_cache_hits = sum(1 for grp in groups if grp.raw_cache_hit)
        base_synthesis_requests = len(groups) - base_cache_hits
        for grp in groups:
            grp.initial_trimmed_duration_ms = grp.trimmed_duration_ms
        native_stats: dict[str, Any] = {}
        global_stats: dict[str, Any] = {}
        if self.config.scheduler == "global_qp":
            cb(81, "global scheduling and native resynthesis")
            warnings, global_stats = self._run_global_qp(
                groups,
                work,
                effective_base_speed,
                base_synthesis_requests=base_synthesis_requests,
                base_cache_hits=base_cache_hits,
                pilot_stats=pilot_stats,
            )
        else:
            cb(81, "native-rate resynthesis")
            native_stats = self._apply_native_rate_resynthesis(groups, work)

            cb(82, "scheduling and fitting phrase groups")
            warnings = self._schedule_and_fit_groups(groups, work)

        timeline_items = [(grp.fitted_path, grp.actual_start_ms) for grp in groups]
        duration_ms = max(
            max(seg.end_ms for seg in segments),
            max(grp.actual_end_ms for grp in groups),
        )

        cb(88, "assembling audio")
        production_mix = bool(video_path) and (self.config.audio_mix_preset is not None or self.config.audio_mode == "duck")
        create_timeline_audio(
            timeline_items,
            str(out_audio),
            duration_ms,
            volume=1.0 if production_mix else self.config.dubbed_audio_volume,
        )

        synced_srt_path = out_audio.with_suffix(".srt")
        display_cues, display_timing_sources = self._build_display_cues_with_provenance(groups)
        self._write_synced_srt(display_cues, synced_srt_path)

        out_video: Optional[Path] = None
        if video_path:
            if not output_video_path:
                base = Path(video_path)
                output_video_path = str(base.with_stem(base.stem + "_dubbed"))
            cb(94, "muxing video")
            mux_dubbed_audio(
                video_path,
                str(out_audio),
                output_video_path,
                mix_original_audio=self.config.mix_original_audio,
                original_audio_volume=self.config.audio_mix_original_volume if production_mix else self.config.original_audio_volume,
                dubbed_audio_volume=self.config.audio_mix_dubbed_volume if production_mix else 1.0,
                audio_mode=self.config.audio_mode,
                audio_mix_preset=self.config.audio_mix_preset,
            )
            out_video = Path(output_video_path)

        self._write_report(
            out_audio.with_suffix(".dubbing.json"),
            segments,
            groups,
            warnings,
            display_cue_count=len(display_cues),
            display_timing_sources=display_timing_sources,
            native_stats=native_stats,
            effective_base_speed=effective_base_speed,
            pilot_stats=pilot_stats,
            global_stats=global_stats,
            pause_aware_stats=pause_aware_stats,
        )
        cb(100, "completed")
        return DubbingResult(
            audio_path=out_audio,
            video_path=out_video,
            segments=segments,
            duration_ms=duration_ms,
            warnings=warnings,
            subtitle_path=synced_srt_path,
        )

    def _apply_speakers(self, segments: list[DubbingSegment]) -> None:
        default_profile = self.config.speaker_profiles.get("default")
        for segment in segments:
            profile = self.config.speaker_profiles.get(segment.speaker) or default_profile
            if profile:
                self._apply_profile(segment, profile)
            if not segment.voice:
                segment.voice = self.config.voice or None
            if not segment.style_prompt:
                segment.style_prompt = self.config.style_prompt or None

    @staticmethod
    def _apply_profile(segment: DubbingSegment, profile: SpeakerProfile) -> None:
        if profile.voice:
            segment.voice = profile.voice
        if profile.clone_audio_path:
            segment.clone_audio_path = profile.clone_audio_path
        if profile.clone_audio_text:
            segment.clone_audio_text = profile.clone_audio_text
        if profile.style_prompt:
            segment.style_prompt = profile.style_prompt

    @staticmethod
    def _same_voice_identity(a: DubbingSegment, b: DubbingSegment) -> bool:
        return (
            a.speaker == b.speaker
            and a.voice == b.voice
            and a.style_prompt == b.style_prompt
            and a.clone_audio_path == b.clone_audio_path
            and a.clone_audio_text == b.clone_audio_text
        )

    def _prepare_pause_aware_segments(
        self,
        segments: list[DubbingSegment],
        video_path: Optional[str],
    ) -> tuple[Optional[np.ndarray], dict[str, Any]]:
        media_path = (self.config.source_audio_path or "").strip() or (video_path or "")
        stats: dict[str, Any] = {
            "enabled": True,
            "method": "none",
            "source_media": media_path or None,
            "vad_model_path": self.config.pause_vad_model_path or None,
        }
        if not media_path:
            stats["skipped_reason"] = "no_source_audio_or_video"
            return None, stats
        if not Path(media_path).exists():
            stats["skipped_reason"] = "source_media_not_found"
            return None, stats
        attempted_method = resolve_vad_method(self.config.pause_vad_model_path or None)
        try:
            speech_mask, frame_ms = extract_source_speech_mask(
                media_path,
                vad_model_path=self.config.pause_vad_model_path or None,
                threshold=0.5,
                frame_ms=32.0,
            )
        except Exception as exc:
            stats["attempted_method"] = attempted_method
            stats["skipped_reason"] = f"speech_mask_extraction_failed: {exc}"
            return None, stats
        refine_stats = refine_segments_with_speech_mask(
            segments,
            speech_mask,
            frame_ms=frame_ms,
            method=attempted_method,
        )
        stats.update(
            {
                "method": refine_stats.method,
                "frame_ms": round(float(frame_ms), 3),
                "refine_stats": asdict(refine_stats),
                "segments_total": refine_stats.segments_total,
                "segments_trimmed_end": refine_stats.segments_trimmed_end,
                "segments_trimmed_start": refine_stats.segments_trimmed_start,
                "reclaimed_trailing_ms": refine_stats.reclaimed_trailing_ms,
                "reclaimed_leading_ms": refine_stats.reclaimed_leading_ms,
                "reclaimed_trailing_s": round(refine_stats.reclaimed_trailing_ms / 1000.0, 3),
                "reclaimed_leading_s": round(refine_stats.reclaimed_leading_ms / 1000.0, 3),
            }
        )
        return speech_mask, stats

    def _build_phrase_groups(
        self,
        segments: list[DubbingSegment],
        *,
        speech_mask: Optional[np.ndarray] = None,
        pause_gap_ms: Optional[int] = None,
    ) -> list[_PhraseGroup]:
        groups, _breaks = self._build_phrase_groups_with_stats(
            segments,
            speech_mask=speech_mask,
            pause_gap_ms=pause_gap_ms,
        )
        return groups

    def _build_phrase_groups_with_stats(
        self,
        segments: list[DubbingSegment],
        *,
        speech_mask: Optional[np.ndarray] = None,
        pause_gap_ms: Optional[int] = None,
    ) -> tuple[list[_PhraseGroup], int]:
        if not self.config.merge_phrases or len(segments) <= 1:
            return [
                self._finalize_group(gid, [seg]) for gid, seg in enumerate(segments, 1)
            ], 0

        max_dur = max(1500, self.config.max_group_duration_ms)
        continuation_span = max(max_dur, min(12000, max_dur * 2))
        pause_aware_active = bool(
            self.config.pause_aware_grouping and speech_mask is not None
        )
        if pause_aware_active:
            gap_threshold = (
                int(pause_gap_ms)
                if pause_gap_ms is not None
                else compute_adaptive_pause_gap_ms(segments)
            )
        else:
            gap_threshold = 350
        barrier_boundaries: set[tuple[int, int]] = set()

        def acoustic_barrier(left: DubbingSegment, right: DubbingSegment) -> bool:
            if not pause_aware_active or speech_mask is None:
                return False
            blocked = has_acoustic_silence_barrier(
                speech_mask,
                int(left.end_ms),
                int(right.start_ms),
                frame_ms=32.0,
                min_silence_ms=self.config.pause_silence_break_ms,
            )
            if blocked:
                barrier_boundaries.add((id(left), id(right)))
            return blocked

        # Split into hard-bounded sentence/pause spans first
        hard_spans: list[list[DubbingSegment]] = []
        cur_span: list[DubbingSegment] = []
        for idx, seg in enumerate(segments):
            cur_span.append(seg)
            if idx == len(segments) - 1:
                hard_spans.append(cur_span)
                break
            nxt = segments[idx + 1]
            gap = nxt.start_ms - seg.end_ms
            if (
                not self._same_voice_identity(seg, nxt)
                or gap >= gap_threshold
                or acoustic_barrier(seg, nxt)
                or _source_sentence_ends(seg)
            ):
                hard_spans.append(cur_span)
                cur_span = []

        raw_groups: list[list[DubbingSegment]] = []
        dp_mask = speech_mask if pause_aware_active else None
        for span in hard_spans:
            if any(s.source_text for s in span):
                raw_groups.extend(
                    _partition_long_sentence_span(
                        span,
                        max_span_ms=continuation_span,
                        max_units=70.0,
                        speech_mask=dp_mask,
                        frame_ms=32.0,
                    )
                )
                continue

            # Target-only subtitle span without source_text: preserve two-level clause grouping
            clause_runs: list[list[DubbingSegment]] = []
            cur_run: list[DubbingSegment] = []
            for idx, seg in enumerate(span):
                cur_run.append(seg)
                if idx == len(span) - 1:
                    clause_runs.append(cur_run)
                    break
                nxt = span[idx + 1]
                run_span = nxt.end_ms - cur_run[0].start_ms
                if (
                    _ends_with_clause_punct(seg.text_for_tts)
                    or ending_punctuation(seg.text_for_tts) in {"?", "!", "？", "！"}
                    or run_span > 7500
                    or sum(_spoken_units(s.text_for_tts) for s in cur_run + [nxt]) > 70
                ):
                    clause_runs.append(cur_run)
                    cur_run = []

            cur_grp: list[DubbingSegment] = []
            for run in clause_runs:
                if not cur_grp:
                    cur_grp = list(run)
                    continue
                combined_span = run[-1].end_ms - cur_grp[0].start_ms
                combined_units = sum(_spoken_units(x.text_for_tts) for x in cur_grp) + sum(
                    _spoken_units(x.text_for_tts) for x in run
                )
                run_dur = run[-1].end_ms - run[0].start_ms
                is_short_closer = (
                    _ends_with_sentence_punct(run[-1].text_for_tts)
                    and run_dur <= 1200
                )
                allowed_span = max_dur + 800 if is_short_closer else max_dur
                allowed_units = 40.0 if is_short_closer else 35.0
                if combined_span > allowed_span or combined_units > allowed_units:
                    raw_groups.append(cur_grp)
                    cur_grp = list(run)
                else:
                    cur_grp.extend(run)
            if cur_grp:
                raw_groups.append(cur_grp)

        return (
            [
                self._finalize_group(gid, grp_segs)
                for gid, grp_segs in enumerate(raw_groups, 1)
            ],
            len(barrier_boundaries),
        )

    @staticmethod
    def _finalize_group(gid: int, grp_segs: list[DubbingSegment]) -> _PhraseGroup:
        char_spans: list[tuple[int, int]] = []
        cur_text = ""
        for idx_in_g, seg in enumerate(grp_segs):
            piece = seg.text_for_tts.strip()
            if seg.source_text and not _source_sentence_ends(seg) and piece.endswith("。"):
                piece = piece[:-1]
            if idx_in_g == 0:
                cur_text = piece
                char_spans.append((0, len(cur_text)))
            else:
                prev_seg = grp_segs[idx_in_g - 1]
                cur_text = _join_spoken_clauses(
                    cur_text, piece, prev_seg.source_text or prev_seg.text_for_tts
                )
                char_spans.append((len(cur_text) - len(piece), len(cur_text)))

        if not _ends_with_punc(cur_text) and _source_sentence_ends(grp_segs[-1]):
            punctuation = ending_punctuation(grp_segs[-1].source_text or grp_segs[-1].text_for_tts)
            if re.search(r"[\u4e00-\u9fff]", cur_text):
                punctuation = {".": "。", "?": "？", "!": "！"}.get(punctuation, punctuation)
            core = _strip_trailing_closers(cur_text)
            cur_text = core + punctuation + cur_text[len(core) :]

        return _PhraseGroup(
            group_id=gid,
            segments=grp_segs,
            tts_text=cur_text,
            char_spans=char_spans,
            start_ms=grp_segs[0].start_ms,
            end_ms=grp_segs[-1].end_ms,
        )

    def _synthesize_and_trim_group(
        self, group: _PhraseGroup, work: Path, *, speed: Optional[float] = None,
    ) -> _PhraseGroup:
        rep_seg = group.segments[0]
        cache_hash = self._raw_cache_key(group.tts_text, rep_seg, speed=speed)
        ext = self._provider_extension()
        raw_path = work / f"raw_{cache_hash}.{ext}"
        words_path = work / f"raw_{cache_hash}.words.json"

        reusable_raw = False
        if self.config.use_cache and self._valid_decodable_audio(raw_path):
            reusable_raw = True
            group.raw_path = str(raw_path)
            if words_path.exists():
                try:
                    loaded_words = json.loads(words_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_words, list):
                        group.word_boundaries = loaded_words
                except Exception:
                    group.word_boundaries = []

        group.raw_cache_hit = reusable_raw
        if not reusable_raw:
            synth_res = self._synthesize_once_with_error_recovery(group.tts_text, rep_seg, raw_path, speed=speed)
            group.raw_path = synth_res.output_path
            group.word_boundaries = list(synth_res.word_boundaries or [])
            if group.word_boundaries:
                words_path.write_text(
                    json.dumps(group.word_boundaries, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

        group.raw_duration_ms = get_audio_duration_ms(group.raw_path)

        if self.config.trim_silence:
            trim_path = work / f"trim_{cache_hash}.wav"
            trim_meta = trim_speech_padding(group.raw_path, str(trim_path))
            group.trimmed_path = str(trim_path)
            group.trim_start_ms = int(trim_meta["trim_start_ms"])
            group.trimmed_duration_ms = int(trim_meta["trimmed_ms"])
        else:
            group.trimmed_path = group.raw_path
            group.trim_start_ms = 0
            group.trimmed_duration_ms = group.raw_duration_ms

        return group

    def _synthesize_once_with_error_recovery(
        self, text: str, rep_seg: DubbingSegment, raw_path: Path, *, speed: Optional[float] = None,
    ):
        """Synthesize raw audio without duration-based re-requests; retry once only on transport/empty errors."""
        last_exc: Exception | None = None
        attempts = 2 if speed is None else 1
        for attempt in range(attempts):
            try:
                raw_path.unlink(missing_ok=True)
                result = self.synthesizer.synthesize(
                    SynthesisRequest(
                        text=text,
                        output_path=str(raw_path),
                        voice=rep_seg.voice,
                        style_prompt=rep_seg.style_prompt,
                        clone_audio_path=rep_seg.clone_audio_path,
                        clone_audio_text=rep_seg.clone_audio_text,
                        speed=speed,
                    )
                )
                out_file = Path(result.output_path)
                if not self._valid_decodable_audio(out_file):
                    raise ValueError(f"Synthesized audio is empty or undecodable: {out_file}")
                return result
            except Exception as exc:
                last_exc = exc
                if attempt == attempts - 1:
                    raise
        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _estimate_lookahead_slack_ms(
        groups: list[_PhraseGroup], idx: int, nominal_timeline_end: int,
        breath_gap_ms: int, tight_gap_ms: int, window: int = 3,
    ) -> int:
        slack = 0.0
        for j in range(idx + 1, min(len(groups), idx + window + 1)):
            following = groups[j]
            slack += max(0, following.start_ms - groups[j - 1].end_ms - tight_gap_ms)
            slack += 0.85 * max(
                0, following.end_ms - following.start_ms - following.trimmed_duration_ms - tight_gap_ms,
            )
            if j == len(groups) - 1:
                slack += max(0, nominal_timeline_end - following.end_ms)
        return int(slack)

    def _group_gap_ms(self, groups: list[_PhraseGroup], i: int) -> int:
        if i == len(groups) - 1:
            return 0
        grp, following = groups[i], groups[i + 1]
        breath_gap_ms = max(25, self.config.min_inter_group_gap_ms)
        tight_gap_ms = min(65, breath_gap_ms)
        source_pause = max(0, following.start_ms - grp.end_ms)
        if (
            grp.segments[-1].source_text
            and not _source_sentence_ends(grp.segments[-1])
            and self._same_voice_identity(grp.segments[-1], following.segments[0])
            and source_pause < 350
        ):
            return 25
        return breath_gap_ms if source_pause >= breath_gap_ms else tight_gap_ms

    def _compute_group_plan(
        self, groups: list[_PhraseGroup], i: int, actual_cursor: int, nominal_timeline_end: int,
        remaining_tail_ms: int = 0,
    ) -> _GroupPlan:
        grp = groups[i]
        last = i == len(groups) - 1
        nom_s, nom_e = grp.start_ms, grp.end_ms
        nom_dur = max(0, nom_e - nom_s)
        max_early = max(0, max(min(180, self.config.max_shift_ms), self.config.max_early_borrow_ms))
        earliest_s = max(actual_cursor, max(0, nom_s - max_early))
        placed_s = max(actual_cursor, nom_s)
        borrow_early = 0
        if grp.trimmed_duration_ms > nom_dur and earliest_s < nom_s:
            borrow_early = min(nom_s - earliest_s, grp.trimmed_duration_ms - nom_dur)
            placed_s = nom_s - borrow_early

        next_nom_s = groups[i + 1].start_ms if not last else nominal_timeline_end
        breath_gap_ms = max(25, self.config.min_inter_group_gap_ms)
        tight_gap_ms = min(65, breath_gap_ms)
        req_gap = self._group_gap_ms(groups, i)

        base_push = max(0, self.config.max_shift_ms)
        max_push = max(base_push, self.config.max_lookahead_push_ms)
        slack = self._estimate_lookahead_slack_ms(groups, i, nominal_timeline_end, breath_gap_ms, tight_gap_ms)
        effective_push = min(max_push, max(base_push, slack))
        natural_end = nominal_timeline_end if last else max(placed_s + 100, next_nom_s - req_gap)
        hard_ceil = nominal_timeline_end if last else min(
            nominal_timeline_end - 80,
            max(natural_end, nom_e + effective_push - req_gap),
            groups[i + 1].end_ms - req_gap - 120,
        )
        if not last and remaining_tail_ms:
            hard_ceil = min(hard_ceil, nominal_timeline_end - req_gap - remaining_tail_ms)
        # The next-group reservation must also bound the natural allowance under pressure.
        natural_end = min(natural_end, hard_ceil)
        avail_natural = max(1, natural_end - placed_s)
        avail_push = max(1, hard_ceil - placed_s)
        factor = 1.0
        if self.config.fit_mode == "tempo" and nom_dur > 0:
            prior_speed = 1.0
            if grp.native_speed_factor > 1.0:
                if grp.initial_trimmed_duration_ms > 0 and grp.trimmed_duration_ms > 0:
                    prior_speed = max(1.0, grp.initial_trimmed_duration_ms / grp.trimmed_duration_ms)
                else:
                    prior_speed = grp.native_speed_factor
            remaining_max_speed = max(1.0, self.config.max_speed / prior_speed)
            remaining_comfort_cap = max(1.0, min(1.22, self.config.max_speed) / prior_speed)
            if grp.trimmed_duration_ms > avail_natural:
                req_natural = grp.trimmed_duration_ms / avail_natural
                factor = req_natural if req_natural <= remaining_comfort_cap else min(
                    remaining_max_speed, max(remaining_comfort_cap, grp.trimmed_duration_ms / avail_push),
                )
        borrow_push = max(0, int(round(placed_s + grp.trimmed_duration_ms / max(1.0, factor) - natural_end)))
        return _GroupPlan(int(placed_s), factor, req_gap, natural_end, hard_ceil, int(borrow_early), borrow_push, effective_push)

    def _synthesize_and_trim_group_at_speed(
        self, group: _PhraseGroup, work: Path, request_speed: float,
    ) -> _PhraseGroup:
        replacement = replace(group, word_boundaries=[])
        return self._synthesize_and_trim_group(replacement, work, speed=request_speed)

    def _apply_native_rate_resynthesis(self, groups: list[_PhraseGroup], work: Path) -> dict[str, Any]:
        if (
            not groups or not self.config.native_rate_resynthesis or self.config.fit_mode != "tempo"
            or not getattr(self.synthesizer, "supports_request_speed", False)
        ):
            return {}
        started = time.perf_counter()
        cursor = 0
        timeline_end = max(g.end_ms for g in groups)
        candidates: list[tuple[int, float, float]] = []
        # A tighter cap must not disable native synthesis at that cap.
        native_threshold = min(self.config.native_rate_min_speed, self.config.max_speed)
        for i, grp in enumerate(groups):
            plan = self._compute_group_plan(groups, i, cursor, timeline_end)
            cursor = plan.start_ms + int(round(grp.trimmed_duration_ms / max(1.0, plan.speed))) + plan.gap_ms
            if plan.speed >= native_threshold:
                target = min(self.config.native_rate_max_speed, self.config.max_speed, plan.speed)
                if target > 1.0:
                    candidates.append((i, target, round(self.config.speed * target, 3)))
        stats: dict[str, Any] = {
            "candidates": len(candidates), "accepted": 0, "fallback_to_atempo": 0,
            "synthesis_requests": 0, "cache_hits": 0,
            "dry_run_ms": round((time.perf_counter() - started) * 1000, 3), "groups": [],
        }
        locks = {
            self._raw_cache_key(groups[i].tts_text, groups[i].segments[0], speed): threading.Lock()
            for i, _target, speed in candidates
        }

        def synthesize(i: int, speed: float) -> _PhraseGroup:
            grp = groups[i]
            key = self._raw_cache_key(grp.tts_text, grp.segments[0], speed)
            with locks[key]:
                return self._synthesize_and_trim_group_at_speed(grp, work, speed)

        with ThreadPoolExecutor(max_workers=max(1, self.config.tts_workers)) as executor:
            futures = {
                executor.submit(synthesize, i, speed): (i, target, speed)
                for i, target, speed in candidates
            }
            for future in as_completed(futures):
                i, target, speed = futures[future]
                original = groups[i]
                detail: dict[str, Any] = {"group_id": original.group_id, "request_speed": speed, "target_mult": round(target, 4)}
                try:
                    replacement = future.result()
                    stats["cache_hits" if replacement.raw_cache_hit else "synthesis_requests"] += 1
                    detail["raw_cache_hit"] = replacement.raw_cache_hit
                    if not 0 < replacement.trimmed_duration_ms < original.initial_trimmed_duration_ms * 0.97:
                        raise ValueError("native audio did not shorten by more than 3 percent")
                    if replacement.trimmed_duration_ms < _minimum_fitted_duration_ms(original.initial_trimmed_duration_ms, self.config.max_speed):
                        raise ValueError("native audio exceeds the measured hard speed limit")
                    replacement.native_speed_factor = round(target, 4)
                    groups[i] = replacement
                    stats["accepted"] += 1
                    detail["accepted"] = True
                    detail["trimmed_duration_ms"] = replacement.trimmed_duration_ms
                except Exception as exc:
                    if "raw_cache_hit" not in detail:
                        stats["synthesis_requests"] += 1
                    stats["fallback_to_atempo"] += 1
                    detail.update({"accepted": False, "reason": str(exc)})
                stats["groups"].append(detail)
        stats["groups"].sort(key=lambda item: item["group_id"])
        stats["wall_seconds"] = round(time.perf_counter() - started, 4)
        return stats

    def _synthesize_at_speeds(
        self,
        groups: list[_PhraseGroup],
        work: Path,
        candidates: list[tuple[int, float]],
    ) -> list[tuple[int, float, Optional[_PhraseGroup], Optional[Exception]]]:
        if not candidates:
            return []
        locks: dict[str, threading.Lock] = {}
        for index, speed in candidates:
            grp = groups[index]
            key = self._raw_cache_key(grp.tts_text, grp.segments[0], speed=speed)
            locks.setdefault(key, threading.Lock())

        def synthesize(index: int, speed: float) -> _PhraseGroup:
            grp = groups[index]
            key = self._raw_cache_key(grp.tts_text, grp.segments[0], speed=speed)
            with locks[key]:
                return self._synthesize_and_trim_group_at_speed(grp, work, speed)

        results: dict[
            tuple[int, float], tuple[Optional[_PhraseGroup], Optional[Exception]]
        ] = {}
        max_workers = max(1, min(self.config.tts_workers, len(candidates)))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_item = {
                executor.submit(synthesize, index, speed): (index, speed)
                for index, speed in candidates
            }
            for future in as_completed(future_to_item):
                item = future_to_item[future]
                try:
                    results[item] = (future.result(), None)
                except Exception as exc:
                    results[item] = (None, exc)
        return [
            (index, speed, results[(index, speed)][0], results[(index, speed)][1])
            for index, speed in candidates
        ]

    def _run_pilot_calibration(
        self, groups: list[_PhraseGroup], work: Path
    ) -> tuple[float, dict[str, Any]]:
        started = time.perf_counter()
        base_speed = float(self.config.speed)
        params = PilotCalibrationParams(
            sample_size=self.config.pilot_sample_size,
            probe_speed=1.0,
            target_occupancy=self.config.pilot_target_occupancy,
            min_base_speed=self.config.pilot_min_speed,
            max_base_speed=self.config.pilot_max_speed,
            speed_step=0.01,
        )
        stats: dict[str, Any] = {
            "enabled": bool(self.config.pilot_speed_calibration),
            "supported": bool(getattr(self.synthesizer, "supports_request_speed", False)),
            "base_speed": base_speed,
            "probe_speed": params.probe_speed,
            "estimator": params.estimator,
            "candidates": 0,
            "synthesis_requests": 0,
            "cache_hits": 0,
            "failed_samples": 0,
            "wall_seconds": 0.0,
            "params": asdict(params),
        }

        def finish(speed: float, reason: Optional[str] = None) -> tuple[float, dict[str, Any]]:
            if reason is not None:
                stats["skipped_reason"] = reason
            stats["wall_seconds"] = round(time.perf_counter() - started, 4)
            stats["calibrated_speed"] = speed
            stats["calibrated_base_speed"] = speed
            return speed, stats

        if not self.config.pilot_speed_calibration:
            return finish(base_speed, "disabled")
        if not stats["supported"]:
            return finish(base_speed, "provider_does_not_support_request_speed")
        if not groups:
            return finish(base_speed, "no_groups")

        gaps = [self._group_gap_ms(groups, index) for index in range(len(groups))]
        windows: list[int] = []
        for index, grp in enumerate(groups):
            if index + 1 < len(groups):
                available_end = min(
                    grp.end_ms,
                    groups[index + 1].start_ms - gaps[index],
                )
                windows.append(max(0, int(available_end - grp.start_ms)))
            else:
                windows.append(max(0, int(grp.end_ms - grp.start_ms)))
        units = [_spoken_units(grp.tts_text) for grp in groups]
        selected = select_pilot_indices(
            windows,
            units,
            params.sample_size,
            params.min_window_ms,
            params.min_spoken_units,
        )
        stats["selected_indices"] = selected
        stats["selected_group_ids"] = [groups[index].group_id for index in selected]
        stats["candidates"] = len(selected)
        if not selected:
            return finish(base_speed, "no_eligible_samples")

        candidates = [(index, params.probe_speed) for index in selected]
        raw_results = self._synthesize_at_speeds(groups, work, candidates)
        durations: list[int] = []
        sample_windows: list[int] = []
        samples: list[dict[str, Any]] = []
        failures = 0
        cache_hits = 0
        requests = 0
        for index, speed, replacement, error in raw_results:
            entry: dict[str, Any] = {
                "group_id": groups[index].group_id,
                "source_window_ms": windows[index],
                "request_speed": speed,
            }
            if error is not None or replacement is None:
                failures += 1
                requests += 1
                entry.update({"ok": False, "error": str(error)})
                samples.append(entry)
                continue
            if replacement.raw_cache_hit:
                cache_hits += 1
            else:
                requests += 1
            durations.append(int(replacement.trimmed_duration_ms))
            sample_windows.append(windows[index])
            entry.update(
                {
                    "ok": True,
                    "trimmed_duration_ms": int(replacement.trimmed_duration_ms),
                    "raw_cache_hit": bool(replacement.raw_cache_hit),
                }
            )
            samples.append(entry)

        stats.update(
            {
                "samples": samples,
                "accepted_samples": len(durations),
                "failed_samples": failures,
                "synthesis_requests": requests,
                "cache_hits": cache_hits,
            }
        )
        if not durations:
            return finish(base_speed, "all_pilot_samples_failed")
        try:
            calibration = compute_calibrated_speed(durations, sample_windows, params)
        except ValueError as exc:
            stats["error"] = str(exc)
            return finish(base_speed, "calibration_failed")
        stats.update(
            {
                "calibrated_speed": calibration.calibrated_speed,
                "calibrated_base_speed": calibration.calibrated_speed,
                "raw_speed": calibration.raw_speed,
                "median_occupancy": calibration.median_occupancy,
                "trimmed_total_occupancy": calibration.trimmed_total_occupancy,
                "estimator": calibration.estimator,
                "clamped": calibration.clamped,
                "sample_ratios": calibration.sample_ratios,
                "sample_count": calibration.sample_count,
            }
        )
        stats["wall_seconds"] = round(time.perf_counter() - started, 4)
        return calibration.calibrated_speed, stats

    @staticmethod
    def _solve_attempt_stats(
        result: GlobalScheduleResult, *, attempt: int, max_iter: int
    ) -> dict[str, Any]:
        return {
            "attempt": attempt,
            "max_iter": int(max_iter),
            "feasible": result.feasible,
            "iterations": result.iterations,
            "converged": result.converged,
            "termination_reason": result.termination_reason,
            "objective_value": result.objective_value,
            "max_constraint_violation_ms": result.max_constraint_violation_ms,
            "final_primal_residual": result.final_primal_residual,
            "final_dual_residual": result.final_dual_residual,
            "solve_ms": result.solve_ms,
        }

    @staticmethod
    def _solve_global_schedule_bounded(
        inputs: list[ScheduleGroupInput],
        params: GlobalScheduleParams,
    ) -> tuple[GlobalScheduleResult, list[dict[str, Any]], int, Optional[str]]:
        """One solve, plus a single 4x-budget retry only for feasible max_iter exhaustion.

        Returns ``(result, attempts, adopted_attempt, retry_rejected_reason)`` where
        ``result`` is the adopted solution and ``adopted_attempt`` is its 1-based
        attempt index.
        """
        first = solve_global_schedule(inputs, params)
        attempts = [
            DubbingPipeline._solve_attempt_stats(
                first, attempt=1, max_iter=params.max_iter
            )
        ]
        if not (
            first.feasible
            and first.termination_reason == "max_iter"
            and params.max_iter > 0
        ):
            return first, attempts, 1, None
        retry_params = replace(params, max_iter=params.max_iter * 4)
        retry = solve_global_schedule(inputs, retry_params)
        attempts.append(
            DubbingPipeline._solve_attempt_stats(
                retry, attempt=2, max_iter=retry_params.max_iter
            )
        )
        if retry.feasible and retry.max_constraint_violation_ms <= 0.0:
            return retry, attempts, 2, None
        rejected_reason = "infeasible" if not retry.feasible else "constraint_violation"
        return first, attempts, 1, rejected_reason

    @staticmethod
    def _unconverged_schedule_warning(
        label: str,
        result: GlobalScheduleResult,
        attempts: list[dict[str, Any]],
        adopted_attempt: Optional[int] = None,
        retry_rejected_reason: Optional[str] = None,
    ) -> Optional[str]:
        if len(attempts) < 2 or not result.feasible:
            return None
        if result.converged or result.termination_reason != "max_iter":
            return None
        if adopted_attempt is None:
            adopted_attempt = len(attempts)
        adopted = attempts[adopted_attempt - 1]
        if retry_rejected_reason is not None:
            rejection_detail = retry_rejected_reason
            if retry_rejected_reason == "constraint_violation":
                rejection_detail = (
                    f"{retry_rejected_reason} "
                    f"(max_constraint_violation_ms="
                    f"{attempts[-1]['max_constraint_violation_ms']})"
                )
            return (
                f"global_qp {label} did not converge in adopted attempt "
                f"{adopted_attempt}/{len(attempts)} "
                f"(max_iter={adopted['max_iter']}, iterations={result.iterations}, "
                f"final_primal_residual={result.final_primal_residual}, "
                f"final_dual_residual={result.final_dual_residual}); "
                f"retry attempt rejected ({rejection_detail}); "
                "keeping constraint-feasible schedule"
            )
        return (
            f"global_qp {label} did not converge after {len(attempts)} solve attempts "
            f"(adopted attempt {adopted_attempt}/{len(attempts)}, "
            f"max_iter={adopted['max_iter']}, "
            f"iterations={result.iterations}, "
            f"final_primal_residual={result.final_primal_residual}, "
            f"final_dual_residual={result.final_dual_residual}); "
            "keeping constraint-feasible schedule"
        )

    @staticmethod
    def _schedule_result_stats(
        result: GlobalScheduleResult,
        attempts: Optional[list[dict[str, Any]]] = None,
        adopted_attempt: Optional[int] = None,
        retry_rejected_reason: Optional[str] = None,
    ) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "feasible": result.feasible,
            "iterations": result.iterations,
            "solve_ms": result.solve_ms,
            "objective_value": result.objective_value,
            "max_constraint_violation_ms": result.max_constraint_violation_ms,
            "minimum_required_timeline_end_ms": result.minimum_required_timeline_end_ms,
            "timeline_end_ms": result.timeline_end_ms,
            "infeasible_reason": result.infeasible_reason,
            "converged": result.converged,
            "termination_reason": result.termination_reason,
            "final_primal_residual": result.final_primal_residual,
            "final_dual_residual": result.final_dual_residual,
        }
        if attempts is not None:
            if adopted_attempt is None:
                adopted_attempt = len(attempts) if attempts else None
            stats["solve_attempts"] = len(attempts)
            stats["adopted_attempt"] = adopted_attempt
            stats["retry_rejected_reason"] = retry_rejected_reason
            stats["max_iter"] = (
                attempts[adopted_attempt - 1]["max_iter"]
                if attempts and adopted_attempt is not None
                else None
            )
            stats["attempts"] = attempts
        return stats

    def _is_continuation_boundary(self, groups: list[_PhraseGroup], i: int) -> bool:
        if i < 0 or i >= len(groups) - 1:
            return False
        grp, following = groups[i], groups[i + 1]
        last_seg = grp.segments[-1]
        first_next = following.segments[0]
        if not last_seg.source_text or _source_sentence_ends(last_seg):
            return False
        if not self._same_voice_identity(last_seg, first_next):
            return False
        source_pause = max(0, following.start_ms - grp.end_ms)
        return source_pause < 1200

    def _continuation_schedule_metadata(
        self,
        groups: list[_PhraseGroup],
        gaps: list[int],
        soft_rates: Optional[list[Optional[float]]] = None,
    ) -> tuple[list[Optional[float]], list[float], list[Optional[int]], int]:
        count = len(groups)
        start_weights: list[Optional[float]] = [None] * count
        w_gap_after: list[float] = [0.0] * count
        max_natural_gaps: list[Optional[int]] = [None] * count
        continuation_count = 0
        w_cont_gap = float(self.config.global_qp_w_continuation_gap)
        w_cont_start = float(self.config.global_qp_continuation_start_weight)
        gap_pad = int(self.config.global_qp_continuation_gap_pad_ms)
        closure_budget_ms = max(0, int(self.config.max_lookahead_push_ms))
        for index in range(count - 1):
            if not self._is_continuation_boundary(groups, index):
                continue
            grp = groups[index]
            following = groups[index + 1]
            following_base = int(
                following.initial_trimmed_duration_ms
                or following.trimmed_duration_ms
            )
            following_span = max(1, int(following.end_ms) - int(following.start_ms))
            soft_cap = (
                soft_rates[index + 1]
                if soft_rates is not None and soft_rates[index + 1] is not None
                else self.config.global_qp_soft_max_rate
            )
            if soft_cap is None:
                soft_cap = self.config.max_speed
            needs_speed_relief = following_base > float(soft_cap) * following_span
            if not needs_speed_relief:
                # Moderate mid-sentence dead air can be reclaimed by pulling the
                # continuation earlier by a bounded amount. Large source gaps
                # stay anchored rather than introducing multi-second start skew.
                prev_base = int(
                    grp.initial_trimmed_duration_ms or grp.trimmed_duration_ms
                )
                estimated_gap = max(
                    0, int(following.start_ms) - (int(grp.start_ms) + prev_base)
                )
                source_pause = max(0, following.start_ms - grp.end_ms)
                natural_gap = max(gaps[index], source_pause + gap_pad)
                estimated_excess = max(0, estimated_gap - natural_gap)
                if not (0 < estimated_excess <= closure_budget_ms):
                    continue
            continuation_count += 1
            if w_cont_gap <= 0.0:
                continue
            start_weights[index + 1] = w_cont_start
            source_pause = max(0, following.start_ms - grp.end_ms)
            w_gap_after[index] = w_cont_gap
            max_natural_gaps[index] = max(gaps[index], source_pause + gap_pad)
        return start_weights, w_gap_after, max_natural_gaps, continuation_count

    def _solve_global_pass_a(
        self,
        groups: list[_PhraseGroup],
        gaps: list[int],
        timeline_end: int,
        *,
        hard_rates: list[float],
        soft_rates: list[Optional[float]],
        start_weights: Optional[list[Optional[float]]] = None,
        w_gap_after: Optional[list[float]] = None,
        max_natural_gaps: Optional[list[Optional[int]]] = None,
    ) -> tuple[GlobalScheduleResult, list[dict[str, Any]], int, Optional[str]]:
        inputs = [
            ScheduleGroupInput(
                group_id=grp.group_id,
                source_start_ms=grp.start_ms,
                source_end_ms=grp.end_ms,
                base_duration_ms=grp.initial_trimmed_duration_ms or grp.trimmed_duration_ms,
                min_gap_after_ms=gaps[index],
                min_rate=self.config.global_qp_min_rate,
                max_rate=hard_rates[index],
                soft_max_rate=soft_rates[index],
                start_weight=start_weights[index] if start_weights is not None else None,
                max_natural_gap_after_ms=(
                    max_natural_gaps[index] if max_natural_gaps is not None else None
                ),
                w_gap_after=w_gap_after[index] if w_gap_after is not None else 0.0,
            )
            for index, grp in enumerate(groups)
        ]
        params = GlobalScheduleParams(
            min_rate=self.config.global_qp_min_rate,
            max_rate=self.config.max_speed,
            soft_max_rate=self.config.global_qp_soft_max_rate,
            w_soft_speed=self.config.global_qp_w_soft_speed,
            w_soft_speed_l1=self.config.global_qp_w_soft_speed_l1,
            smooth_pause_decay_ms=self.config.global_qp_smooth_pause_decay_ms,
            timeline_end_ms=timeline_end,
            enforce_timeline_end=True,
        )
        return self._solve_global_schedule_bounded(inputs, params)

    def _run_global_qp(
        self,
        groups: list[_PhraseGroup],
        work: Path,
        effective_base_speed: float,
        *,
        base_synthesis_requests: int,
        base_cache_hits: int,
        pilot_stats: dict[str, Any],
    ) -> tuple[list[str], dict[str, Any]]:
        started = time.perf_counter()
        warnings: list[str] = []
        count = len(groups)
        if count == 0:
            pilot_requests = int(pilot_stats.get("synthesis_requests", 0))
            actual_uncached = base_synthesis_requests + pilot_requests
            return warnings, {
                "enabled": True,
                "pass_a": {},
                "soft_max_rate": self.config.global_qp_soft_max_rate,
                "hard_max_rate": self.config.max_speed,
                "w_soft_speed_l1": self.config.global_qp_w_soft_speed_l1,
                "smooth_pause_decay_ms": (
                    self.config.global_qp_smooth_pause_decay_ms
                ),
                "continuation_boundaries_count": 0,
                "perceptual_bounds_stats": {
                    "enabled": self.config.global_qp_soft_max_rate is not None,
                    "base_speed": effective_base_speed,
                    "hard_capped_by_abs_count": 0,
                    "hard_capped_by_cps_count": 0,
                    "soft_capped_by_abs_count": 0,
                    "soft_capped_by_cps_count": 0,
                    "perceptual_hard_cap_relaxed": False,
                    "max_fitted_cps": 0.0,
                    "p95_fitted_cps": 0.0,
                    "max_absolute_provider_speed": 0.0,
                },
                "perceptual_hard_cap_relaxed": False,
                "rate_gain_beta": 0.97,
                "rate_gain_beta_source": "prior",
                "native_only_count": 0,
                "native_plus_atempo_count": 0,
                "atempo_only_count": 0,
                "groups_above_soft_max_rate": {"count": 0, "groups": []},
                "overrun_review_items": [],
                "native_resynthesis": {},
                "pass_b": {},
                "native_slow_plus_atempo_count": 0,
                "base_synthesis_requests": base_synthesis_requests,
                "base_cache_hits": base_cache_hits,
                "pilot_requests": pilot_requests,
                "pilot_candidates": int(pilot_stats.get("candidates", 0)),
                "native_candidates": 0,
                "second_pass_tts_requests": 0,
                "logical_tts_requests": int(pilot_stats.get("candidates", 0)),
                "actual_uncached_http_requests": actual_uncached,
                "total_tts_requests": actual_uncached,
                "wall_seconds": round(time.perf_counter() - started, 4),
            }

        gaps = [self._group_gap_ms(groups, index) for index in range(count)]
        gaps[-1] = 0
        timeline_end = max(grp.end_ms for grp in groups)

        base_durations = [
            int(grp.initial_trimmed_duration_ms or grp.trimmed_duration_ms)
            for grp in groups
        ]
        spoken_units = [_spoken_units(grp.tts_text) for grp in groups]
        perceptual_bounds = compute_perceptual_rate_bounds(
            base_durations,
            spoken_units,
            gaps,
            timeline_end,
            base_speed=effective_base_speed,
            min_rate=self.config.global_qp_min_rate,
            max_speed=self.config.max_speed,
            soft_max_rate=self.config.global_qp_soft_max_rate,
            abs_soft_speed=self.config.global_qp_abs_soft_speed,
            abs_hard_speed=self.config.global_qp_abs_hard_speed,
            soft_max_cps=self.config.global_qp_soft_max_cps,
            hard_max_cps=self.config.global_qp_hard_max_cps,
        )
        hard_rates = perceptual_bounds.hard_rates
        soft_rates = perceptual_bounds.soft_rates
        perceptual_stats = dict(perceptual_bounds.stats)
        (
            start_weights,
            w_gap_after,
            max_natural_gaps,
            continuation_boundaries_count,
        ) = self._continuation_schedule_metadata(groups, gaps, soft_rates)

        (
            pass_a,
            pass_a_attempts,
            pass_a_adopted_attempt,
            pass_a_retry_rejected_reason,
        ) = self._solve_global_pass_a(
            groups,
            gaps,
            timeline_end,
            hard_rates=hard_rates,
            soft_rates=soft_rates,
            start_weights=start_weights,
            w_gap_after=w_gap_after,
            max_natural_gaps=max_natural_gaps,
        )
        if not pass_a.feasible:
            raise ValueError(f"global_qp Pass A infeasible: {pass_a.infeasible_reason}")
        pass_a_warning = self._unconverged_schedule_warning(
            "Pass A",
            pass_a,
            pass_a_attempts,
            pass_a_adopted_attempt,
            pass_a_retry_rejected_reason,
        )
        if pass_a_warning:
            warnings.append(pass_a_warning)

        for grp in groups:
            grp.native_speed_factor = 1.0
            grp.coverage_fill_rate = 1.0

        base_durations_by_id = {
            grp.group_id: int(
                grp.initial_trimmed_duration_ms or grp.trimmed_duration_ms
            )
            for grp in groups
        }
        pilot_samples = [
            sample
            for sample in (pilot_stats.get("samples") or [])
            if isinstance(sample, dict)
        ]
        probe_speed = float(pilot_stats.get("probe_speed", 1.0) or 1.0)
        rate_gain_beta, rate_gain_beta_source = estimate_provider_rate_gain_beta(
            pilot_samples,
            base_durations_by_id,
            base_speed=effective_base_speed,
            probe_speed=probe_speed,
        )

        native_started = time.perf_counter()
        supports_request_speed = bool(getattr(self.synthesizer, "supports_request_speed", False))
        native_enabled = bool(
            self.config.native_rate_resynthesis
            and self.config.fit_mode == "tempo"
            and supports_request_speed
        )
        native_skip_reason: Optional[str] = None
        if not self.config.native_rate_resynthesis:
            native_skip_reason = "disabled"
        elif self.config.fit_mode != "tempo":
            native_skip_reason = "fit_mode_not_tempo"
        elif not supports_request_speed:
            native_skip_reason = "provider_does_not_support_request_speed"

        candidates: list[tuple[int, float, float, str]] = []
        skipped_deadzone = 0
        skipped_same_speed = 0
        if native_enabled:
            for index, scheduled in enumerate(pass_a.groups):
                target_rate = float(scheduled.target_rate)
                if abs(target_rate - 1.0) < self.config.global_qp_native_deadzone:
                    skipped_deadzone += 1
                    continue
                compensated_mult = (
                    target_rate ** (1.0 / rate_gain_beta)
                    if target_rate > 0.0
                    else target_rate
                )
                request_speed = round(effective_base_speed * compensated_mult, 2)
                if abs(request_speed - effective_base_speed) < 0.01:
                    skipped_same_speed += 1
                    continue
                direction = "speedup" if target_rate > 1.0 else "slowdown"
                candidates.append((index, request_speed, target_rate, direction))

        accepted_speedup = 0
        accepted_slowdown = 0
        fallback_count = 0
        synthesis_requests = 0
        cache_hits = 0
        native_details: list[dict[str, Any]] = []
        if native_enabled and candidates:
            raw_results = self._synthesize_at_speeds(
                groups,
                work,
                [(index, request_speed) for index, request_speed, _rate, _direction in candidates],
            )
            by_index = {
                index: (request_speed, replacement, error)
                for index, request_speed, replacement, error in raw_results
            }
            for index, request_speed, target_rate, direction in candidates:
                original = groups[index]
                initial = original.initial_trimmed_duration_ms or original.trimmed_duration_ms
                compensated_mult = (
                    target_rate ** (1.0 / rate_gain_beta)
                    if target_rate > 0.0
                    else target_rate
                )
                detail: dict[str, Any] = {
                    "group_id": original.group_id,
                    "direction": direction,
                    "request_speed": request_speed,
                    "uncompensated_request_speed": round(
                        effective_base_speed * target_rate, 2
                    ),
                    "compensated_mult": round(compensated_mult, 6),
                    "target_rate": round(target_rate, 4),
                    "initial_duration_ms": initial,
                    "hard_rate": round(hard_rates[index], 6),
                    "rate_gain_beta": round(rate_gain_beta, 4),
                }
                _speed, replacement, error = by_index[index]
                if error is not None or replacement is None:
                    fallback_count += 1
                    synthesis_requests += 1
                    detail.update({"accepted": False, "reason": str(error)})
                    native_details.append(detail)
                    continue
                if replacement.raw_cache_hit:
                    cache_hits += 1
                else:
                    synthesis_requests += 1
                detail["raw_cache_hit"] = bool(replacement.raw_cache_hit)
                detail["trimmed_duration_ms"] = int(replacement.trimmed_duration_ms)
                accepted = False
                reason: Optional[str] = None
                if direction == "speedup":
                    min_allowed = _minimum_fitted_duration_ms(
                        initial, hard_rates[index]
                    )
                    if not (
                        replacement.trimmed_duration_ms > 0
                        and Fraction(replacement.trimmed_duration_ms)
                        < Fraction(initial) * Fraction(97, 100)
                    ):
                        reason = "native audio did not shorten by more than 3 percent"
                    elif replacement.trimmed_duration_ms < min_allowed:
                        reason = "native audio exceeds the measured hard speed limit"
                    else:
                        replacement.initial_trimmed_duration_ms = initial
                        replacement.native_speed_factor = round(
                            initial / replacement.trimmed_duration_ms, 4
                        )
                        replacement.coverage_fill_rate = 1.0
                        groups[index] = replacement
                        accepted = True
                        accepted_speedup += 1
                else:
                    upper_bound = (
                        Fraction(initial)
                        / Fraction(str(self.config.global_qp_min_rate))
                        * Fraction(103, 100)
                    )
                    lower_bound = Fraction(initial) * Fraction(103, 100)
                    if Fraction(replacement.trimmed_duration_ms) <= lower_bound:
                        reason = "native audio did not slow by more than 3 percent"
                    elif Fraction(replacement.trimmed_duration_ms) > upper_bound:
                        reason = "native slowdown exceeds the global_qp_min_rate upper bound"
                    else:
                        replacement.initial_trimmed_duration_ms = initial
                        replacement.native_speed_factor = 1.0
                        replacement.coverage_fill_rate = round(
                            initial / replacement.trimmed_duration_ms, 4
                        )
                        groups[index] = replacement
                        accepted = True
                        accepted_slowdown += 1
                if accepted:
                    detail["accepted"] = True
                    detail["effective_ratio"] = round(
                        initial / replacement.trimmed_duration_ms, 4
                    )
                else:
                    fallback_count += 1
                    groups[index] = original
                    original.native_speed_factor = 1.0
                    original.coverage_fill_rate = 1.0
                    detail.update({"accepted": False, "reason": reason})
                native_details.append(detail)
        native_details.sort(key=lambda item: int(item["group_id"]))
        native_stats: dict[str, Any] = {
            "enabled": native_enabled,
            "skipped_reason": native_skip_reason,
            "candidates": len(candidates),
            "skipped_deadzone": skipped_deadzone,
            "skipped_same_speed": skipped_same_speed,
            "accepted": accepted_speedup + accepted_slowdown,
            "accepted_speedup": accepted_speedup,
            "accepted_slowdown": accepted_slowdown,
            "fallback": fallback_count,
            "fallback_to_base": fallback_count,
            "synthesis_requests": synthesis_requests,
            "cache_hits": cache_hits,
            "wall_seconds": round(time.perf_counter() - native_started, 4),
            "groups": native_details,
        }

        def build_pass_b_inputs(allow_emergency_compression: bool) -> list[ScheduleGroupInput]:
            inputs: list[ScheduleGroupInput] = []
            for index, grp in enumerate(groups):
                initial = grp.initial_trimmed_duration_ms or grp.trimmed_duration_ms
                trimmed = grp.trimmed_duration_ms
                prior_ratio = initial / trimmed
                hard_i = float(hard_rates[index])
                soft_i = soft_rates[index]
                raw_max_rate = max(1.0, hard_i / prior_ratio)
                natively_slowed = grp.coverage_fill_rate < 1.0 - 1e-9
                max_rate_i = (
                    1.0
                    if natively_slowed and not allow_emergency_compression
                    else raw_max_rate
                )
                required_min = _minimum_fitted_duration_ms(initial, hard_i)
                candidate_rate = max_rate_i
                guard = 0
                while (
                    _minimum_fitted_duration_ms(trimmed, candidate_rate) < required_min
                    and candidate_rate > 1.0
                    and guard < 10000
                ):
                    candidate_rate = math.nextafter(candidate_rate, 0.0)
                    guard += 1
                if _minimum_fitted_duration_ms(trimmed, candidate_rate) < required_min:
                    raise ValueError(
                        f"group {grp.group_id} cannot satisfy the combined hard speed limit"
                    )
                soft_max_rate_i: Optional[float] = None
                if soft_i is not None:
                    soft_max_rate_i = max(
                        1.0,
                        min(candidate_rate, soft_i / prior_ratio),
                    )
                inputs.append(
                    ScheduleGroupInput(
                        group_id=grp.group_id,
                        source_start_ms=grp.start_ms,
                        source_end_ms=grp.end_ms,
                        base_duration_ms=trimmed,
                        min_gap_after_ms=gaps[index],
                        min_rate=1.0,
                        max_rate=candidate_rate,
                        soft_max_rate=soft_max_rate_i,
                        start_weight=start_weights[index],
                        max_natural_gap_after_ms=max_natural_gaps[index],
                        w_gap_after=w_gap_after[index],
                    )
                )
            return inputs

        def solve_pass_b(
            inputs: list[ScheduleGroupInput],
        ) -> tuple[GlobalScheduleResult, list[dict[str, Any]], int, Optional[str]]:
            minimum_required = sum(
                _minimum_fitted_duration_ms(
                    item.base_duration_ms,
                    self.config.max_speed if item.max_rate is None else item.max_rate,
                )
                for item in inputs
            ) + sum(gaps[:-1])
            slack = max(0, timeline_end - minimum_required)
            tail_rounding_margin = min(40, slack)
            params_b = GlobalScheduleParams(
                min_rate=1.0,
                max_rate=self.config.max_speed,
                soft_max_rate=self.config.global_qp_soft_max_rate,
                w_soft_speed=self.config.global_qp_w_soft_speed,
                w_soft_speed_l1=self.config.global_qp_w_soft_speed_l1,
                smooth_pause_decay_ms=self.config.global_qp_smooth_pause_decay_ms,
                timeline_end_ms=timeline_end - tail_rounding_margin,
                enforce_timeline_end=True,
            )
            return self._solve_global_schedule_bounded(inputs, params_b)

        pass_b_inputs = build_pass_b_inputs(False)
        (
            pass_b,
            pass_b_attempts,
            pass_b_adopted_attempt,
            pass_b_retry_rejected_reason,
        ) = solve_pass_b(pass_b_inputs)
        pinned_native_slow_feasible = pass_b.feasible
        emergency_compression_used = False
        if not pass_b.feasible:
            pass_b_inputs = build_pass_b_inputs(True)
            (
                pass_b,
                pass_b_attempts,
                pass_b_adopted_attempt,
                pass_b_retry_rejected_reason,
            ) = solve_pass_b(pass_b_inputs)
            emergency_compression_used = True
            if not pass_b.feasible:
                raise ValueError(f"global_qp Pass B infeasible: {pass_b.infeasible_reason}")
        pass_b_warning = self._unconverged_schedule_warning(
            "Pass B",
            pass_b,
            pass_b_attempts,
            pass_b_adopted_attempt,
            pass_b_retry_rejected_reason,
        )
        if pass_b_warning:
            warnings.append(pass_b_warning)

        tail_required = [0] * (count + 1)
        for index in range(count - 1, -1, -1):
            grp = groups[index]
            initial = grp.initial_trimmed_duration_ms or grp.trimmed_duration_ms
            tail_required[index] = (
                _minimum_fitted_duration_ms(initial, hard_rates[index])
                + gaps[index]
                + tail_required[index + 1]
            )

        actual_cursor = 0
        for index, grp in enumerate(groups):
            scheduled = pass_b.groups[index]
            initial = grp.initial_trimmed_duration_ms or grp.trimmed_duration_ms
            trimmed = grp.trimmed_duration_ms
            hard_i = float(hard_rates[index])
            minimum_ms = _minimum_fitted_duration_ms(initial, hard_i)
            actual_start = max(int(scheduled.start_ms), actual_cursor)
            remaining_after = gaps[index] + tail_required[index + 1]
            available = timeline_end - actual_start - remaining_after
            if available < minimum_ms:
                raise ValueError(
                    f"group {grp.group_id} cannot fit the final timeline at the hard speed "
                    f"limit {hard_i:.2f}x without truncation"
                )
            desired = int(scheduled.target_duration_ms)
            tail_budget = available
            if tail_budget < minimum_ms:
                raise ValueError(
                    f"group {grp.group_id} tail budget {tail_budget} ms is below the hard "
                    f"minimum {minimum_ms} ms"
                )
            if index + 1 < count:
                next_floor_end = (
                    int(pass_b.groups[index + 1].start_ms) - gaps[index]
                )
            else:
                next_floor_end = timeline_end
            physical_hard_end = min(
                actual_start + available,
                max(actual_start + desired, next_floor_end),
            )
            plan_speed = float(trimmed) / float(max(1, desired))
            plan = _GroupPlan(
                start_ms=actual_start,
                speed=plan_speed,
                gap_ms=gaps[index],
                natural_end_ms=actual_start + desired,
                hard_end_ms=physical_hard_end,
                borrowed_early_ms=0,
                borrowed_push_ms=0,
                effective_push_ms=0,
            )
            skip_tiny_atempo = (
                actual_start + trimmed <= physical_hard_end
                and minimum_ms <= trimmed <= tail_budget
                and (
                    (grp.native_speed_factor > 1.0 and 1.0 <= plan_speed <= 1.02)
                    or (
                        grp.native_speed_factor <= 1.0
                        and 1.0 <= plan_speed <= 1.03
                        and actual_start + trimmed <= grp.end_ms
                    )
                )
            )
            if skip_tiny_atempo:
                grp.fitted_path = grp.trimmed_path
                grp.fitted_duration_ms = trimmed
                grp.atempo_factor = 1.0
            else:
                try:
                    grp.fitted_path, grp.fitted_duration_ms, grp.atempo_factor = (
                        self._fit_group_audio(
                            grp,
                            plan,
                            work,
                            tail_budget,
                            minimum_ms=minimum_ms,
                        )
                    )
                except ValueError as fit_error:
                    # FFmpeg's atempo output length is not strictly monotonic for
                    # sub-percent changes.  If the unchanged trimmed audio already
                    # satisfies the hard speed cap and the physical tail budget,
                    # keeping it is lossless and preserves every constraint.
                    if minimum_ms <= grp.trimmed_duration_ms <= tail_budget:
                        grp.fitted_path = grp.trimmed_path
                        grp.fitted_duration_ms = grp.trimmed_duration_ms
                        grp.atempo_factor = 1.0
                    else:
                        raise fit_error
            if grp.fitted_duration_ms < minimum_ms:
                raise RuntimeError(
                    f"group {grp.group_id} fitted duration violates the hard speed limit"
                )
            if grp.fitted_duration_ms > tail_budget:
                raise RuntimeError(
                    f"group {grp.group_id} fitted duration exceeds its tail budget"
                )
            if Fraction(initial, grp.fitted_duration_ms) > Fraction(str(hard_i)):
                raise RuntimeError(
                    f"group {grp.group_id} effective speed exceeds the hard speed limit"
                )

            grp.placed_start_ms = actual_start
            grp.borrowed_early_ms = max(0, grp.start_ms - actual_start)
            grp.actual_start_ms = actual_start
            grp.actual_end_ms = actual_start + grp.fitted_duration_ms
            actual_cursor = grp.actual_end_ms + gaps[index]
            grp.speed_factor = grp.atempo_factor
            grp.initial_trimmed_duration_ms = initial
            grp.effective_speed_factor = round(
                initial / max(1, grp.fitted_duration_ms), 4
            )
            methods: list[str] = []
            if grp.coverage_fill_rate < 1.0 - 1e-9:
                methods.append("native_slow")
            elif grp.native_speed_factor > 1.0:
                methods.append("native_rate")
            if grp.atempo_factor > 1.0 + 1e-9:
                methods.append("atempo")
            grp.speed_method = "+".join(methods) or "none"
            grp.borrowed_push_ms = max(0, grp.actual_end_ms - grp.end_ms)

            overflow_ms = grp.actual_end_ms - grp.end_ms
            if overflow_ms > max(80, self.config.max_shift_ms):
                warn_msg = (
                    f"group {grp.group_id} (segments {grp.segments[0].index}-"
                    f"{grp.segments[-1].index}) exceeds nominal window by {overflow_ms} ms"
                )
                grp.warning = warn_msg
                warnings.append(warn_msg)
            else:
                grp.warning = None
            self._assign_segment_timings(grp)

        all_segs = [seg for grp in groups for seg in grp.segments]
        for idx in range(len(all_segs) - 1):
            current = all_segs[idx]
            following = all_segs[idx + 1]
            start_1 = current.dubbed_start_ms
            start_2 = following.dubbed_start_ms
            if current.dubbed_end_ms > start_2:
                if start_2 - _DISPLAY_GAP_MS > start_1:
                    current.dubbed_end_ms = start_2 - _DISPLAY_GAP_MS
                elif start_2 > start_1:
                    current.dubbed_end_ms = start_2
            elif (
                current.dubbed_end_ms > start_2 - _DISPLAY_GAP_MS
                and start_2 - _DISPLAY_GAP_MS >= start_1 + _MIN_DISPLAY_CUE_MS
            ):
                current.dubbed_end_ms = start_2 - _DISPLAY_GAP_MS

        native_slow_plus_atempo_count = sum(
            1
            for grp in groups
            if grp.coverage_fill_rate < 1.0 - 1e-9 and grp.atempo_factor > 1.0 + 1e-9
        )
        native_only_count = 0
        native_plus_atempo_count = 0
        atempo_only_count = 0
        fitted_cps_values: list[float] = []
        absolute_provider_speeds: list[float] = []
        for grp in groups:
            native_used = (
                grp.native_speed_factor > 1.0
                or grp.coverage_fill_rate < 1.0 - 1e-9
            )
            atempo_used = grp.atempo_factor > 1.0 + 1e-9
            if native_used and atempo_used:
                native_plus_atempo_count += 1
            elif native_used:
                native_only_count += 1
            elif atempo_used:
                atempo_only_count += 1
            units = _spoken_units(grp.tts_text)
            fitted_ms = max(1, int(grp.fitted_duration_ms))
            fitted_cps_values.append(units / (fitted_ms / 1000.0))
            initial = int(
                grp.initial_trimmed_duration_ms or grp.trimmed_duration_ms
            )
            absolute_provider_speeds.append(
                effective_base_speed * initial / fitted_ms
            )
        max_fitted_cps = (
            round(max(fitted_cps_values), 4) if fitted_cps_values else 0.0
        )
        p95_fitted_cps = (
            round(
                float(
                    np.percentile(
                        np.asarray(fitted_cps_values, dtype=np.float64), 95
                    )
                ),
                4,
            )
            if fitted_cps_values
            else 0.0
        )
        max_absolute_provider_speed = (
            round(max(absolute_provider_speeds), 4)
            if absolute_provider_speeds
            else 0.0
        )
        perceptual_stats.update(
            {
                "max_fitted_cps": max_fitted_cps,
                "p95_fitted_cps": p95_fitted_cps,
                "max_absolute_provider_speed": max_absolute_provider_speed,
            }
        )
        pass_b_stats = self._schedule_result_stats(
            pass_b,
            pass_b_attempts,
            pass_b_adopted_attempt,
            pass_b_retry_rejected_reason,
        )
        pass_b_stats.update(
            {
                "timeline_end_ms": timeline_end,
                "tail_rounding_margin_ms": int(
                    timeline_end - (pass_b.timeline_end_ms or timeline_end)
                ),
                "pinned_native_slow_feasible": pinned_native_slow_feasible,
                "emergency_compression_used": emergency_compression_used,
            }
        )
        pilot_requests = int(pilot_stats.get("synthesis_requests", 0))
        pilot_candidates = int(pilot_stats.get("candidates", 0))
        native_candidates = int(native_stats.get("candidates", 0))
        soft_max_rate = self.config.global_qp_soft_max_rate
        groups_above_soft: list[dict[str, Any]] = []
        if soft_max_rate is not None:
            for grp in groups:
                effective_speed = grp.initial_trimmed_duration_ms / max(
                    1, grp.fitted_duration_ms
                )
                if effective_speed > soft_max_rate + 1e-9:
                    groups_above_soft.append(
                        {
                            "group_id": grp.group_id,
                            "effective_speed_factor": round(effective_speed, 4),
                            "speed_method": grp.speed_method,
                            "overrun_ms": max(0, grp.actual_end_ms - grp.end_ms),
                        }
                    )
        overrun_review_items: list[dict[str, Any]] = []
        review_threshold_ms = max(80, self.config.max_shift_ms)
        for grp in groups:
            overflow_ms = grp.actual_end_ms - grp.end_ms
            if overflow_ms <= review_threshold_ms:
                continue
            source_text = " ".join(
                str(getattr(segment, "source_text", "") or "").strip()
                for segment in grp.segments
                if str(getattr(segment, "source_text", "") or "").strip()
            )
            overrun_review_items.append(
                {
                    "group_id": grp.group_id,
                    "source_start_ms": grp.start_ms,
                    "source_end_ms": grp.end_ms,
                    "actual_start_ms": grp.actual_start_ms,
                    "actual_end_ms": grp.actual_end_ms,
                    "overrun_ms": overflow_ms,
                    "effective_speed_factor": grp.effective_speed_factor,
                    "source_text": source_text,
                    "tts_text": grp.tts_text,
                }
            )
        actual_uncached = base_synthesis_requests + pilot_requests + synthesis_requests
        logical_requests = count + pilot_candidates + native_candidates
        global_stats: dict[str, Any] = {
            "enabled": True,
            "pass_a": self._schedule_result_stats(
                pass_a,
                pass_a_attempts,
                pass_a_adopted_attempt,
                pass_a_retry_rejected_reason,
            ),
            "soft_max_rate": soft_max_rate,
            "hard_max_rate": self.config.max_speed,
            "w_soft_speed_l1": self.config.global_qp_w_soft_speed_l1,
            "smooth_pause_decay_ms": self.config.global_qp_smooth_pause_decay_ms,
            "continuation_boundaries_count": continuation_boundaries_count,
            "perceptual_bounds_stats": perceptual_stats,
            "perceptual_hard_cap_relaxed": bool(
                perceptual_stats.get("perceptual_hard_cap_relaxed", False)
            ),
            "rate_gain_beta": round(rate_gain_beta, 4),
            "rate_gain_beta_source": rate_gain_beta_source,
            "native_only_count": native_only_count,
            "native_plus_atempo_count": native_plus_atempo_count,
            "atempo_only_count": atempo_only_count,
            "groups_above_soft_max_rate": {
                "count": len(groups_above_soft),
                "groups": groups_above_soft,
            },
            "overrun_review_items": overrun_review_items,
            "native_resynthesis": native_stats,
            "pass_b": pass_b_stats,
            "native_slow_plus_atempo_count": native_slow_plus_atempo_count,
            "base_synthesis_requests": base_synthesis_requests,
            "base_cache_hits": base_cache_hits,
            "pilot_requests": pilot_requests,
            "pilot_candidates": pilot_candidates,
            "native_candidates": native_candidates,
            "second_pass_tts_requests": synthesis_requests,
            "logical_tts_requests": logical_requests,
            "actual_uncached_http_requests": actual_uncached,
            "total_tts_requests": actual_uncached,
            "wall_seconds": round(time.perf_counter() - started, 4),
        }
        return warnings, global_stats

    def _fit_group_audio(
        self,
        grp: _PhraseGroup,
        plan: _GroupPlan,
        work: Path,
        tail_budget_ms: Optional[int],
        *,
        minimum_ms: Optional[int] = None,
    ) -> tuple[str, int, float]:
        """Fit using measured durations; neither native rate nor frame rounding may exceed the cap."""
        baseline_ms = grp.initial_trimmed_duration_ms or grp.trimmed_duration_ms
        config_minimum_ms = _minimum_fitted_duration_ms(
            baseline_ms, self.config.max_speed
        )
        required_minimum_ms = (
            config_minimum_ms
            if minimum_ms is None
            else max(config_minimum_ms, int(minimum_ms))
        )
        if grp.trimmed_duration_ms < required_minimum_ms or (
            tail_budget_ms is not None and required_minimum_ms > tail_budget_ms
        ):
            raise ValueError(
                f"group {grp.group_id} cannot fit the final timeline at the hard speed limit "
                f"{self.config.max_speed:.2f}x without truncation"
            )
        max_atempo = (
            math.floor(
                grp.trimmed_duration_ms / max(1, required_minimum_ms) * 10000
            )
            / 10000
        )
        speed = max(1.0, min(max_atempo, math.floor(plan.speed * 10000) / 10000))
        deadzone_fits = plan.start_ms + grp.trimmed_duration_ms <= plan.hard_end_ms
        if self.config.fit_mode == "none" or (abs(speed - 1.0) < 0.015 and deadzone_fits):
            speed = 1.0

        for _attempt in range(4):
            if speed == 1.0:
                fitted_path = grp.trimmed_path
            else:
                fit_hash = hashlib.sha256(f"{grp.trimmed_path}|{speed:.4f}".encode("utf-8")).hexdigest()[:12]
                fitted_path = str(work / f"fit_{grp.group_id:04d}_{fit_hash}.wav")
                change_tempo(grp.trimmed_path, fitted_path, speed)
            measured_ms = get_audio_duration_ms(fitted_path)
            if measured_ms >= required_minimum_ms and (
                tail_budget_ms is None or measured_ms <= tail_budget_ms
            ):
                return fitted_path, measured_ms, speed
            if speed == 1.0:
                break
            if measured_ms < required_minimum_ms:
                corrected = (
                    math.floor(
                        speed
                        * measured_ms
                        / max(1, required_minimum_ms)
                        * 10000
                    )
                    / 10000
                )
            else:
                assert tail_budget_ms is not None
                corrected = math.ceil(speed * measured_ms / max(1, tail_budget_ms) * 10000) / 10000
            corrected = max(1.0, min(max_atempo, corrected))
            if corrected == speed:
                break
            speed = corrected

        # The unchanged native/original audio is a safe fallback when no tail budget is at risk.
        if tail_budget_ms is None and grp.trimmed_duration_ms >= required_minimum_ms:
            return grp.trimmed_path, grp.trimmed_duration_ms, 1.0
        raise ValueError(
            f"group {grp.group_id} cannot fit the final timeline at the hard speed limit "
            f"{self.config.max_speed:.2f}x without truncation after measured tempo fitting"
        )

    def _schedule_and_fit_groups(self, groups: list[_PhraseGroup], work: Path) -> list[str]:
        warnings: list[str] = []
        if not groups:
            return warnings

        n = len(groups)
        nominal_timeline_end = max(g.end_ms for g in groups)
        tail_required = [0] * (n + 1)
        for i in range(n - 1, -1, -1):
            baseline_ms = groups[i].initial_trimmed_duration_ms or groups[i].trimmed_duration_ms
            tail_required[i] = (
                _minimum_fitted_duration_ms(baseline_ms, self.config.max_speed)
                + self._group_gap_ms(groups, i) + tail_required[i + 1]
            )

        # Single-pass exact scheduling using real post-atempo durations (eliminates cumulative cursor drift)
        actual_cursor = 0
        for i, grp in enumerate(groups):
            plan = self._compute_group_plan(groups, i, actual_cursor, nominal_timeline_end, tail_required[i + 1])
            placed_s = plan.start_ms
            grp.placed_start_ms = placed_s
            grp.borrowed_early_ms = plan.borrowed_early_ms
            tail_budget = nominal_timeline_end - placed_s if i == n - 1 and self.config.fit_mode == "tempo" else None
            grp.fitted_path, grp.fitted_duration_ms, grp.atempo_factor = self._fit_group_audio(grp, plan, work, tail_budget)

            grp.actual_start_ms = int(placed_s)
            grp.actual_end_ms = grp.actual_start_ms + grp.fitted_duration_ms
            actual_cursor = grp.actual_end_ms + plan.gap_ms
            grp.speed_factor = grp.atempo_factor
            if not grp.initial_trimmed_duration_ms:
                grp.initial_trimmed_duration_ms = grp.trimmed_duration_ms
            grp.effective_speed_factor = round(grp.initial_trimmed_duration_ms / max(1, grp.fitted_duration_ms), 4)
            grp.speed_method = "+".join(
                method for enabled, method in (
                    (grp.native_speed_factor > 1.0, "native_rate"),
                    (grp.atempo_factor > 1.0, "atempo"),
                ) if enabled
            ) or "none"
            grp.borrowed_push_ms = max(0, grp.actual_end_ms - plan.natural_end_ms)

            overflow_ms = grp.actual_end_ms - grp.end_ms
            if overflow_ms > max(80, plan.effective_push_ms):
                warn_msg = (
                    f"group {grp.group_id} (segments {grp.segments[0].index}-{grp.segments[-1].index}) "
                    f"exceeds nominal window by {overflow_ms} ms"
                )
                grp.warning = warn_msg
                warnings.append(warn_msg)

            self._assign_segment_timings(grp)

        # Prevent cross-group display subtitle overlap without stretching past audio bounds
        all_segs = [seg for grp in groups for seg in grp.segments]
        for idx in range(len(all_segs) - 1):
            cur_seg = all_segs[idx]
            nxt_seg = all_segs[idx + 1]
            s1 = cur_seg.dubbed_start_ms
            s2 = nxt_seg.dubbed_start_ms
            if cur_seg.dubbed_end_ms > s2:
                if s2 - _DISPLAY_GAP_MS > s1:
                    cur_seg.dubbed_end_ms = s2 - _DISPLAY_GAP_MS
                elif s2 > s1:
                    cur_seg.dubbed_end_ms = s2
            elif (
                cur_seg.dubbed_end_ms > s2 - _DISPLAY_GAP_MS
                and s2 - _DISPLAY_GAP_MS >= s1 + _MIN_DISPLAY_CUE_MS
            ):
                cur_seg.dubbed_end_ms = s2 - _DISPLAY_GAP_MS

        return warnings

    @staticmethod
    def _match_word_boundaries(grp: _PhraseGroup) -> list[tuple[int, int, float, float]]:
        """Match TTS WordBoundary tokens sequentially onto character spans in ``grp.tts_text``."""
        tts_text = str(getattr(grp, "tts_text", "") or "")
        word_boundaries = getattr(grp, "word_boundaries", ()) or ()
        matches: list[tuple[int, int, float, float]] = []
        search_pos = 0
        for wb in word_boundaries:
            tok = str(wb.get("text", ""))
            if not tok:
                continue
            pos = tts_text.find(tok, search_pos)
            if pos == -1:
                pos = tts_text.lower().find(tok.lower(), search_pos)
            if pos != -1:
                w_s = float(wb.get("offset_ms", 0.0))
                w_e = w_s + float(wb.get("duration_ms", 0.0))
                end_pos = min(len(tts_text), pos + len(tok))
                if pos < end_pos:
                    matches.append((pos, end_pos, w_s, w_e))
                search_pos = pos + len(tok)
        return matches

    @classmethod
    def _build_char_time_table(
        cls,
        grp: _PhraseGroup,
    ) -> tuple[list[Optional[float]], list[Optional[float]]]:
        """Map matched WordBoundary tokens to per-char raw timestamps.

        Token start/end characters carry observed WordBoundary edges; interior
        characters of multi-character tokens are linearly interpolated estimates.
        """
        tts_text = str(getattr(grp, "tts_text", "") or "")
        char_start_raw: list[Optional[float]] = [None] * len(tts_text)
        char_end_raw: list[Optional[float]] = [None] * len(tts_text)
        for pos, end_pos, w_s, w_e in cls._match_word_boundaries(grp):
            tok_len = max(1, end_pos - pos)
            for p in range(pos, end_pos):
                char_start_raw[p] = w_s + (w_e - w_s) * ((p - pos) / tok_len)
                char_end_raw[p] = w_s + (w_e - w_s) * ((p - pos + 1) / tok_len)
        return char_start_raw, char_end_raw

    @classmethod
    def _build_word_boundary_edge_masks(
        cls,
        grp: _PhraseGroup,
    ) -> tuple[list[bool], list[bool]]:
        """Mark which character indices sit on true WordBoundary token start/end edges."""
        tts_text = str(getattr(grp, "tts_text", "") or "")
        start_is_wb_edge: list[bool] = [False] * len(tts_text)
        end_is_wb_edge: list[bool] = [False] * len(tts_text)
        for pos, end_pos, _w_s, _w_e in cls._match_word_boundaries(grp):
            start_is_wb_edge[pos] = True
            end_is_wb_edge[end_pos - 1] = True
        return start_is_wb_edge, end_is_wb_edge

    @staticmethod
    def _raw_ms_to_final(grp: _PhraseGroup, raw_ms: float) -> int:
        placed_s = grp.actual_start_ms
        actual_e = grp.actual_end_ms
        speed = max(0.1, grp.atempo_factor)
        mapped = placed_s + max(0.0, raw_ms - grp.trim_start_ms) / speed
        return int(round(min(actual_e, max(placed_s, mapped))))

    @classmethod
    def _assign_segment_timings(cls, grp: _PhraseGroup) -> None:
        placed_s = grp.actual_start_ms
        actual_e = grp.actual_end_ms
        tts_text = grp.tts_text

        for seg in grp.segments:
            seg.group_id = grp.group_id
            seg.synthesized_path = grp.raw_path
            seg.fitted_path = grp.fitted_path
            seg.synthesized_duration_ms = grp.raw_duration_ms
            seg.fitted_duration_ms = grp.fitted_duration_ms
            seg.speed_factor = grp.effective_speed_factor
            seg.warning = grp.warning

        if len(grp.segments) == 1:
            seg = grp.segments[0]
            seg.dubbed_start_ms = placed_s
            seg.dubbed_end_ms = max(placed_s + 1, actual_e)
            seg.boundary_source = "group_exact"
            return

        char_start_raw, char_end_raw = cls._build_char_time_table(grp)

        total_chars = max(1, len(tts_text))
        for k, (seg, (cs, ce)) in enumerate(zip(grp.segments, grp.char_spans)):
            valid_s = [
                val
                for p in range(cs, min(ce, len(char_start_raw)))
                if (val := char_start_raw[p]) is not None
            ]
            valid_e = [
                val
                for p in range(cs, min(ce, len(char_end_raw)))
                if (val := char_end_raw[p]) is not None
            ]
            if valid_s and valid_e:
                s_ms = placed_s if k == 0 else cls._raw_ms_to_final(grp, valid_s[0])
                e_ms = (
                    actual_e
                    if k == len(grp.segments) - 1
                    else cls._raw_ms_to_final(grp, valid_e[-1])
                )
                seg.boundary_source = "edge_word_boundary"
            else:
                ratio_s = cs / total_chars
                ratio_e = ce / total_chars
                s_ms = int(round(placed_s + (actual_e - placed_s) * ratio_s))
                e_ms = int(round(placed_s + (actual_e - placed_s) * ratio_e))
                seg.boundary_source = "char_proportional_estimate"
            seg.dubbed_start_ms = s_ms
            seg.dubbed_end_ms = min(actual_e, max(s_ms + 1, e_ms))
            if (
                seg.dubbed_end_ms < s_ms + _MIN_DISPLAY_CUE_MS
                and s_ms + _MIN_DISPLAY_CUE_MS <= actual_e
            ):
                seg.dubbed_end_ms = s_ms + _MIN_DISPLAY_CUE_MS

        for k in range(len(grp.segments) - 1):
            cur_s = grp.segments[k]
            nxt_s = grp.segments[k + 1]
            if cur_s.dubbed_end_ms > nxt_s.dubbed_start_ms:
                cur_s.dubbed_end_ms = (
                    nxt_s.dubbed_start_ms
                    if nxt_s.dubbed_start_ms > cur_s.dubbed_start_ms
                    else cur_s.dubbed_start_ms + 1
                )
            elif nxt_s.dubbed_start_ms - cur_s.dubbed_end_ms < 150:
                cur_s.dubbed_end_ms = nxt_s.dubbed_start_ms

    def _build_display_cues(self, groups: list[_PhraseGroup]) -> list[tuple[int, int, str]]:
        """Build zero-overlap, audio-boundary-safe display SRT cues after TTS sync.

        - Sentences within display_max_cjk + display_soft_tolerance stay intact on 1 line.
        - Longer fluent sentences are split at natural Chinese clauses and timed from
          matched WordBoundary token edges (or intra-word linear interpolation when a split
          falls inside a multi-character token, or proportional fallback when no
          word_boundaries are available).
        - Minimum display duration (120ms) is treated strictly as a reading preference:
          short sub-cues are merged back into neighbors instead of stretching past audio
          boundaries or creating overlaps.
        """
        cues, _ = self._build_display_cues_with_provenance(groups)
        return cues

    def _build_display_cues_with_provenance(
        self, groups: list[_PhraseGroup]
    ) -> tuple[list[tuple[int, int, str]], dict[str, int]]:
        """Build display SRT cues together with timing provenance counts.

        Provenance categories:
        - ``group_exact``: unsplit single-segment group bounded directly by synthesized audio.
        - ``word_boundary``: split/segment edges aligned directly on observed WordBoundary
          token boundaries.
        - ``intra_word_interpolated``: at least one cue edge linearly interpolated inside a
          multi-character WordBoundary token.
        - ``group_estimated``: at least one cue edge estimated proportionally without
          WordBoundary coverage.
        """
        raw_cues: list[tuple[int, int, str, str]] = []
        max_cjk = int(self.config.display_max_cjk)
        tol = int(self.config.display_soft_tolerance)
        audio_end_ms = max((int(grp.actual_end_ms) for grp in groups), default=0)

        for grp in groups:
            char_start_raw, char_end_raw = self._build_char_time_table(grp)
            start_is_wb_edge, end_is_wb_edge = self._build_word_boundary_edge_masks(grp)
            grp_end = int(grp.actual_end_ms)

            for k, (seg, (cs, ce)) in enumerate(zip(grp.segments, grp.char_spans)):
                raw_seg_text = seg.text_for_tts.strip()
                seg_start = max(0, int(seg.dubbed_start_ms))
                seg_end = int(seg.dubbed_end_ms)
                if grp_end > seg_start:
                    seg_end = min(seg_end, grp_end)
                seg_dur = max(0, seg_end - seg_start)

                if len(grp.segments) == 1:
                    seg_start_prov = "group_exact"
                    seg_end_prov = "group_exact"
                else:
                    seg_bs = str(getattr(seg, "boundary_source", "") or "")
                    if seg_bs == "char_proportional_estimate":
                        seg_start_prov = "group_exact" if k == 0 else "group_estimated"
                        seg_end_prov = (
                            "group_exact" if k == len(grp.segments) - 1 else "group_estimated"
                        )
                    else:
                        seg_s_idx = [
                            p
                            for p in range(cs, min(ce, len(char_start_raw)))
                            if char_start_raw[p] is not None
                        ]
                        seg_e_idx = [
                            p
                            for p in range(cs, min(ce, len(char_end_raw)))
                            if char_end_raw[p] is not None
                        ]
                        if k == 0:
                            seg_start_prov = "group_exact"
                        elif seg_s_idx:
                            first_p = seg_s_idx[0]
                            seg_start_prov = (
                                "word_boundary"
                                if (first_p < len(start_is_wb_edge) and start_is_wb_edge[first_p])
                                else "intra_word_interpolated"
                            )
                        else:
                            seg_start_prov = "group_estimated"

                        if k == len(grp.segments) - 1:
                            seg_end_prov = "group_exact"
                        elif seg_e_idx:
                            last_p = seg_e_idx[-1]
                            seg_end_prov = (
                                "word_boundary"
                                if (last_p < len(end_is_wb_edge) and end_is_wb_edge[last_p])
                                else "intra_word_interpolated"
                            )
                        else:
                            seg_end_prov = "group_estimated"

                parts = split_chinese_clauses_balanced(
                    raw_seg_text,
                    max_display_cjk=max_cjk,
                    soft_tolerance=tol,
                )
                if len(parts) <= 1 or seg_dur < _MIN_DISPLAY_CUE_MS * 2:
                    prov = _combine_timing_provenance(seg_start_prov, seg_end_prov)
                    raw_cues.append((seg_start, seg_end, _clean_display_text(raw_seg_text), prov))
                    continue

                seg_len = max(1, len(raw_seg_text))
                sub_cues: list[_DisplaySubCue] = []
                for p_idx, (sub_text, rel_s, rel_e) in enumerate(parts):
                    abs_s = cs + rel_s
                    abs_e = min(ce, cs + rel_e)
                    s_hits = [
                        (p, val)
                        for p in range(abs_s, min(abs_e, len(char_start_raw)))
                        if (val := char_start_raw[p]) is not None
                    ]
                    e_hits = [
                        (p, val)
                        for p in range(abs_s, min(abs_e, len(char_end_raw)))
                        if (val := char_end_raw[p]) is not None
                    ]
                    if s_hits and e_hits:
                        if p_idx == 0:
                            s_ms = seg_start
                            s_prov = seg_start_prov
                        else:
                            first_p, first_raw = s_hits[0]
                            s_ms = min(
                                seg_end, max(seg_start, self._raw_ms_to_final(grp, first_raw))
                            )
                            s_prov = (
                                "word_boundary"
                                if (first_p < len(start_is_wb_edge) and start_is_wb_edge[first_p])
                                else "intra_word_interpolated"
                            )

                        if p_idx == len(parts) - 1:
                            e_ms = seg_end
                            e_prov = seg_end_prov
                        else:
                            last_p, last_raw = e_hits[-1]
                            e_ms = min(seg_end, max(s_ms, self._raw_ms_to_final(grp, last_raw)))
                            e_prov = (
                                "word_boundary"
                                if (last_p < len(end_is_wb_edge) and end_is_wb_edge[last_p])
                                else "intra_word_interpolated"
                            )
                    else:
                        if p_idx == 0:
                            s_ms = seg_start
                            s_prov = seg_start_prov
                        else:
                            s_ms = min(
                                seg_end,
                                max(
                                    seg_start,
                                    int(round(seg_start + seg_dur * (rel_s / seg_len))),
                                ),
                            )
                            s_prov = "group_estimated"

                        if p_idx == len(parts) - 1:
                            e_ms = seg_end
                            e_prov = seg_end_prov
                        else:
                            e_ms = min(
                                seg_end,
                                max(
                                    s_ms,
                                    int(round(seg_start + seg_dur * (rel_e / seg_len))),
                                ),
                            )
                            e_prov = "group_estimated"

                    sub_cues.append(
                        _DisplaySubCue(
                            start_ms=s_ms,
                            end_ms=e_ms,
                            rel_s=rel_s,
                            rel_e=rel_e,
                            text=_clean_display_text(sub_text),
                            start_prov=s_prov,
                            end_prov=e_prov,
                        )
                    )

                # Enforce strict monotonicity & continuity within [seg_start, seg_end]
                for j in range(1, len(sub_cues)):
                    if sub_cues[j].start_ms < sub_cues[j - 1].start_ms:
                        sub_cues[j].start_ms = sub_cues[j - 1].start_ms
                        sub_cues[j].end_ms = max(sub_cues[j].end_ms, sub_cues[j].start_ms)
                for j in range(len(sub_cues) - 1):
                    nxt_s = sub_cues[j + 1].start_ms
                    if sub_cues[j].end_ms > nxt_s or (nxt_s - sub_cues[j].end_ms < 150):
                        sub_cues[j].end_ms = nxt_s
                sub_cues[-1].end_ms = seg_end

                # Merge any sub-cue shorter than 120ms into its neighbor instead of stretching
                while len(sub_cues) > 1:
                    shortest_idx = min(
                        range(len(sub_cues)),
                        key=lambda idx: sub_cues[idx].end_ms - sub_cues[idx].start_ms,
                    )
                    if (
                        sub_cues[shortest_idx].end_ms - sub_cues[shortest_idx].start_ms
                        >= _MIN_DISPLAY_CUE_MS
                    ):
                        break
                    if shortest_idx == 0:
                        left_idx = 0
                    elif shortest_idx == len(sub_cues) - 1:
                        left_idx = shortest_idx - 1
                    else:
                        left_dur = (
                            sub_cues[shortest_idx - 1].end_ms - sub_cues[shortest_idx - 1].start_ms
                        )
                        right_dur = (
                            sub_cues[shortest_idx + 1].end_ms - sub_cues[shortest_idx + 1].start_ms
                        )
                        left_idx = shortest_idx - 1 if left_dur <= right_dur else shortest_idx
                    left_c = sub_cues[left_idx]
                    right_c = sub_cues[left_idx + 1]
                    merged_text = _clean_display_text(raw_seg_text[left_c.rel_s : right_c.rel_e])
                    sub_cues[left_idx : left_idx + 2] = [
                        _DisplaySubCue(
                            start_ms=left_c.start_ms,
                            end_ms=right_c.end_ms,
                            rel_s=left_c.rel_s,
                            rel_e=right_c.rel_e,
                            text=merged_text,
                            start_prov=left_c.start_prov,
                            end_prov=right_c.end_prov,
                        )
                    ]

                for sc in sub_cues:
                    prov = _combine_timing_provenance(sc.start_prov, sc.end_prov)
                    raw_cues.append((sc.start_ms, sc.end_ms, sc.text, prov))

        # Cross-cue zero-overlap & audio-boundary-safe pass:
        # guarantees 0 <= s_i < e_i <= s_{i+1} and e_i <= audio_end_ms without stretching
        sanitized: list[tuple[int, int, str, str]] = []
        for s2, e2, t2, p2 in raw_cues:
            s2 = max(0, s2)
            if audio_end_ms > 0:
                e2 = min(e2, audio_end_ms)
            if not sanitized:
                if e2 > s2:
                    sanitized.append((s2, e2, t2, p2))
                elif audio_end_ms > 0 and s2 < audio_end_ms:
                    sanitized.append((s2, audio_end_ms, t2, p2))
                else:
                    sanitized.append((s2, max(s2 + 1, e2), t2, p2))
                continue

            s1, e1, t1, p1 = sanitized[-1]
            if s2 <= s1 or e2 <= s2:
                merged_e = max(e1, e2)
                if audio_end_ms > 0:
                    merged_e = min(merged_e, audio_end_ms)
                sanitized[-1] = (
                    s1,
                    merged_e,
                    _join_display_texts(t1, t2),
                    _combine_timing_provenance(p1, p2),
                )
                continue

            if e1 > s2:
                if s2 - _DISPLAY_GAP_MS > s1:
                    e1 = s2 - _DISPLAY_GAP_MS
                else:
                    e1 = s2
                sanitized[-1] = (s1, e1, t1, p1)
            elif e1 > s2 - _DISPLAY_GAP_MS and s2 - _DISPLAY_GAP_MS >= s1 + _MIN_DISPLAY_CUE_MS:
                sanitized[-1] = (s1, s2 - _DISPLAY_GAP_MS, t1, p1)

            sanitized.append((s2, e2, t2, p2))

        timing_sources: dict[str, int] = {
            "word_boundary": 0,
            "intra_word_interpolated": 0,
            "group_estimated": 0,
            "group_exact": 0,
        }
        cues: list[tuple[int, int, str]] = []
        for s, e, text, prov in sanitized:
            cues.append((s, e, text))
            timing_sources[prov] = timing_sources.get(prov, 0) + 1
        return cues, timing_sources

    @staticmethod
    def _write_synced_srt(cues: list[tuple[int, int, str]], out_srt: Path) -> None:
        lines: list[str] = []
        for idx, (start_ms, end_ms, text) in enumerate(cues, 1):
            lines.append(str(idx))
            lines.append(f"{_ms_to_srt_time(start_ms)} --> {_ms_to_srt_time(end_ms)}")
            lines.append(text)
            lines.append("")
        out_srt.parent.mkdir(parents=True, exist_ok=True)
        out_srt.write_text("\n".join(lines), encoding="utf-8")

    def _provider_extension(self) -> str:
        if self.config.provider == "gemini":
            return "wav"
        if self.config.provider == "edge":
            return "mp3"
        return self.config.response_format

    @staticmethod
    def _provider_response_format(
        config: DubbingConfig,
    ) -> Literal["mp3", "opus", "aac", "flac", "wav", "pcm"]:
        if config.provider == "gemini":
            return "wav"
        if config.provider == "edge":
            return "mp3"
        return config.response_format

    def _clone_file_digest(self, clone_audio_path: Optional[str]) -> str:
        if not clone_audio_path:
            return ""
        if clone_audio_path in self._clone_digest_cache:
            return self._clone_digest_cache[clone_audio_path]
        p = Path(clone_audio_path)
        if p.exists() and p.is_file():
            digest = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        else:
            digest = hashlib.sha256(clone_audio_path.encode("utf-8")).hexdigest()[:16]
        self._clone_digest_cache[clone_audio_path] = digest
        return digest

    def _raw_cache_key(self, text: str, segment: DubbingSegment, speed: Optional[float] = None) -> str:
        """Content-addressed raw synthesis identity (index-independent, full synthesis params)."""
        payload = {
            "v": "tts_raw_v2",
            "provider": self.config.provider,
            "model": self.config.model,
            "voice": segment.voice or self.config.voice or "",
            "speed": round(float(self.config.speed), 4),
            "gain": round(float(self.config.gain), 4),
            "format": self._provider_response_format(self.config),
            "sample_rate": int(self.config.sample_rate),
            "style_prompt": segment.style_prompt or "",
            "clone_digest": self._clone_file_digest(segment.clone_audio_path),
            "clone_text": segment.clone_audio_text or "",
            "text": text,
        }
        raw_str = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        if speed is not None and abs(speed - self.config.speed) >= 1e-4:
            raw_str += f"|speed={speed:.3f}"
        return hashlib.sha256(raw_str.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _valid_decodable_audio(path: Path) -> bool:
        if not path.exists() or path.stat().st_size <= 0:
            return False
        try:
            return get_audio_duration_ms(str(path)) > 0
        except Exception:
            return False

    def _write_report(
        self,
        path: Path,
        segments: list[DubbingSegment],
        groups: list[_PhraseGroup],
        warnings: list[str],
        display_cue_count: Optional[int] = None,
        display_timing_sources: Optional[dict[str, int]] = None,
        native_stats: Optional[dict[str, Any]] = None,
        effective_base_speed: Optional[float] = None,
        pilot_stats: Optional[dict[str, Any]] = None,
        global_stats: Optional[dict[str, Any]] = None,
        pause_aware_stats: Optional[dict[str, Any]] = None,
    ) -> None:
        payload = {
            "provider": self.config.provider,
            "model": self.config.model,
            "voice": self.config.voice,
            "speed": self.config.speed,
            "fit_mode": self.config.fit_mode,
            "max_speed": self.config.max_speed,
            "max_early_borrow_ms": self.config.max_early_borrow_ms,
            "max_lookahead_push_ms": self.config.max_lookahead_push_ms,
            "native_resynthesis_stats": native_stats or {},
            "merge_phrases": self.config.merge_phrases,
            "trim_silence": self.config.trim_silence,
            "group_count": len(groups),
            "display_cue_count": (
                display_cue_count if display_cue_count is not None else len(segments)
            ),
            "display_timing_sources": (
                dict(display_timing_sources)
                if display_timing_sources is not None
                else {
                    "word_boundary": 0,
                    "intra_word_interpolated": 0,
                    "group_estimated": 0,
                    "group_exact": len(segments),
                }
            ),
            "warnings": warnings,
            "groups": [
                {
                    "group_id": grp.group_id,
                    "segment_indices": [s.index for s in grp.segments],
                    "source_start_ms": grp.start_ms,
                    "source_end_ms": grp.end_ms,
                    "actual_start_ms": grp.actual_start_ms,
                    "actual_end_ms": grp.actual_end_ms,
                    "tts_text": grp.tts_text,
                    "raw_duration_ms": grp.raw_duration_ms,
                    "trimmed_duration_ms": grp.trimmed_duration_ms,
                    "fitted_duration_ms": grp.fitted_duration_ms,
                    "speed_factor": round(grp.speed_factor, 4),
                    "initial_trimmed_duration_ms": grp.initial_trimmed_duration_ms,
                    "native_speed_factor": grp.native_speed_factor,
                    "atempo_factor": grp.atempo_factor,
                    "effective_speed_factor": grp.effective_speed_factor,
                    "speed_method": grp.speed_method,
                    "borrowed_early_ms": grp.borrowed_early_ms,
                    "borrowed_push_ms": grp.borrowed_push_ms,
                    "word_boundary_count": len(grp.word_boundaries),
                    "warning": grp.warning,
                }
                for grp in groups
            ],
            "segments": [
                {
                    "index": seg.index,
                    "group_id": seg.group_id,
                    "speaker": seg.speaker,
                    "voice": seg.voice,
                    "start_ms": seg.start_ms,
                    "end_ms": seg.end_ms,
                    "dubbed_start_ms": seg.dubbed_start_ms,
                    "dubbed_end_ms": seg.dubbed_end_ms,
                    "boundary_source": seg.boundary_source,
                    "text": seg.text,
                    "source_text": seg.source_text,
                    "rewritten_text": seg.rewritten_text,
                    "synthesized_duration_ms": seg.synthesized_duration_ms,
                    "fitted_duration_ms": seg.fitted_duration_ms,
                    "speed_factor": round(seg.speed_factor, 4),
                    "atempo_factor": groups[seg.group_id - 1].atempo_factor,
                    "native_speed_factor": groups[seg.group_id - 1].native_speed_factor,
                    "effective_speed_factor": groups[seg.group_id - 1].effective_speed_factor,
                    "speed_method": groups[seg.group_id - 1].speed_method,
                    "warning": seg.warning,
                }
                for seg in segments
            ],
        }
        if pause_aware_stats:
            payload["pause_aware_stats"] = pause_aware_stats
        if self.config.scheduler == "global_qp":
            payload["scheduler"] = self.config.scheduler
            payload["effective_base_speed"] = (
                effective_base_speed
                if effective_base_speed is not None
                else float(self.config.speed)
            )
            payload["pilot_calibration_stats"] = pilot_stats or {}
            qp_payload = dict(global_stats or {})
            qp_payload.setdefault("soft_max_rate", self.config.global_qp_soft_max_rate)
            qp_payload.setdefault("hard_max_rate", self.config.max_speed)
            qp_payload.setdefault(
                "groups_above_soft_max_rate", {"count": 0, "groups": []}
            )
            if "overrun_review_items" not in qp_payload:
                review_items: list[dict[str, Any]] = []
                review_threshold_ms = max(80, self.config.max_shift_ms)
                for grp in groups:
                    overflow_ms = grp.actual_end_ms - grp.end_ms
                    if overflow_ms <= review_threshold_ms:
                        continue
                    source_text = " ".join(
                        str(getattr(segment, "source_text", "") or "").strip()
                        for segment in grp.segments
                        if str(getattr(segment, "source_text", "") or "").strip()
                    )
                    review_items.append(
                        {
                            "group_id": grp.group_id,
                            "source_start_ms": grp.start_ms,
                            "source_end_ms": grp.end_ms,
                            "actual_start_ms": grp.actual_start_ms,
                            "actual_end_ms": grp.actual_end_ms,
                            "overrun_ms": overflow_ms,
                            "effective_speed_factor": grp.effective_speed_factor,
                            "source_text": source_text,
                            "tts_text": grp.tts_text,
                        }
                    )
                qp_payload["overrun_review_items"] = review_items
            payload["global_qp_stats"] = qp_payload
            for group_payload, grp in zip(payload["groups"], groups):
                group_payload["coverage_fill_rate"] = round(grp.coverage_fill_rate, 4)
            for segment_payload, seg in zip(payload["segments"], segments):
                group_payload = groups[seg.group_id - 1]
                segment_payload["coverage_fill_rate"] = round(
                    group_payload.coverage_fill_rate, 4
                )
        has_provenance = any(
            isinstance(getattr(seg, "provenance", None), dict) and seg.provenance
            for seg in segments
        )
        if has_provenance:
            for segment_payload, seg in zip(payload["segments"], segments):
                provenance = getattr(seg, "provenance", None)
                if isinstance(provenance, dict) and provenance:
                    segment_payload["provenance"] = dict(provenance)
            for group_payload, grp in zip(payload["groups"], groups):
                utterance_ids: list[Any] = []
                display_cue_ids: list[Any] = []
                for member in grp.segments:
                    provenance = getattr(member, "provenance", None)
                    if not isinstance(provenance, dict):
                        continue
                    utterance_id = provenance.get("utterance_id")
                    if utterance_id is not None and utterance_id not in utterance_ids:
                        utterance_ids.append(utterance_id)
                    cue_ids = provenance.get("display_cue_ids")
                    if isinstance(cue_ids, list):
                        for cue_id in cue_ids:
                            if cue_id not in display_cue_ids:
                                display_cue_ids.append(cue_id)
                if utterance_ids:
                    group_payload["utterance_ids"] = utterance_ids
                if display_cue_ids:
                    group_payload["display_cue_ids"] = display_cue_ids
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
