"""End-to-end subtitle dubbing pipeline with phrase grouping and synced subtitle output."""

import hashlib
import json
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Literal, Optional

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
from .models import DubbingConfig, DubbingResult, DubbingSegment, SpeakerProfile
from .rewriter import rewrite_segments_if_needed
from .subtitle_parser import load_dubbing_segments

ProgressCallback = Callable[[int, str], None]

_OPEN_END_CHARS = set("的得从在把被向给往于和与及或而但并让将由按比")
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

        groups = self._build_phrase_groups(segments)
        total_groups = len(groups)
        workers = max(1, min(self.config.tts_workers, len(segments)))

        completed = 0
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_pos = {
                executor.submit(self._synthesize_and_trim_group, grp, work): pos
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

        for grp in groups:
            grp.initial_trimmed_duration_ms = grp.trimmed_duration_ms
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

    def _build_phrase_groups(self, segments: list[DubbingSegment]) -> list[_PhraseGroup]:
        if not self.config.merge_phrases or len(segments) <= 1:
            return [self._finalize_group(gid, [seg]) for gid, seg in enumerate(segments, 1)]

        max_dur = max(1500, self.config.max_group_duration_ms)
        continuation_span = max(max_dur, min(12000, max_dur * 2))

        # Level 1: Build atomic clause runs so mid-clause breaks are never split
        clause_runs: list[list[DubbingSegment]] = []
        cur_run: list[DubbingSegment] = []
        for idx, seg in enumerate(segments):
            cur_run.append(seg)
            if idx == len(segments) - 1:
                clause_runs.append(cur_run)
                break
            nxt = segments[idx + 1]
            gap = nxt.start_ms - seg.end_ms
            run_span = nxt.end_ms - cur_run[0].start_ms
            boundary_ref = (seg.source_text or seg.text_for_tts).strip()
            run_limit = max(7500, continuation_span) if seg.source_text else 7500
            if (
                not self._same_voice_identity(seg, nxt)
                or gap >= 350
                or _ends_with_clause_punct(boundary_ref)
                or (not seg.source_text and _ends_with_clause_punct(seg.text_for_tts))
                or ending_punctuation(seg.text_for_tts) in {"?", "!", "？", "！"}
                or run_span > run_limit
                or sum(_spoken_units(s.text_for_tts) for s in cur_run + [nxt]) > 70
            ):
                clause_runs.append(cur_run)
                cur_run = []

        # Level 2: Merge adjacent clause runs within the same sentence up to bounded span/units
        raw_groups: list[list[DubbingSegment]] = []
        cur_grp: list[DubbingSegment] = []

        for run in clause_runs:
            if not cur_grp:
                cur_grp = list(run)
                continue

            prev_last = cur_grp[-1]
            run_first = run[0]
            gap = run_first.start_ms - prev_last.end_ms
            combined_span = run[-1].end_ms - cur_grp[0].start_ms
            combined_units = sum(_spoken_units(x.text_for_tts) for x in cur_grp) + sum(
                _spoken_units(x.text_for_tts) for x in run
            )
            run_dur = run[-1].end_ms - run[0].start_ms
            run_end_ref = (run[-1].source_text or run[-1].text_for_tts).strip()
            is_short_closer = (
                _ends_with_sentence_punct(run_end_ref)
                or _ends_with_sentence_punct(run[-1].text_for_tts)
            ) and run_dur <= 1200

            allowed_span = max_dur + 800 if is_short_closer else max_dur
            allowed_units = 40.0 if is_short_closer else 35.0
            if prev_last.source_text and not _source_sentence_ends(prev_last):
                allowed_span = max(allowed_span, continuation_span)
                allowed_units = 70.0

            if (
                not self._same_voice_identity(prev_last, run_first)
                or gap >= 350
                or _source_sentence_ends(prev_last)
                or combined_span > allowed_span
                or combined_units > allowed_units
            ):
                raw_groups.append(cur_grp)
                cur_grp = list(run)
            else:
                cur_grp.extend(run)

        if cur_grp:
            raw_groups.append(cur_grp)

        return [self._finalize_group(gid, grp_segs) for gid, grp_segs in enumerate(raw_groups, 1)]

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

    def _fit_group_audio(
        self, grp: _PhraseGroup, plan: _GroupPlan, work: Path, tail_budget_ms: Optional[int],
    ) -> tuple[str, int, float]:
        """Fit using measured durations; neither native rate nor frame rounding may exceed the cap."""
        baseline_ms = grp.initial_trimmed_duration_ms or grp.trimmed_duration_ms
        minimum_ms = _minimum_fitted_duration_ms(baseline_ms, self.config.max_speed)
        if grp.trimmed_duration_ms < minimum_ms or (tail_budget_ms is not None and minimum_ms > tail_budget_ms):
            raise ValueError(
                f"group {grp.group_id} cannot fit the final timeline at the hard speed limit "
                f"{self.config.max_speed:.2f}x without truncation"
            )
        max_atempo = math.floor(grp.trimmed_duration_ms / max(1, minimum_ms) * 10000) / 10000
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
            if measured_ms >= minimum_ms and (tail_budget_ms is None or measured_ms <= tail_budget_ms):
                return fitted_path, measured_ms, speed
            if speed == 1.0:
                break
            if measured_ms < minimum_ms:
                corrected = math.floor(speed * measured_ms / max(1, minimum_ms) * 10000) / 10000
            else:
                assert tail_budget_ms is not None
                corrected = math.ceil(speed * measured_ms / max(1, tail_budget_ms) * 10000) / 10000
            corrected = max(1.0, min(max_atempo, corrected))
            if corrected == speed:
                break
            speed = corrected

        # The unchanged native/original audio is a safe fallback when no tail budget is at risk.
        if tail_budget_ms is None and grp.trimmed_duration_ms >= minimum_ms:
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
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
