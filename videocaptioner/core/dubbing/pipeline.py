"""End-to-end subtitle dubbing pipeline with phrase grouping and synced subtitle output."""

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from videocaptioner.core.speech import (
    SpeechProviderConfig,
    SynthesisRequest,
    create_speech_synthesizer,
)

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

_OPEN_END_CHARS = set("的得地从在把被向对给往于和与及或而但并里上中下们着过是让用将由按比到去来")
_PUNC_END = tuple("，。！？；：、—…,.!?;:-")
_SENTENCE_END = (".", "?", "!", "。", "！", "？")
_CLAUSE_END = (".", "?", "!", ",", ";", ":", "—", "--", "，", "。", "！", "？", "；", "：")


def _spoken_units(text: str) -> float:
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    latin_words = len(re.findall(r"[A-Za-z0-9]+", text))
    return cjk + latin_words * 1.5


def _join_spoken_clauses(left: str, right: str, source_left: str) -> str:
    left_s = left.strip()
    right_s = right.strip()
    if not left_s:
        return right_s
    if not right_s:
        return left_s
    if left_s.endswith(_PUNC_END):
        return left_s + right_s

    src_s = source_left.strip()
    is_cjk = bool(re.search(r"[\u4e00-\u9fff]", left_s + right_s))
    comma = "，" if is_cjk else ", "
    dash = "——" if is_cjk else " — "

    if src_s.endswith((",", ";", ":")):
        return left_s + comma + right_s
    if src_s.endswith(("—", "--")):
        return left_s + dash + right_s
    if is_cjk:
        if left_s[-1] in _OPEN_END_CHARS or _spoken_units(left_s) <= 4.5:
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


class DubbingPipeline:
    """Create a dubbed audio track, synced subtitle track, and optional muxed video."""

    def __init__(self, config: DubbingConfig):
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
                cb(10 + int(completed / total_groups * 70), f"synthesizing {completed}/{total_groups}")

        groups = [grp for grp in ordered_groups if grp is not None]

        cb(82, "scheduling and fitting phrase groups")
        warnings = self._schedule_and_fit_groups(groups, work)

        timeline_items = [(grp.fitted_path, grp.actual_start_ms) for grp in groups]
        duration_ms = max(
            max(seg.end_ms for seg in segments),
            max(grp.actual_end_ms for grp in groups),
        )

        cb(88, "assembling audio")
        create_timeline_audio(
            timeline_items,
            str(out_audio),
            duration_ms,
            volume=self.config.dubbed_audio_volume,
        )

        synced_srt_path = out_audio.with_suffix(".srt")
        self._write_synced_srt(segments, synced_srt_path)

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
                original_audio_volume=self.config.original_audio_volume,
                dubbed_audio_volume=1.0,
            )
            out_video = Path(output_video_path)

        self._write_report(out_audio.with_suffix(".dubbing.json"), segments, groups, warnings)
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
            return [
                self._finalize_group(gid, [seg])
                for gid, seg in enumerate(segments, 1)
            ]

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
            if (
                not self._same_voice_identity(seg, nxt)
                or gap >= 350
                or boundary_ref.endswith(_CLAUSE_END)
                or seg.text_for_tts.strip().endswith(_CLAUSE_END)
                or run_span > 7500
            ):
                clause_runs.append(cur_run)
                cur_run = []

        # Level 2: Merge adjacent clause runs within the same sentence up to bounded span/units
        raw_groups: list[list[DubbingSegment]] = []
        cur_grp: list[DubbingSegment] = []
        max_dur = max(1500, self.config.max_group_duration_ms)

        for run in clause_runs:
            if not cur_grp:
                cur_grp = list(run)
                continue

            prev_last = cur_grp[-1]
            run_first = run[0]
            gap = run_first.start_ms - prev_last.end_ms
            prev_ref = (prev_last.source_text or prev_last.text_for_tts).strip()
            combined_span = run[-1].end_ms - cur_grp[0].start_ms
            combined_units = sum(_spoken_units(x.text_for_tts) for x in cur_grp) + sum(
                _spoken_units(x.text_for_tts) for x in run
            )
            run_dur = run[-1].end_ms - run[0].start_ms
            run_end_ref = (run[-1].source_text or run[-1].text_for_tts).strip()
            is_short_closer = run_end_ref.endswith(_SENTENCE_END) and run_dur <= 1200

            allowed_span = max_dur + 800 if is_short_closer else max_dur
            allowed_units = 40.0 if is_short_closer else 35.0

            if (
                not self._same_voice_identity(prev_last, run_first)
                or gap >= 350
                or prev_ref.endswith(_SENTENCE_END)
                or prev_last.text_for_tts.strip().endswith(_SENTENCE_END)
                or combined_span > allowed_span
                or combined_units > allowed_units
            ):
                raw_groups.append(cur_grp)
                cur_grp = list(run)
            else:
                cur_grp.extend(run)

        if cur_grp:
            raw_groups.append(cur_grp)

        return [
            self._finalize_group(gid, grp_segs)
            for gid, grp_segs in enumerate(raw_groups, 1)
        ]

    @staticmethod
    def _finalize_group(gid: int, grp_segs: list[DubbingSegment]) -> _PhraseGroup:
        char_spans: list[tuple[int, int]] = []
        cur_text = ""
        for idx_in_g, seg in enumerate(grp_segs):
            piece = seg.text_for_tts.strip()
            if idx_in_g == 0:
                cur_text = piece
                char_spans.append((0, len(cur_text)))
            else:
                prev_seg = grp_segs[idx_in_g - 1]
                cur_text = _join_spoken_clauses(
                    cur_text, piece, prev_seg.source_text or prev_seg.text_for_tts
                )
                char_spans.append((len(cur_text) - len(piece), len(cur_text)))

        if len(grp_segs) > 1 and not cur_text.endswith(_PUNC_END):
            if re.search(r"[\u4e00-\u9fff]", cur_text):
                cur_text += "。"

        return _PhraseGroup(
            group_id=gid,
            segments=grp_segs,
            tts_text=cur_text,
            char_spans=char_spans,
            start_ms=grp_segs[0].start_ms,
            end_ms=grp_segs[-1].end_ms,
        )

    def _synthesize_and_trim_group(self, group: _PhraseGroup, work: Path) -> _PhraseGroup:
        rep_seg = group.segments[0]
        cache_hash = self._raw_cache_key(group.tts_text, rep_seg)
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

        if not reusable_raw:
            synth_res = self._synthesize_once_with_error_recovery(group.tts_text, rep_seg, raw_path)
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
        self, text: str, rep_seg: DubbingSegment, raw_path: Path
    ):
        """Synthesize raw audio without duration-based re-requests; retry once only on transport/empty errors."""
        last_exc: Exception | None = None
        for attempt in range(2):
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
                    )
                )
                out_file = Path(result.output_path)
                if not self._valid_decodable_audio(out_file):
                    raise ValueError(f"Synthesized audio is empty or undecodable: {out_file}")
                return result
            except Exception as exc:
                last_exc = exc
                if attempt == 1:
                    raise
        assert last_exc is not None
        raise last_exc

    def _schedule_and_fit_groups(self, groups: list[_PhraseGroup], work: Path) -> list[str]:
        warnings: list[str] = []
        if not groups:
            return warnings

        n = len(groups)
        nominal_timeline_end = max(g.end_ms for g in groups)
        breath_gap_ms = max(25, self.config.min_inter_group_gap_ms)
        tight_gap_ms = min(65, breath_gap_ms)
        max_early_ms = min(180, self.config.max_shift_ms)
        max_push_ms = max(0, self.config.max_shift_ms)

        # Single-pass exact scheduling using real post-atempo durations (eliminates cumulative cursor drift)
        actual_cursor = 0
        for i, grp in enumerate(groups):
            nom_s = grp.start_ms
            nom_e = grp.end_ms
            next_nom_s = groups[i + 1].start_ms if i + 1 < n else nominal_timeline_end

            earliest_s = max(actual_cursor, max(0, nom_s - max_early_ms))
            placed_s = max(actual_cursor, nom_s)
            if grp.trimmed_duration_ms > max(0, nom_e - nom_s) and earliest_s < nom_s:
                borrow = min(nom_s - earliest_s, grp.trimmed_duration_ms - (nom_e - nom_s))
                placed_s = nom_s - borrow

            # Reserve inter-sentence breath without causing snowballing drift on back-to-back cues
            source_pause = max(0, next_nom_s - nom_e)
            req_gap = breath_gap_ms if source_pause >= breath_gap_ms else (tight_gap_ms if i < n - 1 else 0)

            if self.config.fit_mode == "none" or nom_e <= nom_s:
                factor = 1.0
            else:
                if i == n - 1:
                    natural_end = nominal_timeline_end
                    hard_ceil = nominal_timeline_end
                else:
                    natural_end = max(placed_s + 100, next_nom_s - req_gap)
                    hard_ceil = min(
                        nominal_timeline_end - 80,
                        max(natural_end, nom_e + max_push_ms - req_gap),
                    )
                avail_natural = max(100, natural_end - placed_s)
                avail_push = max(avail_natural, hard_ceil - placed_s)

                if grp.trimmed_duration_ms <= avail_natural:
                    factor = 1.0
                else:
                    comfort_cap = min(1.22, self.config.max_speed)
                    req_natural = grp.trimmed_duration_ms / avail_natural
                    if req_natural <= comfort_cap:
                        factor = req_natural
                    else:
                        req_push = grp.trimmed_duration_ms / avail_push
                        factor = min(self.config.max_speed, max(comfort_cap, req_push))

            grp.placed_start_ms = int(placed_s)
            grp.speed_factor = round(factor, 4)

            if self.config.fit_mode == "none" or abs(grp.speed_factor - 1.0) < 0.005:
                grp.speed_factor = 1.0
                grp.fitted_path = grp.trimmed_path
            else:
                fit_hash = hashlib.sha256(
                    f"{grp.trimmed_path}|{grp.speed_factor:.4f}".encode("utf-8")
                ).hexdigest()[:12]
                fit_path = work / f"fit_{grp.group_id:04d}_{fit_hash}.wav"
                change_tempo(grp.trimmed_path, str(fit_path), grp.speed_factor)
                grp.fitted_path = str(fit_path)

            grp.fitted_duration_ms = get_audio_duration_ms(grp.fitted_path)
            # Guard final group against atempo frame-rounding past nominal_timeline_end
            if (
                i == n - 1
                and self.config.fit_mode == "tempo"
                and placed_s + grp.fitted_duration_ms > nominal_timeline_end
                and grp.speed_factor < self.config.max_speed
            ):
                needed = min(
                    self.config.max_speed,
                    grp.trimmed_duration_ms / max(80, nominal_timeline_end - placed_s - 15),
                )
                grp.speed_factor = round(needed, 4)
                fit_path = work / f"fit_{grp.group_id:04d}_endguard.wav"
                change_tempo(grp.trimmed_path, str(fit_path), grp.speed_factor)
                grp.fitted_path = str(fit_path)
                grp.fitted_duration_ms = get_audio_duration_ms(grp.fitted_path)

            grp.actual_start_ms = int(placed_s)
            grp.actual_end_ms = grp.actual_start_ms + grp.fitted_duration_ms
            actual_cursor = grp.actual_end_ms + (req_gap if i < n - 1 else 0)

            overflow_ms = grp.actual_end_ms - grp.end_ms
            if overflow_ms > max(80, self.config.max_shift_ms):
                warn_msg = (
                    f"group {grp.group_id} (segments {grp.segments[0].index}-{grp.segments[-1].index}) "
                    f"exceeds nominal window by {overflow_ms} ms"
                )
                grp.warning = warn_msg
                warnings.append(warn_msg)

            self._assign_segment_timings(grp)

        # Prevent cross-group display subtitle overlap
        all_segs = [seg for grp in groups for seg in grp.segments]
        for idx in range(len(all_segs) - 1):
            cur_seg = all_segs[idx]
            nxt_seg = all_segs[idx + 1]
            if cur_seg.dubbed_end_ms > nxt_seg.dubbed_start_ms - 10:
                cur_seg.dubbed_end_ms = max(
                    cur_seg.dubbed_start_ms + 120, nxt_seg.dubbed_start_ms - 10
                )

        return warnings

    @staticmethod
    def _assign_segment_timings(grp: _PhraseGroup) -> None:
        placed_s = grp.actual_start_ms
        actual_e = grp.actual_end_ms
        trim_s = grp.trim_start_ms
        speed = max(0.1, grp.speed_factor)
        tts_text = grp.tts_text

        for seg in grp.segments:
            seg.group_id = grp.group_id
            seg.synthesized_path = grp.raw_path
            seg.fitted_path = grp.fitted_path
            seg.synthesized_duration_ms = grp.raw_duration_ms
            seg.fitted_duration_ms = grp.fitted_duration_ms
            seg.speed_factor = grp.speed_factor
            seg.warning = grp.warning

        if len(grp.segments) == 1:
            seg = grp.segments[0]
            seg.dubbed_start_ms = placed_s
            seg.dubbed_end_ms = max(placed_s + 1, actual_e)
            seg.boundary_source = "group_exact"
            return

        def raw_to_final(raw_ms: float) -> int:
            mapped = placed_s + max(0.0, raw_ms - trim_s) / speed
            return int(round(min(actual_e, max(placed_s, mapped))))

        char_start_raw: list[Optional[float]] = [None] * len(tts_text)
        char_end_raw: list[Optional[float]] = [None] * len(tts_text)
        search_pos = 0
        for wb in grp.word_boundaries:
            tok = str(wb.get("text", ""))
            if not tok:
                continue
            pos = tts_text.find(tok, search_pos)
            if pos == -1:
                pos = tts_text.lower().find(tok.lower(), search_pos)
            if pos != -1:
                w_s = float(wb.get("offset_ms", 0.0))
                w_e = w_s + float(wb.get("duration_ms", 0.0))
                tok_len = max(1, len(tok))
                for p in range(pos, min(len(tts_text), pos + len(tok))):
                    char_start_raw[p] = w_s + (w_e - w_s) * ((p - pos) / tok_len)
                    char_end_raw[p] = w_s + (w_e - w_s) * ((p - pos + 1) / tok_len)
                search_pos = pos + len(tok)

        total_chars = max(1, len(tts_text))
        for k, (seg, (cs, ce)) in enumerate(zip(grp.segments, grp.char_spans)):
            valid_s: list[float] = []
            for p in range(cs, min(ce, len(char_start_raw))):
                val_s = char_start_raw[p]
                if val_s is not None:
                    valid_s.append(val_s)
            valid_e: list[float] = []
            for p in range(cs, min(ce, len(char_end_raw))):
                val_e = char_end_raw[p]
                if val_e is not None:
                    valid_e.append(val_e)
            if valid_s and valid_e:
                s_ms = placed_s if k == 0 else raw_to_final(valid_s[0])
                e_ms = actual_e if k == len(grp.segments) - 1 else raw_to_final(valid_e[-1])
                seg.boundary_source = "edge_word_boundary"
            else:
                ratio_s = cs / total_chars
                ratio_e = ce / total_chars
                s_ms = int(round(placed_s + (actual_e - placed_s) * ratio_s))
                e_ms = int(round(placed_s + (actual_e - placed_s) * ratio_e))
                seg.boundary_source = "char_proportional_estimate"
            seg.dubbed_start_ms = s_ms
            seg.dubbed_end_ms = max(s_ms + 120, e_ms)

        for k in range(len(grp.segments) - 1):
            cur_s = grp.segments[k]
            nxt_s = grp.segments[k + 1]
            if cur_s.dubbed_end_ms > nxt_s.dubbed_start_ms:
                cur_s.dubbed_end_ms = max(cur_s.dubbed_start_ms + 80, nxt_s.dubbed_start_ms)
            elif nxt_s.dubbed_start_ms - cur_s.dubbed_end_ms < 150:
                cur_s.dubbed_end_ms = nxt_s.dubbed_start_ms

    @staticmethod
    def _write_synced_srt(segments: list[DubbingSegment], out_srt: Path) -> None:
        lines: list[str] = []
        for idx, seg in enumerate(segments, 1):
            lines.append(str(idx))
            lines.append(
                f"{_ms_to_srt_time(seg.dubbed_start_ms)} --> {_ms_to_srt_time(seg.dubbed_end_ms)}"
            )
            lines.append(seg.text_for_tts)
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

    def _raw_cache_key(self, text: str, segment: DubbingSegment) -> str:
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
    ) -> None:
        payload = {
            "provider": self.config.provider,
            "model": self.config.model,
            "voice": self.config.voice,
            "speed": self.config.speed,
            "fit_mode": self.config.fit_mode,
            "max_speed": self.config.max_speed,
            "merge_phrases": self.config.merge_phrases,
            "trim_silence": self.config.trim_silence,
            "group_count": len(groups),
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
                    "warning": seg.warning,
                }
                for seg in segments
            ],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
