"""Opt-in L4 acoustic-syntactic utterance builder and L3-B selective conserved display projector.

All L3+L4 default configuration parameters live in ``UtteranceDisplayConfig`` here so
``cli/config.py`` remains untouched and default legacy behavior stays unchanged unless
explicitly opted in.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import json_repair

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.asr.speech_activity import (
    VAD_BOUNDARY_LOOKAHEAD_MS,
    VAD_BOUNDARY_LOOKBACK_MS,
    SpeechActivityTrack,
)
from videocaptioner.core.split.sentence_grouper import (
    _exceeds_limits,
    _extract_skeleton,
    _is_terminal_word,
    _join_words_text,
    _merge_leading_fillers,
    _rule_split_word_group,
    reanchor_breakpoints_to_words,
)
from videocaptioner.core.subtitle.ass_renderer import _scale_ass_style
from videocaptioner.core.subtitle.ass_utils import parse_ass_info, wrap_ass_text
from videocaptioner.core.subtitle.style_manager import load_style
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.core.utils.text_utils import count_words, is_mainly_cjk

logger = setup_logger("utterance_projection")

# Callback signature for L3-B selective bilingual boundary projection.
# Returns either a list of (en_slice, zh_slice) pairs or None to declare non-splittable (fallback_wrap).
BilingualSliceProjector = Callable[
    [ASRDataSeg, List[Tuple[int, int, int]]],
    Optional[List[Tuple[str, str]]],
]


@dataclass
class UtteranceDisplayConfig:
    """Configurable opt-in parameters for L4 utterance grouping and L3-B display projection.

    Candidate thresholds are calibrated from cross-video Verification A / Stage 1 evidence
    and remain fully configurable (never hardcoded per video ID or segment index).
    """

    enabled: bool = False
    vad_pause_ms: int = 250
    vad_boundary_lookback_ms: int = VAD_BOUNDARY_LOOKBACK_MS
    vad_boundary_lookahead_ms: int = VAD_BOUNDARY_LOOKAHEAD_MS
    fallback_word_gap_ms: int = 550
    max_utterance_words_en: int = 32
    max_utterance_chars_cjk: int = 48
    max_utterance_duration_ms: int = 11000
    allow_single_zh_two_en: bool = True
    # Gate-3 anti-flash floor for *projected* aligned slices only. Natural short spoken
    # utterances (e.g. "Right?", "Alright.") pass through 1:1 on the source clock and are
    # explicitly exempt so lip/audio sync stays untouched; their exact count/duration is
    # reported by the offline stats harness rather than silently forced into a merge.
    min_cue_duration_ms: int = 900
    max_zh_cps: float = 12.0
    max_cps_ratio_skew: float = 3.2
    render_style_name: str = "bilingual-clean"
    video_width: int = 1920
    video_height: int = 1080
    enable_llm_projector: bool = True

    def validate(self) -> "UtteranceDisplayConfig":
        if self.vad_pause_ms < 0:
            raise ValueError("vad_pause_ms must be non-negative")
        if self.max_utterance_words_en < 1 or self.max_utterance_chars_cjk < 1:
            raise ValueError("max_utterance_words_en and max_utterance_chars_cjk must be >= 1")
        if self.max_utterance_duration_ms < 1000:
            raise ValueError("max_utterance_duration_ms must be >= 1000")
        if self.min_cue_duration_ms < 0:
            raise ValueError("min_cue_duration_ms must be non-negative")
        if self.max_zh_cps <= 0 or self.max_cps_ratio_skew < 1.0:
            raise ValueError("max_zh_cps must be positive and max_cps_ratio_skew >= 1.0")
        if self.video_width <= 0 or self.video_height <= 0:
            raise ValueError("video_width and video_height must be positive")
        return self


def resolve_utterance_display_config(
    config: Optional[Dict[str, Any]] = None,
    args: Any = None,
) -> UtteranceDisplayConfig:
    """Resolve opt-in L3+L4 settings from config dict / CLI args without modifying ``cli/config.py``."""
    cfg_dict = config if isinstance(config, dict) else {}
    sub_cfg = cfg_dict.get("subtitle", {}) if isinstance(cfg_dict.get("subtitle"), dict) else {}
    top_ud_cfg = (
        cfg_dict.get("utterance_display", {})
        if isinstance(cfg_dict.get("utterance_display"), dict)
        else {}
    )
    sub_ud_cfg = (
        sub_cfg.get("utterance_display", {})
        if isinstance(sub_cfg.get("utterance_display"), dict)
        else {}
    )
    ud_cfg = {**top_ud_cfg, **sub_ud_cfg}
    syn_cfg = cfg_dict.get("synthesize", {}) if isinstance(cfg_dict.get("synthesize"), dict) else {}

    enabled = bool(
        sub_cfg.get("decouple_utterance_display", False)
        or ud_cfg.get("enabled", False)
        or getattr(args, "decouple_utterance_display", False)
    )
    style_name = str(
        ud_cfg.get("render_style_name")
        or getattr(args, "style", None)
        or syn_cfg.get("style")
        or "bilingual-clean"
    )
    return UtteranceDisplayConfig(
        enabled=enabled,
        vad_pause_ms=int(ud_cfg.get("vad_pause_ms", 250)),
        vad_boundary_lookback_ms=int(ud_cfg.get("vad_boundary_lookback_ms", VAD_BOUNDARY_LOOKBACK_MS)),
        vad_boundary_lookahead_ms=int(ud_cfg.get("vad_boundary_lookahead_ms", VAD_BOUNDARY_LOOKAHEAD_MS)),
        fallback_word_gap_ms=int(ud_cfg.get("fallback_word_gap_ms", 550)),
        max_utterance_words_en=int(ud_cfg.get("max_utterance_words_en", 32)),
        max_utterance_chars_cjk=int(ud_cfg.get("max_utterance_chars_cjk", 48)),
        max_utterance_duration_ms=int(ud_cfg.get("max_utterance_duration_ms", 11000)),
        allow_single_zh_two_en=bool(ud_cfg.get("allow_single_zh_two_en", True)),
        min_cue_duration_ms=int(ud_cfg.get("min_cue_duration_ms", 900)),
        max_zh_cps=float(ud_cfg.get("max_zh_cps", 12.0)),
        max_cps_ratio_skew=float(ud_cfg.get("max_cps_ratio_skew", 3.2)),
        render_style_name=style_name,
        video_width=int(ud_cfg.get("video_width", 1920)),
        video_height=int(ud_cfg.get("video_height", 1080)),
        enable_llm_projector=bool(ud_cfg.get("enable_llm_projector", True)),
    ).validate()


def _split_oversized_utterance_words(
    words: List[ASRDataSeg],
    *,
    speech_activity: SpeechActivityTrack,
    config: UtteranceDisplayConfig,
) -> List[List[ASRDataSeg]]:
    """Split an oversized word group preferring internal VAD silences before syntax/rule cuts."""
    if len(words) <= 1 or not _exceeds_limits(
        words,
        config.max_utterance_words_en,
        config.max_utterance_chars_cjk,
        config.max_utterance_duration_ms,
    ):
        return [words]

    # Try cutting at the strongest internal VAD silence near the middle of the group,
    # applying the same leading-dependent/dangling-token guards as normal VAD splits.
    if speech_activity.available and len(words) >= 6:
        lo = max(2, len(words) // 4)
        hi = min(len(words) - 2, (3 * len(words)) // 4)
        best_cut: Optional[int] = None
        best_score = -1.0
        mid = len(words) / 2.0
        for cut in range(lo, hi + 1):
            if _bare_alpha_token(words[cut].text) in _LEADING_DEPENDENT_WORDS:
                continue
            if _bare_alpha_token(words[cut - 1].text) in _DANGLING_FUNCTION_WORDS:
                continue
            sil = speech_activity.boundary_silence_ms(
                words[cut - 1].end_time,
                words[cut].start_time,
                lookback_ms=config.vad_boundary_lookback_ms,
                lookahead_ms=config.vad_boundary_lookahead_ms,
            )
            if sil is not None and sil >= 180:
                balance = 1.0 - abs(cut - mid) / max(mid, 1.0)
                score = float(sil) + balance * 120.0
                if score > best_score:
                    best_score = score
                    best_cut = cut
        if best_cut is not None:
            left = _split_oversized_utterance_words(
                words[:best_cut], speech_activity=speech_activity, config=config
            )
            right = _split_oversized_utterance_words(
                words[best_cut:], speech_activity=speech_activity, config=config
            )
            return left + right

    return _rule_split_word_group(
        words,
        max_words_en=config.max_utterance_words_en,
        max_chars_cjk=config.max_utterance_chars_cjk,
        max_duration_ms=config.max_utterance_duration_ms,
    )


_CLAUSE_PUNCT_END = (",", ";", ":", "，", "；", "：", "—", "–")
_DANGLING_FUNCTION_WORDS = frozenset(
    {
        "a", "an", "the", "of", "to", "in", "on", "at", "for", "with", "by",
        "from", "into", "onto", "about", "between", "through", "without",
        "and", "or", "but", "nor", "so", "yet", "that", "which", "who",
        "whom", "whose", "as", "if", "than", "like", "is", "are", "was",
        "were", "be", "been", "being", "have", "has", "had", "do", "does",
        "did", "will", "would", "can", "could", "should", "may", "might",
        "my", "your", "his", "her", "its", "our", "their", "this", "these",
        "those",
    }
)


# Words that must never be stranded at the start of the next utterance when an
# acoustic pause/hesitation boundary precedes them: articles/determiners,
# possessives, prepositions, auxiliaries/copulas, relative pronouns, the negator,
# object pronouns, and phrasal/deictic particles. Coordinating and subordinating
# clause openers ("and", "but", "so", "because", "if", "when", "as") stay allowed
# because they naturally start utterances after a speaker turn.
_LEADING_DEPENDENT_WORDS = frozenset(
    {
        # articles / determiners
        "a", "an", "the", "this", "that", "these", "those",
        # possessive determiners
        "my", "your", "his", "her", "its", "our", "their",
        # prepositions
        "of", "to", "in", "on", "at", "for", "with", "by", "from", "about", "between",
        "into", "onto", "through", "without", "over", "under", "across", "during",
        "against", "among", "around", "behind", "below", "beneath", "beside", "beyond",
        "despite", "inside", "toward", "towards", "upon", "within",
        # relative pronouns / comparatives
        "which", "who", "whom", "whose", "than",
        # auxiliaries / copulas / negator
        "is", "are", "was", "were", "be", "been", "being", "am",
        "have", "has", "had", "do", "does", "did", "will", "would", "shall",
        "should", "can", "could", "may", "might", "must", "not",
        # object pronouns / phrasal particles / deictic complements
        "them", "me", "him", "us", "it", "out", "up", "off", "down", "back", "away",
        "here", "there",
    }
)


def _bare_alpha_token(text: str) -> str:
    """Lowercase ASCII letters only, used for punctuation-insensitive token guards."""
    return re.sub(r"[^a-zA-Z]+", "", (text or "").strip()).lower()


def _should_split_nonterminal_vad(
    buf: List[ASRDataSeg],
    cur_text: str,
    next_text: str,
    vad_sil: int,
    cfg: UtteranceDisplayConfig,
) -> bool:
    """Guard mid-sentence VAD pauses against stranding fragments or dangling tokens.

    All rules are deterministic and video-agnostic:
    - Never split before a leading dependent word (_LEADING_DEPENDENT_WORDS) so the next
      utterance cannot start with a stranded fragment such as "about ..." or "of ...".
    - Never split after a dangling function word, regardless of pause duration, and never
      emit a non-terminal single-word utterance (genuine one-word turns like "Right?" end
      with terminal punctuation and close through that path).
    - A very long pause (>= 800ms) is a genuine speaker turn/breath once the guards pass.
    - Clause punctuation + VAD pause is a reliable syntactic-acoustic break once buffer has substance.
    - Strong mid-sentence pause (>= 500ms) without punctuation: allow if buffer is not a tiny fragment.
    - Brief hesitation (vad_pause_ms..499ms) without punctuation: only split if buffer is already substantial.
    """
    if vad_sil < cfg.vad_pause_ms:
        return False
    stripped = cur_text.strip()
    bare = _bare_alpha_token(stripped)
    next_bare = _bare_alpha_token(next_text)

    if next_bare in _LEADING_DEPENDENT_WORDS:
        return False
    if bare in _DANGLING_FUNCTION_WORDS:
        return False
    buf_wc = count_words(_join_words_text(buf))
    if len(buf) < 2 or buf_wc < 2:
        return False
    if vad_sil >= 800:
        return True
    buf_dur = buf[-1].end_time - buf[0].start_time
    # Clause punctuation + VAD pause is a reliable syntactic-acoustic break once buffer has substance
    if stripped.endswith(_CLAUSE_PUNCT_END):
        return buf_wc >= 4 and buf_dur >= 1200
    # Strong mid-sentence pause (>= 500ms) without punctuation: allow if buffer is not a tiny fragment
    if vad_sil >= 500:
        return buf_wc >= 4 and buf_dur >= 1200
    # Brief hesitation (vad_pause_ms..499ms) without punctuation: only split if buffer is already substantial
    return buf_wc >= 8 and buf_dur >= 2400


def _last_token(text: str) -> str:
    tokens = text.strip().split()
    return tokens[-1] if tokens else text.strip()


def _first_token(text: str) -> Optional[str]:
    tokens = text.strip().split()
    return tokens[0] if tokens else None


def group_words_to_utterances(
    asr_data: ASRData,
    *,
    speech_activity: Optional[SpeechActivityTrack] = None,
    config: Optional[UtteranceDisplayConfig] = None,
) -> ASRData:
    """L4 acoustic-syntactic utterance grouping preserving 100% source words and VAD pause metadata.

    - Reuses ``SpeechActivityTrack`` full-contiguous-silence boundary pauses when available.
    - Gracefully falls back to word-gap + punctuation + safety-cap rules when VAD is absent,
      leaving ``vad_silence_after_ms=None`` to distinguish unavailable VAD from ``0`` (continuous speech).
    """
    if not asr_data.segments:
        return ASRData([])

    cfg = (config or UtteranceDisplayConfig()).validate()
    track = speech_activity if speech_activity is not None else SpeechActivityTrack.unavailable()

    groups: List[List[ASRDataSeg]] = []
    if asr_data.is_word_timestamp():
        words = list(asr_data.segments)
        macro_chunks: List[List[ASRDataSeg]] = []
        buf: List[ASRDataSeg] = []
        # Parakeet word ends are derived (clamped to the next word start), so one real
        # acoustic silence can overlap several nearby word boundaries. Remember the
        # interval that triggered the last break and never let the same silence cut twice.
        last_split_silence_span: Optional[Tuple[int, int]] = None

        for idx, cur in enumerate(words):
            buf.append(cur)
            nxt = words[idx + 1] if idx + 1 < len(words) else None
            if nxt is None:
                macro_chunks.append(buf)
                buf = []
                break

            is_terminal = _is_terminal_word(cur.text, nxt.text)
            silence_span = track.boundary_silence_span_ms(
                cur.end_time,
                nxt.start_time,
                lookback_ms=cfg.vad_boundary_lookback_ms,
                lookahead_ms=cfg.vad_boundary_lookahead_ms,
            )
            if not track.available:
                vad_sil = None
            else:
                vad_sil = silence_span[0] if silence_span is not None else 0
            current_silence_span = (
                (silence_span[1], silence_span[2]) if silence_span is not None else None
            )
            word_gap = nxt.start_time - cur.end_time

            if is_terminal:
                buf_wc = count_words(_join_words_text(buf))
                if (
                    buf_wc >= 2
                    or (vad_sil is not None and vad_sil >= 180)
                    or word_gap >= 350
                    or cur.text.strip().endswith(("!", "?", "！", "？"))
                ):
                    macro_chunks.append(buf)
                    buf = []
                    last_split_silence_span = None
                    continue

            if vad_sil is not None:
                if (
                    current_silence_span is not None
                    and current_silence_span == last_split_silence_span
                ):
                    continue
                if last_split_silence_span is not None:
                    last_split_silence_span = None
                if _should_split_nonterminal_vad(buf, cur.text, nxt.text, vad_sil, cfg):
                    macro_chunks.append(buf)
                    buf = []
                    last_split_silence_span = current_silence_span
            elif word_gap >= cfg.fallback_word_gap_ms:
                macro_chunks.append(buf)
                buf = []
                last_split_silence_span = None

        if buf:
            macro_chunks.append(buf)

        split_groups: List[List[ASRDataSeg]] = []
        for chunk in macro_chunks:
            split_groups.extend(
                _split_oversized_utterance_words(
                    chunk, speech_activity=track, config=cfg
                )
            )
        groups = _merge_leading_fillers(
            split_groups, max_duration_ms=cfg.max_utterance_duration_ms
        )
    else:
        # Already segmented (e.g. phrase SRT/JSON): merge incomplete clauses up to VAD / safety caps
        segs = list(asr_data.segments)
        cur_grp: List[ASRDataSeg] = []
        for idx, seg in enumerate(segs):
            if cur_grp:
                cand_text = _join_words_text(cur_grp + [seg])
                cand_dur = seg.end_time - cur_grp[0].start_time
                cand_wc = count_words(cand_text)
                wc_limit = (
                    cfg.max_utterance_chars_cjk
                    if is_mainly_cjk(cand_text)
                    else cfg.max_utterance_words_en
                )
                if cand_wc > wc_limit or cand_dur > cfg.max_utterance_duration_ms:
                    groups.append(cur_grp)
                    cur_grp = []

            cur_grp.append(seg)
            if idx == len(segs) - 1:
                groups.append(cur_grp)
                cur_grp = []
                break

            nxt = segs[idx + 1]
            is_terminal = _is_terminal_word(_last_token(seg.text), _first_token(nxt.text))
            vad_sil = track.boundary_silence_ms(
                seg.end_time,
                nxt.start_time,
                lookback_ms=cfg.vad_boundary_lookback_ms,
                lookahead_ms=cfg.vad_boundary_lookahead_ms,
            )
            gap = nxt.start_time - seg.end_time
            should_break = is_terminal or (
                vad_sil >= cfg.vad_pause_ms
                if vad_sil is not None
                else gap >= cfg.fallback_word_gap_ms
            )
            if should_break:
                groups.append(cur_grp)
                cur_grp = []

    utterances: List[ASRDataSeg] = []
    for u_idx, grp in enumerate(groups, 1):
        if not grp:
            continue
        underlying_words = [w for item in grp for w in (item.words if item.words else [item])]
        text = _join_words_text(grp)
        raw_text = _join_words_text(
            [
                ASRDataSeg(
                    item.raw_text or item.text, item.start_time, item.end_time
                )
                for item in grp
            ]
        )
        translated = "".join(item.translated_text.strip() for item in grp if item.translated_text)
        nxt_grp = groups[u_idx] if u_idx < len(groups) else None
        nxt_first = _first_token(_join_words_text(nxt_grp)) if nxt_grp else None
        is_end = _is_terminal_word(_last_token(text), nxt_first)
        if nxt_grp is not None:
            vad_after = track.boundary_silence_ms(
                grp[-1].end_time,
                nxt_grp[0].start_time,
                lookback_ms=cfg.vad_boundary_lookback_ms,
                lookahead_ms=cfg.vad_boundary_lookahead_ms,
            )
        else:
            vad_after = None if not track.available else 0

        utterances.append(
            ASRDataSeg(
                text=text,
                start_time=grp[0].start_time,
                end_time=grp[-1].end_time,
                translated_text=translated,
                raw_text=raw_text or text,
                words=underlying_words,
                utterance_id=f"u_{u_idx:04d}",
                vad_silence_after_ms=vad_after,
                is_sentence_end=is_end,
            )
        )

    # Verify 100% source skeleton conservation across L4 grouping
    in_skel, _ = _extract_skeleton(" ".join(s.text for s in asr_data.segments))
    out_skel, _ = _extract_skeleton(" ".join(u.text for u in utterances))
    if in_skel != out_skel:
        raise ValueError("L4 utterance grouping failed source word conservation check")

    return ASRData(
        utterances,
        metadata={"vad_boundary_policy": track.policy_dict()},
    )


class AssPixelLineCounter:
    """Measure real ASS wrapped line counts using the project's ``ass_utils`` font metrics."""

    def __init__(
        self,
        *,
        style_name: str = "bilingual-clean",
        video_width: int = 1920,
        video_height: int = 1080,
    ):
        self.style_name = style_name
        self.video_width = int(video_width)
        self.video_height = int(video_height)
        style_obj = load_style(style_name, mode="ass") or load_style("default", mode="ass")
        if style_obj is None:
            raise ValueError(f"Could not load ASS style '{style_name}' or fallback 'default'")
        scaled = _scale_ass_style(style_obj.to_ass_string(), self.video_height / 720.0)
        ass_header = (
            f"[Script Info]\nPlayResX: {self.video_width}\nPlayResY: {self.video_height}\n\n"
            f"{scaled}\n\n[Events]\n"
        )
        info = parse_ass_info(ass_header)
        self.zh_style = info.get_style("Default")
        self.en_style = info.get_style("Secondary")
        self.zh_max_width = (
            self.video_width
            - self.zh_style.margin_l
            - self.zh_style.margin_r
            - math.ceil(2 * self.zh_style.outline + abs(self.zh_style.shadow) + 8)
        )
        self.en_max_width = (
            self.video_width
            - self.en_style.margin_l
            - self.en_style.margin_r
            - math.ceil(2 * self.en_style.outline + abs(self.en_style.shadow) + 8)
        )

    @staticmethod
    def _count_for_style(text: str, style: Any, max_width: int) -> int:
        cleaned = text.strip()
        if not cleaned:
            return 0
        wrapped = wrap_ass_text(
            cleaned,
            max_width,
            style.font_name,
            style.font_size,
            style.spacing,
            bold=(style.bold != 0),
            scale_x=style.scale_x,
            italic=(style.italic != 0),
        )
        return len(wrapped.split(r"\N"))

    def count_bilingual_lines(self, zh_text: str, en_text: str) -> Tuple[int, int]:
        return (
            self._count_for_style(zh_text, self.zh_style, self.zh_max_width),
            self._count_for_style(en_text, self.en_style, self.en_max_width),
        )

    @staticmethod
    def needs_projection(
        zh_lines: int, en_lines: int, config: UtteranceDisplayConfig
    ) -> bool:
        """Apply Stage 1 visually-calibrated trigger rule (never mechanically force 1Z+2E into 1+1)."""
        if zh_lines >= 2:
            return True
        if en_lines >= 3:
            return True
        if en_lines == 2 and not config.allow_single_zh_two_en:
            return True
        return False


@dataclass
class SliceValidationResult:
    is_valid: bool
    reason: str
    cues: List[ASRDataSeg]


def _compute_exact_zh_spans(
    full_zh: str, zh_slices: Sequence[str]
) -> Optional[List[Tuple[int, int]]]:
    """Verify exact verbatim conservation of ``full_zh`` and return contiguous ``[start, end)`` spans."""
    spans: List[Tuple[int, int]] = []
    cursor = 0
    n = len(full_zh)

    for raw_piece in zh_slices:
        piece = raw_piece.strip()
        if not piece:
            return None
        while cursor < n and full_zh[cursor].isspace():
            cursor += 1
        span_start = cursor
        for ch in piece:
            if ch.isspace():
                continue
            while cursor < n and full_zh[cursor].isspace():
                cursor += 1
            if cursor >= n or full_zh[cursor] != ch:
                return None
            cursor += 1
        span_end = cursor
        if span_end <= span_start:
            return None
        spans.append((span_start, span_end))

    while cursor < n and full_zh[cursor].isspace():
        cursor += 1
    if cursor != n:
        return None
    return spans


def _anchor_en_slices_to_words(
    utterance: ASRDataSeg,
    en_slices: Sequence[str],
) -> Optional[List[Tuple[int, int]]]:
    """Return contiguous ``[word_start, word_end)`` spans covering ``utterance.words``."""
    words = utterance.words
    if not words or len(words) < len(en_slices):
        return None
    groups = reanchor_breakpoints_to_words(
        words, list(en_slices), min_similarity=0.90
    )
    if groups is not None and len(groups) == len(en_slices):
        spans: List[Tuple[int, int]] = []
        cursor = 0
        for grp in groups:
            if not grp:
                return None
            spans.append((cursor, cursor + len(grp)))
            cursor += len(grp)
        if cursor == len(words):
            return spans

    # Secondary anchor via optimized_word_map when optimizer altered/removed words
    opt_map = utterance.optimized_word_map
    opt_tokens = utterance.text.strip().split()
    if opt_map and len(opt_map) == len(opt_tokens):
        token_pos = 0
        spans = []
        prev_w_end = 0
        for idx, piece in enumerate(en_slices):
            piece_toks = piece.strip().split()
            if not piece_toks or token_pos + len(piece_toks) > len(opt_tokens):
                return None
            w_start = prev_w_end
            if idx == len(en_slices) - 1:
                w_end = len(words)
            else:
                w_end = opt_map[token_pos + len(piece_toks) - 1][1]
                w_end = max(w_start + 1, min(len(words) - (len(en_slices) - 1 - idx), w_end))
            spans.append((w_start, w_end))
            prev_w_end = w_end
            token_pos += len(piece_toks)
        if token_pos == len(opt_tokens) and prev_w_end == len(words):
            return spans
    return None


def validate_and_anchor_bilingual_slices(
    utterance: ASRDataSeg,
    slices: Sequence[Tuple[str, str]],
    *,
    config: UtteranceDisplayConfig,
    source_origin: str = "bilingual_projector",
) -> SliceValidationResult:
    """Apply the 3 deterministic hard gates for L3-B conserved display projection.

    Gate 3's anti-flash floor (``min_cue_duration_ms``) and reading-speed/skew sanity
    apply to *projected slices* only. Natural short spoken utterances never enter this
    function; they pass through 1:1 in ``project_utterances_to_display_cues`` with source
    timing intact and are reported as explicitly exempt short cues.
    """
    if len(slices) < 2:
        return SliceValidationResult(False, "fewer_than_two_slices", [])

    en_slices = [str(en).strip() for en, _ in slices]
    zh_slices = [str(zh).strip() for _, zh in slices]
    if any(not e for e in en_slices) or any(not z for z in zh_slices):
        return SliceValidationResult(False, "empty_slice", [])

    # Gate 1: Exact verbatim Chinese conservation + exact char spans
    zh_spans = _compute_exact_zh_spans(utterance.translated_text, zh_slices)
    if zh_spans is None:
        return SliceValidationResult(False, "zh_conservation_failed", [])

    # Gate 2: Exact English NFKD skeleton conservation + monotonic word anchoring
    orig_en_skel, _ = _extract_skeleton(utterance.text)
    joined_en_skel, _ = _extract_skeleton(" ".join(en_slices))
    if orig_en_skel != joined_en_skel:
        return SliceValidationResult(False, "en_skeleton_conservation_failed", [])

    word_spans = _anchor_en_slices_to_words(utterance, en_slices)
    if word_spans is None or utterance.words is None:
        return SliceValidationResult(False, "word_anchor_failed", [])

    cues: List[ASRDataSeg] = []
    prev_end_ms = utterance.start_time
    cps_values: List[float] = []

    for idx, (en_s, (w_lo, w_hi), (z_lo, z_hi)) in enumerate(
        zip(en_slices, word_spans, zh_spans)
    ):
        part_words = utterance.words[w_lo:w_hi]
        if not part_words:
            return SliceValidationResult(False, "empty_word_span", [])
        s_ms = utterance.start_time if idx == 0 else max(prev_end_ms, part_words[0].start_time)
        e_ms = utterance.end_time if idx == len(en_slices) - 1 else min(utterance.end_time, part_words[-1].end_time)
        if e_ms <= s_ms:
            return SliceValidationResult(False, "non_monotonic_timing", [])
        dur_ms = e_ms - s_ms

        # Gate 3: Anti-flash & reading speed / skew sanity
        if dur_ms < config.min_cue_duration_ms:
            return SliceValidationResult(False, f"short_flash_{dur_ms}ms", [])

        exact_zh = utterance.translated_text[z_lo:z_hi]
        zh_len = len(re.sub(r"\s+", "", exact_zh))
        cps = zh_len / (dur_ms / 1000.0)
        if cps > config.max_zh_cps:
            return SliceValidationResult(False, f"zh_cps_exceeded_{cps:.2f}", [])
        cps_values.append(cps)

        prev_end_ms = e_ms
        cues.append(
            ASRDataSeg(
                text=en_s,
                start_time=s_ms,
                end_time=e_ms,
                translated_text=exact_zh,
                words=list(part_words),
                utterance_id=utterance.utterance_id,
                projection="aligned_slice",
                source_origin=source_origin,
                word_span=(w_lo, w_hi),
                zh_char_span=(z_lo, z_hi),
            )
        )

    min_cps = max(min(cps_values), 0.5)
    max_cps = max(cps_values)
    if max_cps / min_cps > config.max_cps_ratio_skew:
        return SliceValidationResult(
            False, f"cps_skew_exceeded_{max_cps / min_cps:.2f}", []
        )

    return SliceValidationResult(True, "ok", cues)


def make_llm_bilingual_projector(model: str) -> BilingualSliceProjector:
    """Create an opt-in LLM boundary-only projector (never rewrites or retranslates)."""
    from videocaptioner.core.llm.client import call_llm

    system_prompt = (
        "You are a strict bilingual subtitle boundary marker. "
        "Given an immutable English utterance (`en`) and its immutable Chinese translation (`zh`), "
        "decide whether they can be split into 2 or 3 aligned bilingual display slices WITHOUT "
        "changing, adding, deleting, or reordering a single word or character in either `en` or `zh`.\n"
        "Rules:\n"
        "1. NEVER rewrite, paraphrase, or retranslate. Concatenating all `en` slices must match `en` verbatim; "
        "concatenating all `zh` slices must match `zh` verbatim.\n"
        "2. If strong English-Chinese syntactic inversion (e.g., `between A and B` -> `A与B之间有什么区别`, "
        "or long reversed relative clauses) makes monotonic bilingual slicing semantically misaligned, "
        'output ONLY: {"splittable": false, "reason": "strong_inversion"}.\n'
        '3. Otherwise output ONLY JSON: {"splittable": true, "slices": [{"en": "...", "zh": "..."}, ...]}.'
    )

    def _project(
        utterance: ASRDataSeg,
        internal_silences: List[Tuple[int, int, int]],
    ) -> Optional[List[Tuple[str, str]]]:
        payload: Dict[str, Any] = {
            "en": utterance.text,
            "zh": utterance.translated_text,
            "duration_ms": max(0, utterance.end_time - utterance.start_time),
        }
        if internal_silences:
            payload["internal_vad_pauses_ms"] = [
                {"start_ms": s, "end_ms": e, "duration_ms": d}
                for s, e, d in internal_silences
            ]
        response = call_llm(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            model=model,
            temperature=0.0,
        )
        raw = (response.choices[0].message.content or "").strip()
        if not raw:
            return None
        parsed = json_repair.loads(raw)
        if not isinstance(parsed, dict) or not parsed.get("splittable"):
            return None
        raw_slices = parsed.get("slices")
        if not isinstance(raw_slices, list):
            return None
        out: List[Tuple[str, str]] = []
        for item in raw_slices:
            if not isinstance(item, dict):
                return None
            en_s = item.get("en")
            zh_s = item.get("zh")
            if not isinstance(en_s, str) or not isinstance(zh_s, str):
                return None
            out.append((en_s, zh_s))
        return out if len(out) >= 2 else None

    return _project


def _build_whole_utterance_cue(
    utterance: ASRDataSeg,
    *,
    cue_id: str,
    projection: str,
    source_origin: str,
) -> ASRDataSeg:
    w_len = len(utterance.words) if utterance.words is not None else None
    zh_len = len(utterance.translated_text) if utterance.translated_text else None
    return ASRDataSeg(
        text=utterance.text,
        start_time=utterance.start_time,
        end_time=utterance.end_time,
        translated_text=utterance.translated_text,
        raw_text=utterance.raw_text,
        words=list(utterance.words) if utterance.words is not None else None,
        utterance_id=utterance.utterance_id,
        cue_id=cue_id,
        projection=projection,
        source_origin=source_origin,
        word_span=(0, w_len) if w_len is not None and w_len > 0 else None,
        zh_char_span=(0, zh_len) if zh_len is not None and zh_len > 0 else None,
    )


def project_utterances_to_display_cues(
    asr_data: ASRData,
    *,
    config: Optional[UtteranceDisplayConfig] = None,
    speech_activity: Optional[SpeechActivityTrack] = None,
    projector: Optional[BilingualSliceProjector] = None,
    llm_model: Optional[str] = None,
    line_counter: Optional[AssPixelLineCounter] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> ASRData:
    """L3-B selective conserved display projection returning a ``schema_version=2`` ``ASRData``.

    - Short/clean utterances (including ``1Z + 2E`` when ``allow_single_zh_two_en=True``)
      pass through 1:1 untouched (``projection="passthrough"``). Natural short utterances
      whose duration is below ``min_cue_duration_ms`` are explicitly exempt from Gate 3:
      they keep exact source timing instead of being stretched or merged across speakers.
    - Oversized utterances invoke ``projector`` (or an opt-in LLM boundary projector when
      ``llm_model`` is given) and pass through the 3 deterministic hard gates.
    - Any strong-inversion decline, exception, or gate failure reliably falls back to
      ``projection="fallback_wrap"`` (verbatim whole utterance, zero misalignment, zero rewrite).
    """
    cfg = (config or UtteranceDisplayConfig()).validate()
    track = speech_activity if speech_activity is not None else SpeechActivityTrack.unavailable()
    counter = line_counter or AssPixelLineCounter(
        style_name=cfg.render_style_name,
        video_width=cfg.video_width,
        video_height=cfg.video_height,
    )

    active_projector = projector
    projector_origin = "custom_bilingual_projector"
    if active_projector is None and llm_model and cfg.enable_llm_projector:
        active_projector = make_llm_bilingual_projector(llm_model)
        projector_origin = "llm_bilingual_projector"

    utterances: List[ASRDataSeg] = []
    display_cues: List[ASRDataSeg] = []
    cue_counter = 1

    for u_idx, seg in enumerate(asr_data.segments, 1):
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Display projection cancelled")

        uid = seg.utterance_id or f"u_{u_idx:04d}"
        utt = ASRDataSeg(
            text=seg.text,
            start_time=seg.start_time,
            end_time=seg.end_time,
            translated_text=seg.translated_text,
            raw_text=seg.raw_text or seg.text,
            words=list(seg.words) if seg.words is not None else None,
            utterance_id=uid,
            vad_silence_after_ms=seg.vad_silence_after_ms,
            is_sentence_end=seg.is_sentence_end,
            optimized_word_map=(
                list(seg.optimized_word_map) if seg.optimized_word_map is not None else None
            ),
        )

        if not utt.translated_text.strip():
            utt.projection = "passthrough"
            utterances.append(utt)
            display_cues.append(
                _build_whole_utterance_cue(
                    utt,
                    cue_id=f"c_{cue_counter:04d}",
                    projection="passthrough",
                    source_origin="utterance_passthrough",
                )
            )
            cue_counter += 1
            continue

        zh_lines, en_lines = counter.count_bilingual_lines(utt.translated_text, utt.text)
        if not counter.needs_projection(zh_lines, en_lines, cfg):
            utt.projection = "passthrough"
            utterances.append(utt)
            display_cues.append(
                _build_whole_utterance_cue(
                    utt,
                    cue_id=f"c_{cue_counter:04d}",
                    projection="passthrough",
                    source_origin="utterance_passthrough",
                )
            )
            cue_counter += 1
            continue

        # Oversized utterance -> selective L3-B projection with strict fallback_wrap
        projected_cues: Optional[List[ASRDataSeg]] = None
        if active_projector is not None:
            internal_sils = track.internal_silences_ms(utt.start_time, utt.end_time)
            try:
                candidate = active_projector(utt, internal_sils)
            except Exception as exc:
                logger.warning("L3-B projector failed for %s (%s); falling back to fallback_wrap", uid, exc)
                candidate = None
            if candidate:
                validation = validate_and_anchor_bilingual_slices(
                    utt,
                    candidate,
                    config=cfg,
                    source_origin=projector_origin,
                )
                if validation.is_valid:
                    projected_cues = validation.cues
                else:
                    logger.info(
                        "L3-B validation rejected %s (%s); falling back to fallback_wrap",
                        uid,
                        validation.reason,
                    )

        if projected_cues:
            utt.projection = "aligned_slice"
            utterances.append(utt)
            for cue in projected_cues:
                cue.cue_id = f"c_{cue_counter:04d}"
                cue.utterance_id = uid
                display_cues.append(cue)
                cue_counter += 1
        else:
            utt.projection = "fallback_wrap"
            utterances.append(utt)
            display_cues.append(
                _build_whole_utterance_cue(
                    utt,
                    cue_id=f"c_{cue_counter:04d}",
                    projection="fallback_wrap",
                    source_origin="fallback_wrap",
                )
            )
            cue_counter += 1

    meta = dict(asr_data.metadata)
    if "vad_boundary_policy" not in meta:
        meta["vad_boundary_policy"] = track.policy_dict()
    meta["projection_config"] = asdict(cfg)
    return ASRData(
        display_cues,
        utterances=utterances,
        schema_version=2,
        metadata=meta,
    )
