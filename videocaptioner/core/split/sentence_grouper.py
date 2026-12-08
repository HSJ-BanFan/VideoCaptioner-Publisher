"""Sentence-first word grouper, skeleton re-anchoring, and balanced Chinese display splitter.

Provides three offline-testable pure-logic responsibilities for the V1.3 pipeline:
1. NFKD skeleton edit-distance re-anchoring (`reanchor_breakpoints_to_words`).
2. Deterministic word/fragment -> natural sentence grouping (`group_words_to_sentences`)
   preserving underlying `seg.words` timestamps and optional LLM fallback for long
   unpunctuated streams (>35 words).
3. Zero-LLM balanced Chinese display clause splitter (`cjk_display_weight`,
   `split_chinese_clauses_balanced`, `split_translated_sentences_for_display`) with exact
   character offsets into the original string for post-WordBoundary SRT cue splitting.
"""

from __future__ import annotations

import difflib
import math
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.split.split_by_llm import split_by_llm
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.core.utils.text_utils import (
    count_words,
    is_mainly_cjk,
    is_space_separated_language,
)

logger = setup_logger("sentence_grouper")

MIN_ANCHOR_SIMILARITY = 0.96

_ABBREV_RE = re.compile(
    r"^(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|U\.S|U\.K|No|Fig)\.$",
    re.I,
)
_TERMINAL_PUNCT_RE = re.compile(r"[.!?。！？][\"'”’）\)\]】》]*$")
_STRONG_SINGLE_WORD_PUNCT_RE = re.compile(r"[!?！？][\"'”’）\)\]】》]*$")
_CLAUSE_PUNCT_RE = re.compile(r"[,;，；][\"'”’）\)\]】》]*$")
_LEADING_FILLER_RE = re.compile(
    r"^(?:so|uh|um|well|yeah|yep|okay|ok|right|now|and|but|like|actually|basically|you know)[,.\s]*$",
    re.I,
)
_DECIMAL_PREFIX_RE = re.compile(r"^\d+\.$")
_VERSION_DOT_RE = re.compile(r"^v?\d+(?:\.\d+)+\.$", re.I)

_CLAUSE_CONJUNCTIONS = frozenset(
    {"and", "but", "so", "because", "which", "that", "when", "if", "where"}
)
_HANGING_FUNCTION_WORDS = frozenset(
    {"your", "the", "a", "an", "as", "to", "of", "with", "in", "on", "for", "from", "only"}
)
_ZH_CONJUNCTIONS = (
    "但是",
    "不过",
    "而且",
    "所以",
    "然后",
    "如果",
    "因为",
    "就是",
    "比如",
    "或者",
    "同时",
)

_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9_.-]+")
_COLON_PROTECT_RE = re.compile(r"(?:\d+:\d+|://)")

_ATTACH_LEFT_PUNCT = frozenset(",.!?;:)]}”’%，。！？；：、）】》")
_ATTACH_RIGHT_PUNCT = frozenset("([{“‘（【《")
_CONTRACTION_SUFFIXES = ("'s", "'t", "n't", "'re", "'ve", "'ll", "'m", "'d")

_DISPLAY_CLOSING_PUNCT = frozenset("，。！？；：、,.!?;:”）)】》’]")
_DISPLAY_OPENING_PUNCT = frozenset("“（【《‘([")
_DISPLAY_TRAILING_WRAP = frozenset("”’）)】》'\"]")

_UNPUNCTUATED_LLM_MIN_WORDS = 35
_UNPUNCTUATED_LLM_SLICE_WORDS = 250


def _extract_skeleton(text: str) -> Tuple[List[str], List[int]]:
    """Extract NFKD-lowercased alphanumeric skeleton chars and their UTF index in text."""
    chars: List[str] = []
    offsets: List[int] = []
    for idx, ch in enumerate(text):
        for part in unicodedata.normalize("NFKD", ch).lower():
            if part.isalnum():
                chars.append(part)
                offsets.append(idx)
    return chars, offsets


def reanchor_breakpoints_to_words(
    words: List[ASRDataSeg],
    llm_lines: List[str],
    min_similarity: float = MIN_ANCHOR_SIMILARITY,
) -> Optional[List[List[ASRDataSeg]]]:
    """Map LLM line breaks back onto original ASRDataSeg words without mutating source text/timestamps.

    Returns None when skeleton similarity < min_similarity so callers fall back safely to rule splitting.
    """
    cleaned_lines = [ln.strip() for ln in llm_lines if ln and ln.strip()]
    if not words or not cleaned_lines:
        return None

    # Build source skeleton with each skeleton char tagged by its source word_idx
    src_chars: List[str] = []
    src_word_indices: List[int] = []
    for w_idx, seg in enumerate(words):
        w_chars, _ = _extract_skeleton(seg.text)
        src_chars.extend(w_chars)
        src_word_indices.extend([w_idx] * len(w_chars))

    # Build LLM skeleton and record skeleton index where each LLM line ends
    llm_chars: List[str] = []
    llm_line_end_skel_indices: List[int] = []
    for ln in cleaned_lines:
        l_chars, _ = _extract_skeleton(ln)
        if not l_chars:
            continue
        llm_chars.extend(l_chars)
        llm_line_end_skel_indices.append(len(llm_chars) - 1)

    if not src_chars or not llm_chars:
        return None

    matcher = difflib.SequenceMatcher(None, src_chars, llm_chars, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    similarity = (2.0 * matched) / (len(src_chars) + len(llm_chars))
    if similarity < min_similarity:
        return None

    # Build mapping llm_skel_pos -> nearest src_skel_pos using opcodes
    llm_to_src: List[int] = [0] * len(llm_chars)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(j2 - j1):
                llm_to_src[j1 + offset] = i1 + offset
        elif tag == "replace":
            src_span = max(1, i2 - i1)
            llm_span = max(1, j2 - j1)
            for offset in range(j2 - j1):
                mapped = i1 + int(offset * src_span / llm_span)
                llm_to_src[j1 + offset] = min(max(0, mapped), len(src_chars) - 1)
        elif tag == "insert":
            # Map inserted chars to the source char immediately before the insertion point
            # so an insertion at the end of a line does not pull in the first word of the next line.
            mapped = min(max(0, i1 - 1), len(src_chars) - 1)
            for offset in range(j2 - j1):
                llm_to_src[j1 + offset] = mapped

    groups: List[List[ASRDataSeg]] = []
    cursor_word = 0
    total_words = len(words)
    for line_i, end_llm_pos in enumerate(llm_line_end_skel_indices):
        if line_i == len(llm_line_end_skel_indices) - 1:
            end_word_excl = total_words
        else:
            mapped_src_pos = llm_to_src[end_llm_pos]
            end_word_excl = min(total_words, src_word_indices[mapped_src_pos] + 1)
        if end_word_excl > cursor_word:
            groups.append(words[cursor_word:end_word_excl])
            cursor_word = end_word_excl

    if cursor_word < total_words:
        if groups:
            groups[-1].extend(words[cursor_word:])
        else:
            groups.append(words[cursor_word:])

    return groups if groups else None


def _is_cjk_token_stream(tokens: List[str]) -> bool:
    """Detect CJK-dominant token streams by counting CJK tokens vs Latin words."""
    cjk_tokens = 0
    latin_tokens = 0
    for tok in tokens:
        if is_mainly_cjk(tok):
            cjk_tokens += 1
        elif re.search(r"[A-Za-z0-9\u0400-\u04ff\u0370-\u03ff\u0600-\u06ff\u0590-\u05ff]", tok):
            latin_tokens += 1
    return cjk_tokens > 0 and cjk_tokens >= latin_tokens


def _join_words_text(grp_words: List[ASRDataSeg]) -> str:
    """Join word/fragment segments into natural text respecting CJK vs space-separated languages."""
    tokens = [w.text.strip() for w in grp_words if w.text and w.text.strip()]
    if not tokens:
        return ""

    raw_joined = "".join(tokens)
    if is_mainly_cjk(raw_joined) or _is_cjk_token_stream(tokens):
        parts: List[str] = [tokens[0]]
        for prev, curr in zip(tokens, tokens[1:]):
            prev_core = re.sub(r"[^\w']", "", prev)
            curr_core = re.sub(r"[^\w']", "", curr)
            if (
                prev_core
                and curr_core
                and is_space_separated_language(prev_core)
                and is_space_separated_language(curr_core)
                and not curr.lower().startswith(_CONTRACTION_SUFFIXES)
            ):
                parts.append(" ")
            parts.append(curr)
        return "".join(parts)

    parts = [tokens[0]]
    for prev, curr in zip(tokens, tokens[1:]):
        if (
            (len(curr) == 1 and curr in _ATTACH_LEFT_PUNCT)
            or curr.lower() in _CONTRACTION_SUFFIXES
            or (len(prev) == 1 and prev in _ATTACH_RIGHT_PUNCT)
        ):
            parts.append(curr)
        else:
            parts.append(" ")
            parts.append(curr)
    return "".join(parts)


def _is_terminal_word(token: str, next_token: Optional[str] = None) -> bool:
    """Return True if token ends a natural sentence (excluding whitelisted abbreviations/decimals)."""
    s = token.strip()
    if not s or not _TERMINAL_PUNCT_RE.search(s):
        return False

    core = s.strip("\"'“”‘’()[]（）【】")
    if _ABBREV_RE.match(core):
        return False
    if re.match(r"(?:https?://|www\.|[\w.+-]+@)", core, re.I) or re.fullmatch(
        r"(?:[A-Za-z]\.){2,}|v?\d+(?:\.\d+)+\.?", core, re.I
    ):
        return False

    if next_token is not None:
        nxt = next_token.strip()
        if _DECIMAL_PREFIX_RE.match(core) and nxt and nxt[0].isdigit():
            return False
        if _VERSION_DOT_RE.match(core) and nxt and nxt[0].islower():
            return False

    return True


def _exceeds_limits(
    words: List[ASRDataSeg],
    max_words_en: int,
    max_chars_cjk: int,
    max_duration_ms: int,
) -> bool:
    """Check whether a word group exceeds configured duration or length limits."""
    if not words:
        return False
    duration = words[-1].end_time - words[0].start_time
    if duration > max_duration_ms:
        return True
    text = _join_words_text(words)
    wc = count_words(text)
    if is_mainly_cjk(text):
        return wc > max_chars_cjk
    return wc > max_words_en


def _find_limit_window_len(
    words: List[ASRDataSeg],
    max_words_en: int,
    max_chars_cjk: int,
    max_duration_ms: int,
) -> int:
    """Find the longest prefix length (< len(words)) that stays within limits (at least 1)."""
    n = len(words)
    best = 1
    for end_idx in range(1, n):
        if _exceeds_limits(words[:end_idx], max_words_en, max_chars_cjk, max_duration_ms):
            break
        best = end_idx
    return max(1, min(best, n - 1))


def _strip_word_alpha(token: str) -> str:
    return re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", token.strip()).lower()


def _pick_rule_cut_point(
    words: List[ASRDataSeg],
    start_search: int,
    window_len: int,
) -> int:
    """Pick a deterministic cut index in [start_search, window_len] by rule priority."""
    total = len(words)
    lo = max(1, min(start_search, window_len))
    hi = min(window_len, total - 1)
    if lo > hi:
        return max(1, min(window_len, total - 1))

    prefer_balanced = total <= window_len * 2
    midpoint = total / 2.0

    def _choose_candidate(candidates: List[int]) -> int:
        safe = [c for c in candidates if _strip_word_alpha(words[c - 1].text) not in _HANGING_FUNCTION_WORDS]
        candidates = safe or candidates
        if prefer_balanced:
            non_tiny = [c for c in candidates if total - c >= 2]
            pool = non_tiny if non_tiny else candidates
            return min(pool, key=lambda c: abs(c - midpoint))
        return candidates[-1]

    # Priority 1: comma / semicolon after words[c - 1]
    punct_cuts = [
        c for c in range(lo, hi + 1) if _CLAUSE_PUNCT_RE.search(words[c - 1].text.strip())
    ]
    if punct_cuts:
        return _choose_candidate(punct_cuts)

    # Priority 2: largest inter-word silence gap >= 220ms
    best_gap = -1
    best_gap_c: Optional[int] = None
    for c in range(lo, hi + 1):
        gap = words[c].start_time - words[c - 1].end_time
        if gap >= 220 and gap > best_gap:
            best_gap = gap
            best_gap_c = c
    if best_gap_c is not None:
        return best_gap_c

    # Priority 3: before common clause conjunction at words[c]
    conj_cuts: List[int] = []
    for c in range(lo, hi + 1):
        tok_stripped = words[c].text.strip()
        if _strip_word_alpha(tok_stripped) in _CLAUSE_CONJUNCTIONS or any(
            tok_stripped.startswith(zh_c) for zh_c in _ZH_CONJUNCTIONS
        ):
            conj_cuts.append(c)
    if conj_cuts:
        return _choose_candidate(conj_cuts)

    # Priority 4: hard cut at window limit
    for cut in range(hi, lo - 1, -1):
        if _strip_word_alpha(words[cut - 1].text) not in _HANGING_FUNCTION_WORDS:
            return cut
    return hi


def _rule_split_word_group(
    words: List[ASRDataSeg],
    *,
    max_words_en: int,
    max_chars_cjk: int,
    max_duration_ms: int,
) -> List[List[ASRDataSeg]]:
    """Deterministically split an oversized word group using safe clause cut rules."""
    result: List[List[ASRDataSeg]] = []
    remaining = list(words)
    while len(remaining) > 1 and _exceeds_limits(
        remaining, max_words_en, max_chars_cjk, max_duration_ms
    ):
        window_len = _find_limit_window_len(
            remaining, max_words_en, max_chars_cjk, max_duration_ms
        )
        start_search = max(1, window_len // 3)
        cut_idx = _pick_rule_cut_point(remaining, start_search, window_len)
        result.append(remaining[:cut_idx])
        remaining = remaining[cut_idx:]
    if remaining:
        result.append(remaining)
    if len(result) > 1:
        logger.warning("Rule splitting produced %d groups covering %d words (%d-%d ms)",
                       len(result), count_words(_join_words_text(words)), words[0].start_time, words[-1].end_time)
    return result


def _pre_slice_huge_chunk(
    words: List[ASRDataSeg],
    max_slice_words: int = _UNPUNCTUATED_LLM_SLICE_WORDS,
) -> List[List[ASRDataSeg]]:
    """Slice very long unpunctuated streams at largest gaps so LLM calls stay bounded."""
    if len(words) <= max_slice_words:
        return [words]
    slices: List[List[ASRDataSeg]] = []
    start = 0
    total = len(words)
    while total - start > max_slice_words:
        target = start + max_slice_words
        lo = max(start + max_slice_words // 2, target - 40)
        hi = min(total - 1, target + 20)
        cut = max(
            range(lo, hi + 1),
            key=lambda c: words[c].start_time - words[c - 1].end_time,
        )
        slices.append(words[start:cut])
        start = cut
    if start < total:
        slices.append(words[start:])
    return slices


def _split_unpunctuated_with_llm(
    words: List[ASRDataSeg],
    *,
    llm_model: str,
    max_words_en: int,
    max_chars_cjk: int,
    max_duration_ms: int,
) -> List[List[ASRDataSeg]]:
    """Try lightweight LLM sentence splitting + skeleton re-anchoring, falling back to rules."""
    out_groups: List[List[ASRDataSeg]] = []
    for sl in _pre_slice_huge_chunk(words):
        sl_text = _join_words_text(sl)
        anchored: Optional[List[List[ASRDataSeg]]] = None
        try:
            llm_lines = split_by_llm(
                sl_text,
                model=llm_model,
                max_word_count_cjk=max_chars_cjk,
                max_word_count_english=max_words_en,
            )
            if llm_lines and len(llm_lines) > 1:
                anchored = reanchor_breakpoints_to_words(sl, llm_lines)
        except Exception as exc:
            logger.warning(f"LLM split fallback triggered for unpunctuated chunk: {exc}")

        if anchored is not None and len(anchored) > 1:
            for grp in anchored:
                if len(grp) > 1 and _exceeds_limits(
                    grp, max_words_en, max_chars_cjk, max_duration_ms
                ):
                    out_groups.extend(
                        _rule_split_word_group(
                            grp,
                            max_words_en=max_words_en,
                            max_chars_cjk=max_chars_cjk,
                            max_duration_ms=max_duration_ms,
                        )
                    )
                else:
                    out_groups.append(grp)
        else:
            logger.warning(
                "LLM sentence split failed or could not be anchored; rule fallback covers "
                "%d words (%d-%d ms)", count_words(sl_text), sl[0].start_time, sl[-1].end_time
            )
            out_groups.extend(
                _rule_split_word_group(
                    sl,
                    max_words_en=max_words_en,
                    max_chars_cjk=max_chars_cjk,
                    max_duration_ms=max_duration_ms,
                )
            )
    return out_groups


def _merge_leading_fillers(
    groups: List[List[ASRDataSeg]],
    *,
    max_duration_ms: int,
) -> List[List[ASRDataSeg]]:
    """Merge short standalone leading fillers (e.g. 'So,', 0.15s) into the start of the next sentence.

    Any segment ending with explicit question/exclamation punctuation ('[!?！？]'
    before optional closing quotes/brackets) is never treated as a leading filler
    or merged forward.
    """
    merged = [list(g) for g in groups if g]
    for i in range(len(merged) - 2, -1, -1):
        cur = merged[i]
        nxt = merged[i + 1]
        duration = cur[-1].end_time - cur[0].start_time
        cur_text = _join_words_text(cur).strip()
        if _STRONG_SINGLE_WORD_PUNCT_RE.search(cur_text):
            continue
        wc = count_words(cur_text)
        gap = nxt[0].start_time - cur[-1].end_time
        merged_duration = nxt[-1].end_time - cur[0].start_time
        if (
            0 <= duration <= 750
            and wc <= 2
            and _LEADING_FILLER_RE.match(cur_text)
            and gap <= 350
            and merged_duration <= max_duration_ms + 1500
        ):
            merged[i + 1] = cur + nxt
            del merged[i]
    return merged


def group_words_to_sentences(
    asr_data: ASRData,
    *,
    max_words_en: int = 28,
    max_chars_cjk: int = 42,
    max_duration_ms: int = 10000,
    pause_gap_ms: int = 850,
    llm_model: Optional[str] = None,
) -> ASRData:
    """Group word-level or fragmented ASR segments into complete natural sentences.

    Preserves underlying `ASRDataSeg` items in each resulting segment's `words` attribute.
    """
    if not asr_data.segments:
        return ASRData([])

    if asr_data.is_word_timestamp():
        words = list(asr_data.segments)
        macro_chunks: List[List[ASRDataSeg]] = []
        buf: List[ASRDataSeg] = []

        for idx, cur in enumerate(words):
            buf.append(cur)
            nxt = words[idx + 1] if idx + 1 < len(words) else None
            next_gap = (nxt.start_time - cur.end_time) if nxt is not None else None
            next_text = nxt.text if nxt is not None else None

            # Condition 1: natural sentence-ending punctuation
            is_terminal = _is_terminal_word(cur.text, next_text)
            if is_terminal:
                buf_text = _join_words_text(buf)
                buf_wc = count_words(buf_text)
                is_explicit_boundary = bool(
                    _STRONG_SINGLE_WORD_PUNCT_RE.search(cur.text.strip())
                )
                if (
                    buf_wc >= 2
                    or is_explicit_boundary
                    or (next_gap is not None and next_gap >= 350)
                ):
                    macro_chunks.append(buf)
                    buf = []
                    continue

            # Condition 2: long silence pause
            if next_gap is not None and next_gap >= pause_gap_ms:
                macro_chunks.append(buf)
                buf = []

        if buf:
            macro_chunks.append(buf)

        # Condition 3: upper-bound protection (optional LLM + re-anchor for >35-word unpunctuated runs)
        split_groups: List[List[ASRDataSeg]] = []
        for chunk in macro_chunks:
            if len(chunk) > 1 and _exceeds_limits(
                chunk, max_words_en, max_chars_cjk, max_duration_ms
            ):
                chunk_text = _join_words_text(chunk)
                chunk_wc = count_words(chunk_text)
                if (
                    llm_model
                    and chunk_wc > _UNPUNCTUATED_LLM_MIN_WORDS
                ):
                    split_groups.extend(
                        _split_unpunctuated_with_llm(
                            chunk,
                            llm_model=llm_model,
                            max_words_en=max_words_en,
                            max_chars_cjk=max_chars_cjk,
                            max_duration_ms=max_duration_ms,
                        )
                    )
                else:
                    split_groups.extend(
                        _rule_split_word_group(
                            chunk,
                            max_words_en=max_words_en,
                            max_chars_cjk=max_chars_cjk,
                            max_duration_ms=max_duration_ms,
                        )
                    )
            else:
                split_groups.append(chunk)

        final_groups = _merge_leading_fillers(split_groups, max_duration_ms=max_duration_ms)
        result_segs = [
            ASRDataSeg(
                text=_join_words_text(grp),
                start_time=grp[0].start_time,
                end_time=grp[-1].end_time,
                words=list(grp),
            )
            for grp in final_groups
            if grp
        ]
        return ASRData(result_segs)

    # Non-word-level (sentence/fragment SRT): merge incomplete adjacent clauses
    segments = list(asr_data.segments)
    frag_groups: List[List[ASRDataSeg]] = []
    cur_group: List[ASRDataSeg] = [segments[0]]

    for seg in segments[1:]:
        cur_text = _join_words_text(cur_group)
        cur_tokens = cur_text.split()
        next_tokens = seg.text.strip().split()
        last_tok = cur_tokens[-1] if cur_tokens else cur_text
        first_tok = next_tokens[0] if next_tokens else None

        prev_terminal = _is_terminal_word(last_tok, first_tok)
        gap = seg.start_time - cur_group[-1].end_time
        cand_group = cur_group + [seg]
        cand_text = _join_words_text(cand_group)
        cand_dur = cand_group[-1].end_time - cand_group[0].start_time
        cand_wc = count_words(cand_text)
        max_wc = max_chars_cjk if is_mainly_cjk(cand_text) else max_words_en

        if (
            not prev_terminal
            and gap <= 450
            and cand_wc <= max_wc
            and cand_dur <= max_duration_ms
        ):
            cur_group.append(seg)
        else:
            frag_groups.append(cur_group)
            cur_group = [seg]

    if cur_group:
        frag_groups.append(cur_group)

    final_frag_groups = _merge_leading_fillers(frag_groups, max_duration_ms=max_duration_ms)
    out_segs: List[ASRDataSeg] = []
    for grp in final_frag_groups:
        if len(grp) == 1:
            orig = grp[0]
            out_segs.append(
                ASRDataSeg(
                    text=orig.text,
                    start_time=orig.start_time,
                    end_time=orig.end_time,
                    translated_text=orig.translated_text,
                    raw_text=orig.raw_text,
                    words=list(orig.words) if orig.words else [orig],
                )
            )
        else:
            out_segs.append(
                ASRDataSeg(
                    text=_join_words_text(grp),
                    start_time=grp[0].start_time,
                    end_time=grp[-1].end_time,
                    words=list(grp),
                )
            )
    return ASRData(out_segs)


def cjk_display_weight(text: str) -> float:
    """Compute display width weight in CJK-character equivalents.

    CJK / fullwidth characters count as 1.0; Latin letters, digits, spaces, and
    halfwidth punctuation count as 0.5.
    """
    weight = 0.0
    for ch in text:
        if unicodedata.east_asian_width(ch) in ("W", "F"):
            weight += 1.0
        else:
            weight += 0.5
    return weight


def _classify_display_split_points(text: str) -> Dict[int, Tuple[int, float]]:
    """Return mapping of allowed split index -> (priority_tier, penalty_cost).

    Strictly forbids splitting inside `[A-Za-z0-9_.-]+`, time/URL colons, before
    closing punctuation, or immediately after opening quotes/brackets.
    """
    n = len(text)
    forbidden = [False] * (n + 1)

    for pattern in (_ASCII_TOKEN_RE, _COLON_PROTECT_RE):
        for match in pattern.finditer(text):
            for pos in range(match.start() + 1, match.end()):
                forbidden[pos] = True

    allowed: Dict[int, Tuple[int, float]] = {}
    for pos in range(1, n):
        if forbidden[pos]:
            continue
        if text[pos] in _DISPLAY_CLOSING_PUNCT:
            continue
        if text[pos - 1] in _DISPLAY_OPENING_PUNCT:
            continue

        # Look past trailing closing quotes/brackets to check preceding punctuation
        idx = pos - 1
        while idx > 0 and text[idx] in _DISPLAY_TRAILING_WRAP:
            idx -= 1
        prev_ch = text[idx]

        if prev_ch in "。！？；!?;":
            allowed[pos] = (1, 0.0)
        elif prev_ch in "，、：,:":
            allowed[pos] = (2, 1.0)
        elif text[pos - 1].isspace() or text[pos].isspace() or any(
            text.startswith(conj, pos) for conj in _ZH_CONJUNCTIONS
        ):
            allowed[pos] = (3, 4.0)
        else:
            allowed[pos] = (4, 25.0)

    return allowed


def _dp_partition_display(
    text: str,
    prefix_w: List[float],
    next_non_ws: List[int],
    prev_non_ws_end: List[int],
    allowed: Dict[int, Tuple[int, float]],
    k: int,
    max_display_cjk: int,
    soft_tolerance: int,
    min_chunk_weight: float,
) -> Optional[Tuple[float, List[Tuple[int, int]], int, int, int]]:
    """Find optimal k-part split via DP.

    Returns (total_cost, trimmed_spans, overflow_count, orphan_count, p4_count) or None.
    """
    n = len(text)
    positions = sorted(allowed.keys())
    if len(positions) < k - 1:
        return None

    hard_max = float(max_display_cjk + soft_tolerance)
    target_w = prefix_w[n] / k
    inv_target = 1.0 / max(target_w, 1.0)
    inf = float("inf")

    def _chunk_cost(a: int, b: int) -> float:
        s = next_non_ws[a]
        e = prev_non_ws_end[b]
        if s >= e:
            return inf
        w = prefix_w[e] - prefix_w[s]
        diff = (w - target_w) * inv_target
        cost = diff * diff * 8.0
        if w > hard_max:
            cost += 200.0 + (w - hard_max) * 20.0
        elif w > max_display_cjk:
            cost += (w - max_display_cjk) * 1.5
        if w < min_chunk_weight:
            cost += 300.0 + (min_chunk_weight - w) * 40.0
        return cost

    # dp[p][idx_in_positions] = min cost to form p chunks ending at positions[idx]
    m = len(positions)
    prev_dp = [inf] * m
    parent: List[List[int]] = []

    for j, pos in enumerate(positions):
        c = _chunk_cost(0, pos)
        if c < inf:
            prev_dp[j] = c + allowed[pos][1]

    for _ in range(2, k):
        curr_dp = [inf] * m
        curr_par = [-1] * m
        for j in range(m):
            pos_b = positions[j]
            cut_pen = allowed[pos_b][1]
            best_c = inf
            best_i = -1
            for i in range(j):
                base_c = prev_dp[i]
                if base_c >= best_c:
                    continue
                seg_c = _chunk_cost(positions[i], pos_b)
                if seg_c >= inf:
                    continue
                total_c = base_c + seg_c + cut_pen
                if total_c < best_c:
                    best_c = total_c
                    best_i = i
            curr_dp[j] = best_c
            curr_par[j] = best_i
        prev_dp = curr_dp
        parent.append(curr_par)

    best_final = inf
    best_last_idx = -1
    for i in range(m):
        base_c = prev_dp[i]
        if base_c >= best_final:
            continue
        seg_c = _chunk_cost(positions[i], n)
        if seg_c >= inf:
            continue
        total_c = base_c + seg_c
        if total_c < best_final:
            best_final = total_c
            best_last_idx = i

    if best_last_idx < 0:
        return None

    # Reconstruct cut positions
    cuts: List[int] = [positions[best_last_idx]]
    idx = best_last_idx
    for layer in range(len(parent) - 1, -1, -1):
        idx = parent[layer][idx]
        if idx < 0:
            return None
        cuts.append(positions[idx])
    cuts.reverse()

    bounds = [0, *cuts, n]
    spans: List[Tuple[int, int]] = []
    overflow_count = 0
    orphan_count = 0
    for a, b in zip(bounds, bounds[1:]):
        s = next_non_ws[a]
        e = prev_non_ws_end[b]
        if s >= e:
            return None
        w = prefix_w[e] - prefix_w[s]
        if w > hard_max:
            overflow_count += 1
        if w < min_chunk_weight:
            orphan_count += 1
        spans.append((s, e))

    p4_count = sum(1 for c in cuts if allowed[c][0] == 4)
    return best_final, spans, overflow_count, orphan_count, p4_count


def _merge_orphan_spans(
    spans: List[Tuple[int, int]],
    prefix_w: List[float],
    min_chunk_weight: float,
) -> List[Tuple[int, int]]:
    """Merge any span whose display weight is below min_chunk_weight into its lighter neighbor."""
    merged = list(spans)
    while len(merged) > 1:
        orphan_idx = -1
        orphan_w = float("inf")
        for idx, (s, e) in enumerate(merged):
            w = prefix_w[e] - prefix_w[s]
            if w < min_chunk_weight and w < orphan_w:
                orphan_w = w
                orphan_idx = idx
        if orphan_idx < 0:
            break

        if orphan_idx == 0:
            s0, _ = merged[0]
            _, e1 = merged[1]
            merged[0:2] = [(s0, e1)]
        elif orphan_idx == len(merged) - 1:
            s0, _ = merged[-2]
            _, e1 = merged[-1]
            merged[-2:] = [(s0, e1)]
        else:
            left_s, left_e = merged[orphan_idx - 1]
            right_s, right_e = merged[orphan_idx + 1]
            left_w = prefix_w[left_e] - prefix_w[left_s]
            right_w = prefix_w[right_e] - prefix_w[right_s]
            cur_s, cur_e = merged[orphan_idx]
            if left_w <= right_w:
                merged[orphan_idx - 1 : orphan_idx + 1] = [(left_s, cur_e)]
            else:
                merged[orphan_idx : orphan_idx + 2] = [(cur_s, right_e)]
    return merged


def split_chinese_clauses_balanced(
    text: str,
    *,
    max_display_cjk: int = 24,
    soft_tolerance: int = 2,
    min_chunk_weight: float = 4.0,
) -> List[Tuple[str, int, int]]:
    """Split a Chinese display sentence into balanced clauses with (sub_text, char_start, char_end).

    - If max_display_cjk <= 0 or cjk_display_weight(text) <= max_display_cjk + soft_tolerance:
      returns [(text, 0, len(text))] intact (never needlessly splits fluent 20~26-char sentences).
    - Otherwise finds balanced split points targeting k = ceil(weight / max_display_cjk) parts,
      strictly preserving exact [char_start, char_end) slices into the original `text` so
      DubbingPipeline can look up exact Edge TTS WordBoundary timestamps by character index.
    """
    if not text:
        return []

    total_weight = cjk_display_weight(text)
    if max_display_cjk <= 0 or total_weight <= max_display_cjk + soft_tolerance:
        return [(text, 0, len(text))]

    n = len(text)
    prefix_w: List[float] = [0.0] * (n + 1)
    for i, ch in enumerate(text):
        prefix_w[i + 1] = prefix_w[i] + (
            1.0 if unicodedata.east_asian_width(ch) in ("W", "F") else 0.5
        )

    next_non_ws = [n] * (n + 1)
    cur_non_ws = n
    for i in range(n - 1, -1, -1):
        if not text[i].isspace():
            cur_non_ws = i
        next_non_ws[i] = cur_non_ws

    prev_non_ws_end = [0] * (n + 1)
    cur_end = 0
    for i in range(1, n + 1):
        if not text[i - 1].isspace():
            cur_end = i
        prev_non_ws_end[i] = cur_end

    allowed = _classify_display_split_points(text)
    if not allowed:
        return [(text, 0, n)]

    # For extremely long inputs (>300 chars), split recursively around midpoint first
    # so DP stays fast while preserving exact global offsets.
    if n > 300:
        mid_target = total_weight / 2.0
        best_mid = min(
            allowed.keys(),
            key=lambda p: allowed[p][1] * 2.0 + abs(prefix_w[p] - mid_target),
        )
        left_s = next_non_ws[0]
        left_e = prev_non_ws_end[best_mid]
        right_s = next_non_ws[best_mid]
        right_e = prev_non_ws_end[n]
        if left_s < left_e and right_s < right_e:
            left_parts = split_chinese_clauses_balanced(
                text[left_s:left_e],
                max_display_cjk=max_display_cjk,
                soft_tolerance=soft_tolerance,
                min_chunk_weight=min_chunk_weight,
            )
            right_parts = split_chinese_clauses_balanced(
                text[right_s:right_e],
                max_display_cjk=max_display_cjk,
                soft_tolerance=soft_tolerance,
                min_chunk_weight=min_chunk_weight,
            )
            combined: List[Tuple[str, int, int]] = [
                (sub, left_s + s, left_s + e) for sub, s, e in left_parts
            ] + [(sub, right_s + s, right_s + e) for sub, s, e in right_parts]
            return combined

    k = max(2, math.ceil(total_weight / max_display_cjk))
    best_res = _dp_partition_display(
        text,
        prefix_w,
        next_non_ws,
        prev_non_ws_end,
        allowed,
        k,
        max_display_cjk,
        soft_tolerance,
        min_chunk_weight,
    )

    # Consider k + 1 if k had hard overflow or needed a Priority 4 fallback cut
    # and k + 1 still produces substantial chunks.
    if best_res is not None:
        cost_k, spans_k, over_k, _orph_k, p4_k = best_res
        if (over_k > 0 or p4_k > 0) and (
            total_weight / (k + 1) >= max(min_chunk_weight * 2.0, 10.0)
        ):
            alt_res = _dp_partition_display(
                text,
                prefix_w,
                next_non_ws,
                prev_non_ws_end,
                allowed,
                k + 1,
                max_display_cjk,
                soft_tolerance,
                min_chunk_weight,
            )
            if alt_res is not None:
                cost_a, spans_a, over_a, orph_a, p4_a = alt_res
                if (over_k > 0 and over_a < over_k and orph_a == 0) or (
                    p4_k > 0
                    and p4_a == 0
                    and over_a == 0
                    and orph_a == 0
                    and cost_a < cost_k - 5.0
                ):
                    spans_k = spans_a
        chosen_spans = spans_k
    else:
        return [(text, 0, n)]

    final_spans = _merge_orphan_spans(chosen_spans, prefix_w, min_chunk_weight)
    if len(final_spans) <= 1:
        return [(text, 0, n)]

    return [(text[s:e], s, e) for s, e in final_spans]


def _proportional_original_slices(
    orig_text: str,
    cum_fracs: List[float],
    n_parts: int,
) -> List[str]:
    """Proportionally partition original text across n_parts when word timestamps are unavailable."""
    cleaned = orig_text.strip()
    if not cleaned:
        return [""] * n_parts

    if not is_mainly_cjk(cleaned):
        tokens = cleaned.split()
        if len(tokens) >= n_parts:
            slices: List[str] = []
            prev = 0
            total = len(tokens)
            for p in range(n_parts):
                if p == n_parts - 1:
                    end = total
                else:
                    ideal = round(cum_fracs[p + 1] * total)
                    end = max(prev + 1, min(total - (n_parts - 1 - p), ideal))
                slices.append(" ".join(tokens[prev:end]))
                prev = end
            return slices

    if len(cleaned) >= n_parts:
        slices = []
        prev = 0
        total = len(cleaned)
        for p in range(n_parts):
            if p == n_parts - 1:
                end = total
            else:
                ideal = round(cum_fracs[p + 1] * total)
                end = max(prev + 1, min(total - (n_parts - 1 - p), ideal))
            slices.append(cleaned[prev:end].strip() or cleaned)
            prev = end
        return slices

    return [cleaned] * n_parts


def split_translated_sentences_for_display(
    asr_data: ASRData,
    *,
    max_display_cjk: int = 24,
    soft_tolerance: int = 2,
) -> ASRData:
    """Split translated sentences for pure-subtitle display mode (`--display-split`).

    Uses `split_chinese_clauses_balanced` and maps timestamps & source text proportionally
    using `seg.words` when available (falling back to linear duration proportion).
    """
    if not asr_data.segments or max_display_cjk <= 0:
        return asr_data

    new_segments: List[ASRDataSeg] = []
    for seg in asr_data.segments:
        tr = seg.translated_text.strip()
        if not tr:
            new_segments.append(seg)
            continue

        parts = split_chinese_clauses_balanced(
            tr,
            max_display_cjk=max_display_cjk,
            soft_tolerance=soft_tolerance,
        )
        if len(parts) <= 1:
            new_segments.append(seg)
            continue

        n_parts = len(parts)
        weights = [max(0.5, cjk_display_weight(sub)) for sub, _, _ in parts]
        total_w = sum(weights)
        cum_fracs = [0.0]
        acc = 0.0
        for w in weights:
            acc += w
            cum_fracs.append(acc / total_w)

        if seg.words and len(seg.words) >= n_parts:
            total_words = len(seg.words)
            prev_w = 0
            prev_end_ms = seg.start_time
            for p, (sub_text, _, _) in enumerate(parts):
                if p == n_parts - 1:
                    end_w = total_words
                else:
                    ideal = round(cum_fracs[p + 1] * total_words)
                    end_w = max(prev_w + 1, min(total_words - (n_parts - 1 - p), ideal))
                part_words = seg.words[prev_w:end_w]
                prev_w = end_w

                sub_start = seg.start_time if p == 0 else max(prev_end_ms, part_words[0].start_time)
                sub_end = seg.end_time if p == n_parts - 1 else part_words[-1].end_time
                sub_end = max(sub_start, sub_end)
                prev_end_ms = sub_end

                sub_orig = _join_words_text(part_words).strip() or seg.text.strip() or sub_text
                new_segments.append(
                    ASRDataSeg(
                        text=sub_orig,
                        start_time=sub_start,
                        end_time=sub_end,
                        translated_text=sub_text,
                        words=list(part_words),
                    )
                )
        else:
            duration = max(0, seg.end_time - seg.start_time)
            orig_slices = _proportional_original_slices(seg.text, cum_fracs, n_parts)
            prev_end_ms = seg.start_time
            for p, (sub_text, _, _) in enumerate(parts):
                sub_start = (
                    seg.start_time
                    if p == 0
                    else max(prev_end_ms, int(round(seg.start_time + duration * cum_fracs[p])))
                )
                sub_end = (
                    seg.end_time
                    if p == n_parts - 1
                    else int(round(seg.start_time + duration * cum_fracs[p + 1]))
                )
                sub_end = max(sub_start, sub_end)
                prev_end_ms = sub_end

                sub_orig = orig_slices[p].strip() or seg.text.strip() or sub_text
                new_segments.append(
                    ASRDataSeg(
                        text=sub_orig,
                        start_time=sub_start,
                        end_time=sub_end,
                        translated_text=sub_text,
                    )
                )

    return ASRData(new_segments)
