"""Echo-anchoring batch validation and bounded single-item targeted repair."""

import contextvars
import difflib
import json
import re
import threading
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import json_repair
import openai

from videocaptioner.core.entities import SubtitleProcessData
from videocaptioner.core.llm.client import (
    LLMBudgetExceededError,
    call_llm,
    llm_http_attempt_guard,
)
from videocaptioner.core.split.sentence_grouper import _extract_skeleton
from videocaptioner.core.translate.glossary import (
    GlossaryEntry,
    VideoContextBundle,
    build_chapter_context_block,
    build_glossary_prompt_block,
    match_glossary_for_texts,
)
from videocaptioner.core.translate.types import TargetLanguage
from videocaptioner.core.utils.logger import setup_logger

logger = setup_logger("subtitle_repair")

ECHO_SIMILARITY_THRESHOLD = 0.85

# Editor/meta note patterns that must never leak into subtitle text
LEAKED_NOTE_RE = re.compile(
    r"^\s*[\(（\[]\s*(?:与上一[句条]合并|合并处理|已合并|注[:：]|译注[:：]|Note\s*:|Merged\s+with).*[\)）\]]\s*$",
    re.I,
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_CURLY_PUNCT_TABLE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u2032": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2033": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
    }
)
_ECHO_TOKEN_RE = re.compile(
    r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]|[a-z0-9\u00c0-\u024f]+(?:['-][a-z0-9\u00c0-\u024f]+)*"
)
_CJK_TARGETS = {
    TargetLanguage.SIMPLIFIED_CHINESE,
    TargetLanguage.TRADITIONAL_CHINESE,
    TargetLanguage.JAPANESE,
    TargetLanguage.KOREAN,
}
_FATAL_OPENAI_ERRORS = (
    openai.RateLimitError,
    openai.AuthenticationError,
    openai.NotFoundError,
    openai.PermissionDeniedError,
)


class DuplicateJSONKeyError(ValueError):
    """Raised when an LLM JSON response contains duplicate keys."""

    def __init__(self, duplicate_keys: List[str]):
        self.duplicate_keys = duplicate_keys
        super().__init__(f"Duplicate JSON keys detected: {duplicate_keys}")


def _extract_top_level_object_keys(text: str) -> List[str]:
    """Scan depth-1 JSON object keys using a quote/escape-aware brace tracker."""
    stripped = text.lstrip()
    if stripped.startswith("["):
        return []
    start_brace = text.find("{")
    if start_brace < 0:
        return []

    keys: List[str] = []
    n = len(text)
    i = start_brace
    brace_depth = 0
    bracket_depth = 0
    started_root_object = False

    while i < n:
        ch = text[i]
        if ch == '"':
            start = i
            i += 1
            while i < n:
                c = text[i]
                if c == "\\":
                    i += 2
                    continue
                if c == '"':
                    i += 1
                    break
                i += 1
            if brace_depth == 1 and bracket_depth == 0:
                j = i
                while j < n and text[j] in " \t\r\n":
                    j += 1
                if j < n and text[j] == ":":
                    raw_token = text[start:i]
                    try:
                        decoded = json.loads(raw_token)
                        keys.append(
                            decoded if isinstance(decoded, str) else raw_token[1:-1]
                        )
                    except json.JSONDecodeError:
                        keys.append(raw_token[1:-1])
            continue

        if ch == "{":
            if not started_root_object and bracket_depth == 0:
                started_root_object = True
            brace_depth += 1
        elif ch == "}":
            if brace_depth > 0:
                brace_depth -= 1
                if started_root_object and brace_depth == 0 and bracket_depth == 0:
                    break
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            if bracket_depth > 0:
                bracket_depth -= 1
        i += 1

    return keys


def parse_json_strict_keys(raw_text: str) -> Any:
    """Parse LLM JSON while detecting duplicate keys even when fences are present."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    seen_duplicates: List[str] = []

    def _pairs_hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        counts = Counter(k for k, _ in pairs)
        for k, cnt in counts.items():
            if cnt > 1 and k not in seen_duplicates:
                seen_duplicates.append(k)
        return dict(pairs)

    try:
        parsed = json.loads(cleaned, object_pairs_hook=_pairs_hook)
        if seen_duplicates:
            raise DuplicateJSONKeyError(seen_duplicates)
        return parsed
    except DuplicateJSONKeyError:
        raise
    except json.JSONDecodeError:
        top_keys = _extract_top_level_object_keys(cleaned)
        dups = [k for k, cnt in Counter(top_keys).items() if cnt > 1]
        if dups:
            raise DuplicateJSONKeyError(dups)
        return json_repair.loads(cleaned)


def _sort_keys(keys: Iterable[str]) -> List[str]:
    return sorted(keys, key=lambda x: (0, int(x)) if str(x).isdigit() else (1, str(x)))


def is_clean_translation_text(value: Any) -> Optional[str]:
    """Validate a candidate translation string; return stripped text or None if invalid."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped or stripped.lower() == "none":
        return None
    if LEAKED_NOTE_RE.match(stripped):
        return None
    return stripped


def normalize_echo_tokens(text: str) -> List[str]:
    """Extract deterministic normalized word/number/CJK tokens for strict echo verification.

    Applies NFKC normalization, folds curly quotes/dashes to ASCII, lowercases, and
    tokenizes into CJK characters and alphanumeric words (preserving internal
    apostrophes/hyphens). Tolerates punctuation/spacing/casing variance without
    ever dropping negations, digits, or word boundaries.
    """
    normalized = (
        unicodedata.normalize("NFKC", text).translate(_CURLY_PUNCT_TABLE).lower()
    )
    return _ECHO_TOKEN_RE.findall(normalized)


def text_skeleton_similarity(a: str, b: str) -> float:
    """NFKD-lowercased alphanumeric SequenceMatcher ratio (diagnostic metric only)."""
    sa, _ = _extract_skeleton(a)
    sb, _ = _extract_skeleton(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return difflib.SequenceMatcher(None, sa, sb, autojunk=False).ratio()


def is_likely_untranslated(
    source: str,
    translation: str,
    target_language: TargetLanguage,
) -> bool:
    """Detect untranslated English copy when target language is CJK."""
    if target_language not in _CJK_TARGETS:
        return False
    # Strip URLs first so multi-segment URLs are never false-flagged
    non_url_source = _URL_RE.sub(" ", source)
    # Only flag sentences with >= 4 Latin words and >= 20 ASCII letters so acronyms/URLs aren't false-flagged
    latin_words = re.findall(r"[A-Za-z]{2,}", non_url_source)
    if len(latin_words) < 4 or sum(len(w) for w in latin_words) < 20:
        return False
    has_cjk = bool(re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", translation))
    if has_cjk:
        return False
    return text_skeleton_similarity(source, translation) >= 0.80


def estimate_spoken_speed_ratio(
    translation: str,
    slot_ms: int,
    baseline_cjk_cps: float = 4.3,
) -> float:
    """Estimate TTS speech speed ratio against slot_ms without calling TTS."""
    if slot_ms <= 0 or baseline_cjk_cps <= 0:
        return 1.0
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", translation))
    latin_words = len(re.findall(r"[A-Za-z]+", translation))
    digit_groups = len(re.findall(r"\d+", translation))
    equiv_chars = cjk_count + latin_words * 2.2 + digit_groups * 1.5
    natural_s = equiv_chars / baseline_cjk_cps
    return natural_s / (slot_ms / 1000.0)


@dataclass
class EchoValidationResult:
    """Structured outcome of validating an echo-anchored LLM translation batch."""

    is_valid: bool
    accepted: Dict[str, str] = field(default_factory=dict)
    flagged: Dict[str, str] = field(default_factory=dict)
    error_message: str = ""
    has_extra_keys: bool = False
    degraded_missing_echo: bool = False


class RepairBudgetExceededError(LLMBudgetExceededError):
    """Raised when the repair-local HTTP attempt limit or deadline is exhausted."""


class RepairBudgetTracker:
    """Thread-safe atomic budget tracker shared across Stage-1 and Stage-2 targeted repairs.

    Tracks three distinct invariants separately:
    - `reserved_ids` / `repaired_ids` capped by `max_unique_repairs`
    - `logical_repair_calls`: logical `call_llm()` repair invocations (including cache hits)
    - `http_attempts`: actual SDK HTTP dispatches recorded at `_call_llm_api()` boundary
      (excludes cache hits; includes temperature-compatibility and rate-limit retries)
    """

    def __init__(
        self,
        total_items: int,
        max_repair_ratio: float = 0.05,
        *,
        max_http_attempts: Optional[int] = None,
        deadline_monotonic: Optional[float] = None,
    ):
        self.total_items = max(0, int(total_items))
        self.max_repair_ratio = max(0.0, float(max_repair_ratio))
        self.max_unique_repairs = int(self.total_items * self.max_repair_ratio + 1e-9)
        self.max_http_attempts = max_http_attempts
        self.deadline_monotonic = deadline_monotonic
        self._lock = threading.Lock()
        self.reserved_ids: set[int] = set()
        self.repaired_ids: set[int] = set()
        self.logical_repair_calls: int = 0
        self.http_attempts: int = 0
        self.skipped_over_budget: List[int] = []

    def _record_skipped_locked(self, item_id: int) -> None:
        if item_id not in self.skipped_over_budget:
            self.skipped_over_budget.append(item_id)

    def _remaining_seconds_locked(self) -> Optional[float]:
        if self.deadline_monotonic is None:
            return None
        return self.deadline_monotonic - time.monotonic()

    def _is_exhausted_locked(self) -> bool:
        rem = self._remaining_seconds_locked()
        if rem is not None and rem <= 0:
            return True
        if (
            self.max_http_attempts is not None
            and self.http_attempts >= self.max_http_attempts
        ):
            return True
        return False

    def is_skipped_over_budget(self, item_id: int) -> bool:
        with self._lock:
            return item_id in self.skipped_over_budget

    def remaining_item_budget(self) -> int:
        with self._lock:
            if self._is_exhausted_locked():
                return 0
            return max(0, self.max_unique_repairs - len(self.reserved_ids))

    def try_reserve_item(self, item_id: int) -> bool:
        """Atomically reserve one unique repair slot before issuing any Stage-1/2 call."""
        with self._lock:
            if self._is_exhausted_locked():
                self._record_skipped_locked(item_id)
                return False
            if item_id in self.reserved_ids:
                return True
            if len(self.reserved_ids) >= self.max_unique_repairs:
                self._record_skipped_locked(item_id)
                return False
            self.reserved_ids.add(item_id)
            return True

    def can_attempt_http(self, item_id: Optional[int] = None) -> bool:
        """Non-mutating pre-check before starting a logical repair `call_llm()` call."""
        with self._lock:
            if self._is_exhausted_locked():
                if item_id is not None:
                    self._record_skipped_locked(item_id)
                return False
            return True

    def record_logical_call(self) -> int:
        """Increment the logical repair `call_llm()` counter."""
        with self._lock:
            self.logical_repair_calls += 1
            return self.logical_repair_calls

    def try_consume_http_attempt(self, item_id: Optional[int] = None) -> bool:
        """Atomically reserve one real SDK HTTP attempt."""
        with self._lock:
            if self._is_exhausted_locked():
                if item_id is not None:
                    self._record_skipped_locked(item_id)
                return False
            self.http_attempts += 1
            return True

    def release_http_attempt(self) -> None:
        """Roll back one reserved HTTP attempt if an outer budget aborts dispatch."""
        with self._lock:
            if self.http_attempts > 0:
                self.http_attempts -= 1

    @contextmanager
    def http_attempt_scope(self, item_id: Optional[int] = None) -> Iterator[None]:
        """Bind this tracker to `_call_llm_api()` so every real SDK HTTP dispatch is counted and capped."""

        def _acquire() -> Optional[float]:
            with self._lock:
                rem = self._remaining_seconds_locked()
                if rem is not None and rem <= 0:
                    if item_id is not None:
                        self._record_skipped_locked(item_id)
                    raise RepairBudgetExceededError(
                        "Repair wall-clock deadline exceeded"
                    )
                if (
                    self.max_http_attempts is not None
                    and self.http_attempts >= self.max_http_attempts
                ):
                    if item_id is not None:
                        self._record_skipped_locked(item_id)
                    raise RepairBudgetExceededError(
                        f"Repair HTTP attempt budget exhausted ({self.http_attempts}/{self.max_http_attempts})"
                    )
                self.http_attempts += 1
                return rem

        def _check_wait(requested_sleep_s: float) -> None:
            with self._lock:
                rem = self._remaining_seconds_locked()
                if rem is not None and rem <= requested_sleep_s:
                    if item_id is not None:
                        self._record_skipped_locked(item_id)
                    raise RepairBudgetExceededError(
                        "Repair deadline insufficient for rate-limit backoff"
                    )

        with llm_http_attempt_guard(
            _acquire,
            release_attempt=self.release_http_attempt,
            check_wait=_check_wait,
        ):
            yield

    def mark_repaired(self, item_id: int) -> None:
        with self._lock:
            self.repaired_ids.add(item_id)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "total_items": self.total_items,
                "max_repair_ratio": self.max_repair_ratio,
                "max_unique_repairs": self.max_unique_repairs,
                "reserved_ids": set(self.reserved_ids),
                "repaired_ids": set(self.repaired_ids),
                "logical_repair_calls": self.logical_repair_calls,
                "http_attempts": self.http_attempts,
                "skipped_over_budget": list(self.skipped_over_budget),
                "remaining_item_budget": max(
                    0, self.max_unique_repairs - len(self.reserved_ids)
                ),
            }


def validate_echo_batch(
    response_dict: Any,
    subtitle_dict: Dict[str, str],
    target_language: TargetLanguage,
    *,
    similarity_threshold: float = ECHO_SIMILARITY_THRESHOLD,
    allow_missing_echo_fallback: bool = False,
) -> EchoValidationResult:
    """Validate an echo-anchored batch response `{id: {'src': ..., 'tr': ...}}`.

    Order of checks per spec:
    1. Expected key presence & zero extra unknown keys (extra keys reject entire batch).
    2. Each value must be a dict with non-empty clean string `"tr"`.
    3. If `"src"` is present, skeleton similarity vs original must be >= similarity_threshold;
       otherwise flag `"echo_mismatch"`. If `"src"` is omitted, flag `"missing_echo"` (with
       last-step graceful fallback only when EVERY expected key omitted `"src"` and all `"tr"`
       are valid and translated).
    4. Untranslated copy check via `is_likely_untranslated`.
    """
    if not isinstance(response_dict, dict):
        return EchoValidationResult(
            is_valid=False,
            accepted={},
            flagged={k: "invalid_response" for k in subtitle_dict},
            error_message=(
                f"Output must be a dict, got {type(response_dict).__name__}. "
                "Use format: {'1': {'src': 'original', 'tr': 'translation'}}"
            ),
        )

    expected_keys = set(subtitle_dict.keys())
    actual_keys = set(response_dict.keys())
    extra_keys = actual_keys - expected_keys
    missing_keys = expected_keys - actual_keys

    if extra_keys:
        error_parts = [
            f"Extra keys {_sort_keys(extra_keys)} - these keys are not in input, remove them"
        ]
        if missing_keys:
            error_parts.append(
                f"Missing keys {_sort_keys(missing_keys)} - you must translate these items"
            )
        flagged_extra = {
            k: ("missing" if k in missing_keys else "extra_keys")
            for k in _sort_keys(expected_keys)
        }
        return EchoValidationResult(
            is_valid=False,
            accepted={},
            flagged=flagged_extra,
            error_message="; ".join(error_parts),
            has_extra_keys=True,
        )

    accepted: Dict[str, str] = {}
    flagged: Dict[str, str] = {}
    missing_echo_trs: Dict[str, str] = {}
    error_details: List[str] = []

    for key in _sort_keys(expected_keys):
        if key not in response_dict:
            flagged[key] = "missing"
            error_details.append(f"Key '{key}': missing")
            continue

        value = response_dict[key]
        if not isinstance(value, dict):
            flagged[key] = "invalid_value"
            error_details.append(
                f"Key '{key}': value must be an object with 'src' and 'tr', got {type(value).__name__}"
            )
            continue

        tr_clean = is_clean_translation_text(value.get("tr"))
        if tr_clean is None:
            flagged[key] = "invalid_tr"
            error_details.append(
                f"Key '{key}': 'tr' must be a non-empty string without editor notes"
            )
            continue

        actual_original = subtitle_dict[key]
        src_val = value.get("src")

        if isinstance(src_val, str) and src_val.strip():
            if normalize_echo_tokens(src_val) != normalize_echo_tokens(actual_original):
                sim = text_skeleton_similarity(src_val, actual_original)
                flagged[key] = "echo_mismatch"
                error_details.append(
                    f"Key '{key}': echo 'src' token mismatch (diagnostic similarity={sim:.2f})"
                )
                continue
            if is_likely_untranslated(actual_original, tr_clean, target_language):
                flagged[key] = "untranslated"
                error_details.append(
                    f"Key '{key}': translation appears untranslated"
                )
                continue
            accepted[key] = tr_clean
        else:
            if is_likely_untranslated(actual_original, tr_clean, target_language):
                flagged[key] = "untranslated"
                error_details.append(
                    f"Key '{key}': translation appears untranslated"
                )
                continue
            flagged[key] = "missing_echo"
            missing_echo_trs[key] = tr_clean
            error_details.append(
                f"Key '{key}': missing 'src' echo field"
            )

    if not flagged and len(accepted) == len(expected_keys):
        return EchoValidationResult(is_valid=True, accepted=accepted, flagged={})

    # Graceful compatibility fallback: ONLY on final retry when ALL expected keys omitted 'src'
    # and every single 'tr' is non-empty, clean, and translated.
    if (
        allow_missing_echo_fallback
        and expected_keys
        and len(missing_echo_trs) == len(expected_keys)
        and all(reason == "missing_echo" for reason in flagged.values())
    ):
        logger.warning(
            "Echo field 'src' omitted for all %d keys on final attempt; accepting valid 'tr' values (degraded_missing_echo=True).",
            len(missing_echo_trs),
        )
        return EchoValidationResult(
            is_valid=True,
            accepted=missing_echo_trs,
            flagged={},
            degraded_missing_echo=True,
        )

    return EchoValidationResult(
        is_valid=False,
        accepted=accepted,
        flagged=flagged,
        error_message="; ".join(error_details[:5]),
    )


def _build_surrounding_context_block(
    prev_context: List[Tuple[str, str]],
    next_context: List[Tuple[str, str]],
) -> str:
    if not prev_context and not next_context:
        return ""
    lines = [
        "<surrounding_context_readonly>",
        "以下前后邻句仅供参考语境与术语，请勿翻译它们，严禁写入输出 JSON（For context & terminology reference ONLY — DO NOT translate or output them）：",
    ]
    if prev_context:
        lines.append("Previous lines:")
        for orig, tr in prev_context:
            if tr.strip():
                lines.append(f"- [src] {orig} | [tr] {tr}")
            else:
                lines.append(f"- [src] {orig}")
    if next_context:
        lines.append("Following lines:")
        for orig, tr in next_context:
            if tr.strip():
                lines.append(f"- [src] {orig} | [tr] {tr}")
            else:
                lines.append(f"- [src] {orig}")
    lines.append("</surrounding_context_readonly>")
    return "\n".join(lines)


def _build_context_sections(
    item: SubtitleProcessData,
    context_bundle: Optional[VideoContextBundle],
    prev_context: List[Tuple[str, str]],
    next_context: List[Tuple[str, str]],
    custom_prompt: str = "",
    active_glossary: Optional[List[GlossaryEntry]] = None,
) -> List[str]:
    sections: List[str] = []
    if custom_prompt and custom_prompt.strip():
        sections.append(
            f"<terminology_and_requirements>\n{custom_prompt.strip()}\n</terminology_and_requirements>"
        )
    if context_bundle is not None:
        chapter = context_bundle.get_chapter_for_time(item.start_time)
        chapter_block = build_chapter_context_block(
            context_bundle.video_summary, chapter
        )
        if chapter_block:
            sections.append(chapter_block)
        glossary_entries = (
            active_glossary if active_glossary is not None else context_bundle.glossary
        )
        matched = match_glossary_for_texts(
            glossary_entries,
            [item.original_text],
            chapter_index=item.chapter_index,
        )
        glossary_block = build_glossary_prompt_block(
            matched, chunk_indices={item.index}
        )
        if glossary_block:
            sections.append(glossary_block)
    surrounding = _build_surrounding_context_block(prev_context, next_context)
    if surrounding:
        sections.append(surrounding)
    if (
        item.raw_text
        and item.raw_text.strip()
        and item.raw_text.strip() != item.original_text.strip()
    ):
        sections.append(
            "<raw_asr_reference>\n"
            f"[{item.index}] raw_asr='{item.raw_text}' -> optimized='{item.original_text}'\n"
            "</raw_asr_reference>"
        )
    return sections


def _extract_single_repair_translation(
    parsed: Any,
    key: str,
    original_text: str,
    target_language: TargetLanguage,
    *,
    require_echo: bool = False,
    similarity_threshold: float = ECHO_SIMILARITY_THRESHOLD,
) -> Optional[str]:
    """Extract and validate a single-key JSON repair response."""
    if not isinstance(parsed, dict) or set(parsed.keys()) != {key}:
        return None
    val = parsed[key]
    if isinstance(val, dict):
        tr_clean = is_clean_translation_text(val.get("tr"))
        if tr_clean is None:
            return None
        src_val = val.get("src")
        if isinstance(src_val, str) and src_val.strip():
            if normalize_echo_tokens(src_val) != normalize_echo_tokens(original_text):
                return None
        elif require_echo:
            return None
    else:
        if require_echo:
            return None
        tr_clean = is_clean_translation_text(val)
        if tr_clean is None:
            return None

    if is_likely_untranslated(original_text, tr_clean, target_language):
        return None
    return tr_clean


def repair_structural_item(
    item: SubtitleProcessData,
    *,
    prev_context: List[Tuple[str, str]],
    next_context: List[Tuple[str, str]],
    model: str,
    target_language: TargetLanguage,
    context_bundle: Optional[VideoContextBundle] = None,
    failure_reason: str = "",
    custom_prompt: str = "",
    max_attempts: int = 2,
    budget_tracker: Optional[RepairBudgetTracker] = None,
    active_glossary: Optional[List[GlossaryEntry]] = None,
) -> Optional[str]:
    """Stage-1 single-item targeted repair with ±2 surrounding context (up to 2 attempts)."""
    key = str(item.index)
    base_instructions = (
        f"You are repairing ONE single subtitle line into natural spoken {target_language.value} "
        "for technical/educational video narration.\n"
        "- Preserve all facts, numbers, discounts (e.g. 40% off -> 打六折), negations, comparisons, and code identifiers.\n"
        "- Keep common English tech terms (AI, Token, PR, Repo, API, CLI) and brand names in English; follow provided terminology.\n"
        "- Do NOT translate surrounding reference lines and do NOT include editor notes.\n"
        f'- Output ONLY a valid single-key JSON object: {{"{key}": {{"src": "<verbatim original text>", "tr": "<translation>"}}}}.'
    )
    sections = _build_context_sections(
        item,
        context_bundle,
        prev_context,
        next_context,
        custom_prompt=custom_prompt,
        active_glossary=active_glossary,
    )
    if failure_reason:
        sections.append(
            f"<repair_reason>\nPrevious batch attempt failed for key '{key}': {failure_reason}. "
            f"Translate ONLY key '{key}' accurately.\n</repair_reason>"
        )
    system_prompt = base_instructions + ("\n\n" + "\n\n".join(sections) if sections else "")
    user_payload = json.dumps({key: item.original_text}, ensure_ascii=False)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_payload},
    ]

    for attempt in range(max(1, max_attempts)):
        if budget_tracker is not None and not budget_tracker.can_attempt_http(
            item.index
        ):
            logger.warning(
                "Repair HTTP attempt budget/deadline exhausted before key '%s' attempt %d/%d",
                key,
                attempt + 1,
                max_attempts,
            )
            return None
        if budget_tracker is not None:
            budget_tracker.record_logical_call()
        try:
            attempt_ctx = (
                budget_tracker.http_attempt_scope(item.index)
                if budget_tracker is not None
                else nullcontext()
            )
            with attempt_ctx:
                response = call_llm(messages=messages, model=model)
            raw_content = (response.choices[0].message.content or "").strip()
            parsed = parse_json_strict_keys(raw_content)
        except RepairBudgetExceededError as exc:
            logger.warning(
                "Repair HTTP attempt budget/deadline exhausted during key '%s' attempt %d/%d: %s",
                key,
                attempt + 1,
                max_attempts,
                exc,
            )
            return None
        except (LLMBudgetExceededError, *_FATAL_OPENAI_ERRORS):
            raise
        except Exception as exc:
            logger.warning(
                "Single-item structural repair parse/call error for key '%s' (attempt %d/%d): %s",
                key,
                attempt + 1,
                max_attempts,
                exc,
            )
            continue

        extracted = _extract_single_repair_translation(
            parsed,
            key,
            item.original_text,
            target_language,
            require_echo=False,
        )
        if extracted is not None:
            if budget_tracker is not None:
                budget_tracker.mark_repaired(item.index)
            return extracted

        messages = [
            {
                "role": "system",
                "content": (
                    system_prompt
                    + f"\n\n<validation_feedback>\nPrevious repair output was invalid or mismatched. "
                    f'Return valid JSON with ONLY key "{key}" containing a faithful non-empty {target_language.value} translation.\n'
                    "</validation_feedback>"
                ),
            },
            {"role": "user", "content": user_payload},
        ]

    return None


def _collect_neighbor_context(
    all_items: List[SubtitleProcessData],
    pos: int,
    window: int = 2,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    prev_items = all_items[max(0, pos - window) : pos]
    next_items = all_items[pos + 1 : pos + 1 + window]
    prev_ctx = [(d.original_text, d.translated_text) for d in prev_items]
    next_ctx = [(d.original_text, d.translated_text) for d in next_items]
    return prev_ctx, next_ctx


def _condense_fast_item(
    item: SubtitleProcessData,
    *,
    slot_ms: int,
    target_chars: int,
    prev_context: List[Tuple[str, str]],
    next_context: List[Tuple[str, str]],
    model: str,
    target_language: TargetLanguage,
    context_bundle: Optional[VideoContextBundle],
    custom_prompt: str = "",
    budget_tracker: Optional[RepairBudgetTracker] = None,
    active_glossary: Optional[List[GlossaryEntry]] = None,
) -> Optional[str]:
    """Stage-2 single-item faithful condensation for extreme fast-speech long lines (non-fatal)."""
    key = str(item.index)
    orig_tr = item.translated_text.strip()
    base_instructions = (
        f"You are tightening ONE fast-spoken {target_language.value} dubbing subtitle line so it fits its time slot comfortably.\n"
        f"- Target length: roughly {target_chars} characters (MUST be strictly shorter than the current {len(orig_tr)}-character translation).\n"
        "- STRICTLY preserve EVERY key fact, number, discount, negation, comparison, proper noun, and code identifier.\n"
        "- ONLY remove wordy written filler shells and redundant phrasing; keep it natural spoken speech.\n"
        "- Do NOT translate surrounding reference lines and do NOT add editor notes.\n"
        f'- Output ONLY a valid single-key JSON object: {{"{key}": "<condensed spoken translation>"}}.'
    )
    sections = _build_context_sections(
        item,
        context_bundle,
        prev_context,
        next_context,
        custom_prompt=custom_prompt,
        active_glossary=active_glossary,
    )
    system_prompt = base_instructions + ("\n\n" + "\n\n".join(sections) if sections else "")
    user_payload = json.dumps(
        {
            key: {
                "source": item.original_text,
                "current_translation": orig_tr,
                "slot_seconds": round(slot_ms / 1000.0, 2),
                "target_chars": target_chars,
            }
        },
        ensure_ascii=False,
    )

    if budget_tracker is not None and not budget_tracker.can_attempt_http(
        item.index
    ):
        logger.warning(
            "Repair HTTP attempt budget/deadline exhausted before speed-trim segment %s (keeping original).",
            key,
        )
        return None
    if budget_tracker is not None:
        budget_tracker.record_logical_call()

    try:
        attempt_ctx = (
            budget_tracker.http_attempt_scope(item.index)
            if budget_tracker is not None
            else nullcontext()
        )
        with attempt_ctx:
            response = call_llm(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_payload},
                ],
                model=model,
            )
        raw_content = (response.choices[0].message.content or "").strip()
        parsed = parse_json_strict_keys(raw_content)
    except Exception as exc:
        logger.warning(
            "Speed-trim condensation failed for segment %s (keeping original): %s",
            key,
            exc,
        )
        return None

    condensed = _extract_single_repair_translation(
        parsed,
        key,
        item.original_text,
        target_language,
        require_echo=False,
    )
    if condensed is None:
        return None
    if len(condensed) >= len(orig_tr) or len(condensed) < 4:
        return None
    if budget_tracker is not None:
        budget_tracker.mark_repaired(item.index)
    return condensed


def run_targeted_repairs(
    all_items: List[SubtitleProcessData],
    *,
    structural_failed_indices: List[int],
    model: str,
    target_language: TargetLanguage,
    context_bundle: Optional[VideoContextBundle],
    max_repair_ratio: float = 0.05,
    speed_trim_threshold: float = 1.7,
    speed_trim_min_slot_ms: int = 2500,
    thread_num: int = 3,
    already_repaired_structural_count: int = 0,
    custom_prompt: str = "",
    budget_tracker: Optional[RepairBudgetTracker] = None,
    active_glossary: Optional[List[GlossaryEntry]] = None,
) -> Dict[int, str]:
    """Run two-stage bounded targeted repairs and return `{item.index: repaired_text}`.

    Stage 1: Single-item structural repair for `structural_failed_indices` with ±2 context,
             atomically reserving slots from the shared `RepairBudgetTracker` so total
             repaired items across Stage 1 + Stage 2 NEVER exceed `int(len(all_items) * max_repair_ratio)`.
    Stage 2: Faithful condensation for extreme fast-speech long lines (`slot >= speed_trim_min_slot_ms`,
             `len(tr) >= 12`, `ratio > speed_trim_threshold`), using only remaining budget slots.
             Non-fatal on errors.
    """
    if not all_items:
        return {}

    sorted_items = sorted(all_items, key=lambda d: d.index)
    pos_by_index = {item.index: pos for pos, item in enumerate(sorted_items)}
    structural_unique: List[int] = []
    seen_struct: set[int] = set()
    for idx in structural_failed_indices:
        if idx in pos_by_index and idx not in seen_struct:
            seen_struct.add(idx)
            structural_unique.append(idx)

    if budget_tracker is None:
        tracker = RepairBudgetTracker(
            total_items=len(sorted_items),
            max_repair_ratio=max_repair_ratio,
        )
        prior_used = max(0, int(already_repaired_structural_count))
        if prior_used > 0:
            tracker.max_unique_repairs = max(0, tracker.max_unique_repairs - prior_used)
    else:
        tracker = budget_tracker

    repairs: Dict[int, str] = {}

    # Stage 1: structural failure single-item repairs (atomic budget reservation before each call)
    for idx in structural_unique:
        if not tracker.try_reserve_item(idx):
            logger.warning(
                "Skipping structural repair for segment %d: repair budget exhausted (%d/%d).",
                idx,
                len(tracker.reserved_ids),
                tracker.max_unique_repairs,
            )
            continue
        pos = pos_by_index[idx]
        item = sorted_items[pos]
        prev_ctx, next_ctx = _collect_neighbor_context(sorted_items, pos, window=2)
        repaired = repair_structural_item(
            item,
            prev_context=prev_ctx,
            next_context=next_ctx,
            model=model,
            target_language=target_language,
            context_bundle=context_bundle,
            failure_reason="structural_validation_failure",
            custom_prompt=custom_prompt,
            max_attempts=2,
            budget_tracker=tracker,
            active_glossary=active_glossary,
        )
        if repaired is not None:
            repairs[idx] = repaired

    # Stage 2: bounded fast-speech condensation using remaining shared budget
    remaining_budget = tracker.remaining_item_budget()
    if remaining_budget <= 0:
        return repairs

    candidates: List[Tuple[float, int, int, SubtitleProcessData]] = []
    for pos, item in enumerate(sorted_items):
        if item.index in seen_struct or item.index in tracker.reserved_ids:
            continue
        tr_text = item.translated_text.strip()
        if len(tr_text) < 12:
            continue
        slot_ms = item.end_time - item.start_time
        if slot_ms < speed_trim_min_slot_ms:
            continue
        ratio = estimate_spoken_speed_ratio(tr_text, slot_ms)
        if ratio > speed_trim_threshold:
            candidates.append((ratio, pos, slot_ms, item))

    if not candidates:
        return repairs

    # Prioritize highest estimated speed ratio first, deterministic tie-break by index
    candidates.sort(key=lambda entry: (-entry[0], entry[3].index))
    selected: List[Tuple[float, int, int, SubtitleProcessData]] = []
    for entry in candidates:
        if len(selected) >= remaining_budget:
            break
        if tracker.try_reserve_item(entry[3].index):
            selected.append(entry)

    if not selected:
        return repairs

    def _run_one(entry: Tuple[float, int, int, SubtitleProcessData]) -> Tuple[int, Optional[str]]:
        _, pos, slot_ms, item = entry
        target_chars = max(8, int((slot_ms / 1000.0) * 4.3 * 1.35))
        prev_ctx, next_ctx = _collect_neighbor_context(sorted_items, pos, window=2)
        trimmed = _condense_fast_item(
            item,
            slot_ms=slot_ms,
            target_chars=target_chars,
            prev_context=prev_ctx,
            next_context=next_ctx,
            model=model,
            target_language=target_language,
            context_bundle=context_bundle,
            custom_prompt=custom_prompt,
            budget_tracker=tracker,
            active_glossary=active_glossary,
        )
        return item.index, trimmed

    max_workers = max(1, min(thread_num, len(selected)))
    if max_workers == 1:
        for entry in selected:
            idx, trimmed = _run_one(entry)
            if trimmed is not None:
                repairs[idx] = trimmed
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(contextvars.copy_context().run, _run_one, entry)
                for entry in selected
            ]
            for fut in as_completed(futures):
                try:
                    idx, trimmed = fut.result()
                    if trimmed is not None:
                        repairs[idx] = trimmed
                except Exception as exc:
                    logger.warning("Unexpected error in speed-trim worker: %s", exc)

    return repairs
