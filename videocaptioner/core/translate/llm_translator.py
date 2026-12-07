"""LLM翻译器"""

import hashlib
import json
import os
import threading
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import openai

from videocaptioner.core.asr.asr_data import ASRData
from videocaptioner.core.entities import SubtitleProcessData
from videocaptioner.core.llm.client import call_llm, normalize_base_url
from videocaptioner.core.prompts import get_prompt
from videocaptioner.core.translate.base import (
    TRANSLATE_CACHE_SCHEMA_VERSION,
    BaseTranslator,
    logger,
)
from videocaptioner.core.translate.glossary import (
    GlossaryEntry,
    VideoContextBundle,
    attach_glossary_occurrences,
    build_chapter_context_block,
    build_glossary_prompt_block,
    match_glossary_for_texts,
)
from videocaptioner.core.translate.repair import (
    LEAKED_NOTE_RE,
    DuplicateJSONKeyError,
    RepairBudgetTracker,
    parse_json_strict_keys,
    repair_structural_item,
    run_targeted_repairs,
    validate_echo_batch,
)
from videocaptioner.core.translate.types import TargetLanguage
from videocaptioner.core.utils.cache import generate_cache_key

MAX_STEPS = 3

# Backward-compatible aliases kept at module level
_LEAKED_NOTE_RE = LEAKED_NOTE_RE
_parse_json_strict_keys = parse_json_strict_keys


class LLMTranslator(BaseTranslator):
    """LLM大模型翻译器"""

    def __init__(
        self,
        thread_num: int,
        batch_num: int,
        target_language: TargetLanguage,
        model: str,
        custom_prompt: str,
        is_reflect: bool,
        update_callback: Optional[Callable],
        *,
        echo_anchoring: bool = False,
        enable_targeted_repair: bool = False,
        context_bundle: Optional[VideoContextBundle] = None,
        max_repair_ratio: float = 0.05,
        speed_trim_threshold: float = 1.7,
        speed_trim_min_slot_ms: int = 2500,
    ):
        super().__init__(
            thread_num=thread_num,
            batch_num=batch_num,
            target_language=target_language,
            update_callback=update_callback,
        )
        self.model = model
        self.custom_prompt = custom_prompt
        self.is_reflect = is_reflect
        self.MAX_STEPS = MAX_STEPS
        self.echo_anchoring = echo_anchoring
        self.enable_targeted_repair = enable_targeted_repair
        self.context_bundle = context_bundle
        self.max_repair_ratio = max_repair_ratio
        self.speed_trim_threshold = speed_trim_threshold
        self.speed_trim_min_slot_ms = speed_trim_min_slot_ms
        self._repair_lock = threading.Lock()
        self._structural_repaired_indices: set[int] = set()
        self._repair_budget: Optional[RepairBudgetTracker] = None
        self.last_repair_budget: Optional[RepairBudgetTracker] = None
        self._active_glossary: Optional[List[GlossaryEntry]] = None
        self.degraded_missing_echo_chunks: int = 0

    @property
    def _use_echo_mode(self) -> bool:
        return bool(self.echo_anchoring and not self.is_reflect)

    def _get_active_glossary(self) -> List[GlossaryEntry]:
        if self._active_glossary is not None:
            return self._active_glossary
        if self.context_bundle is not None:
            return self.context_bundle.glossary
        return []

    def translate_subtitle(self, subtitle_data: ASRData) -> ASRData:
        with self._repair_lock:
            self._structural_repaired_indices.clear()
            self._repair_budget = None
            self.last_repair_budget = None
            self._active_glossary = None
            self.degraded_missing_echo_chunks = 0
        return super().translate_subtitle(subtitle_data)

    def _prepare_translate_data(
        self, translate_data_list: List[SubtitleProcessData]
    ) -> None:
        """Initialize atomic shared repair budget and deterministic global glossary occurrences."""
        tracker = RepairBudgetTracker(
            total_items=len(translate_data_list),
            max_repair_ratio=self.max_repair_ratio,
        )
        with self._repair_lock:
            self._repair_budget = tracker
            self.last_repair_budget = tracker

        if self.context_bundle is not None and self.context_bundle.glossary:
            self._active_glossary = attach_glossary_occurrences(
                self.context_bundle.glossary,
                translate_data_list,
            )

    def _resolve_chapter_index(self, start_time: int) -> int:
        if self.context_bundle is None:
            return 0
        chapter = self.context_bundle.get_chapter_for_time(start_time)
        return chapter.chapter_index if chapter is not None else 0

    def _build_system_prompt(self, subtitle_chunk: List[SubtitleProcessData]) -> str:
        if self.is_reflect:
            prompt_name = "translate/reflect"
        elif self.echo_anchoring:
            prompt_name = "translate/standard_echo"
        else:
            prompt_name = "translate/standard"
        base_prompt = get_prompt(
            prompt_name,
            target_language=self.target_language,
            custom_prompt=self.custom_prompt,
        )

        extra_sections: List[str] = []
        if self.context_bundle is not None:
            chapter = (
                self.context_bundle.get_chapter_for_time(subtitle_chunk[0].start_time)
                if subtitle_chunk
                else None
            )
            chapter_block = build_chapter_context_block(
                self.context_bundle.video_summary, chapter
            )
            if chapter_block:
                extra_sections.append(chapter_block)

            chunk_chapter_idx = (
                subtitle_chunk[0].chapter_index if subtitle_chunk else None
            )
            matched_terms = match_glossary_for_texts(
                self._get_active_glossary(),
                [d.original_text for d in subtitle_chunk],
                chapter_index=chunk_chapter_idx,
            )
            glossary_block = build_glossary_prompt_block(
                matched_terms,
                chunk_indices={d.index for d in subtitle_chunk},
            )
            if glossary_block:
                extra_sections.append(glossary_block)

        prev_lines, next_lines = self._get_chunk_neighbors(subtitle_chunk)
        if prev_lines or next_lines:
            ctx_parts = ["<readonly_adjacent_context>"]
            ctx_parts.append(
                "For reference/continuity only — DO NOT include or translate these lines in your output JSON:"
            )
            if prev_lines:
                ctx_parts.append("Previous lines: " + " | ".join(prev_lines))
            if next_lines:
                ctx_parts.append("Following lines: " + " | ".join(next_lines))
            ctx_parts.append("</readonly_adjacent_context>")
            extra_sections.append("\n".join(ctx_parts))

        raw_diffs = [
            f"[{d.index}] raw_asr='{d.raw_text}' -> optimized='{d.original_text}'"
            for d in subtitle_chunk
            if d.raw_text and d.raw_text.strip() and d.raw_text.strip() != d.original_text.strip()
        ]
        if raw_diffs:
            diff_parts = [
                "<raw_asr_reference>",
                "Raw ASR vs optimized source (if optimization altered numbers or negations, trust raw ASR evidence):",
                *raw_diffs[:10],
                "</raw_asr_reference>",
            ]
            extra_sections.append("\n".join(diff_parts))

        if extra_sections:
            return base_prompt + "\n\n" + "\n\n".join(extra_sections)
        return base_prompt

    def _translate_chunk(
        self, subtitle_chunk: List[SubtitleProcessData]
    ) -> List[SubtitleProcessData]:
        """翻译字幕块（严格非空字符串契约，不以英文原文冒充成功译文）"""
        logger.debug(
            f"[+]正在翻译字幕: {subtitle_chunk[0].index} - {subtitle_chunk[-1].index}"
        )

        subtitle_dict = {str(data.index): data.original_text for data in subtitle_chunk}
        prompt = self._build_system_prompt(subtitle_chunk)

        try:
            clean_translations = self._agent_loop(
                prompt, subtitle_dict, subtitle_chunk=subtitle_chunk
            )
            for data in subtitle_chunk:
                key = str(data.index)
                if key not in clean_translations or not clean_translations[key].strip():
                    raise ValueError(f"Missing valid translation for key '{key}'")
                data.translated_text = clean_translations[key]
            return subtitle_chunk
        except (
            openai.RateLimitError,
            openai.AuthenticationError,
            openai.NotFoundError,
            openai.PermissionDeniedError,
        ) as e:
            logger.error(f"OpenAI API Error: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"LLM translation error: {e}")
            raise

    def _extract_item_text(self, value: Any) -> Optional[str]:
        """Extract and validate a single item's translated text; return None if invalid."""
        if self.is_reflect:
            if not isinstance(value, dict) or "native_translation" not in value:
                return None
            candidate = value["native_translation"]
        else:
            if not isinstance(value, str):
                return None
            candidate = value

        if not isinstance(candidate, str):
            return None
        stripped = candidate.strip()
        if not stripped or stripped.lower() == "none":
            return None
        if _LEAKED_NOTE_RE.match(stripped):
            return None
        return stripped

    def _repair_unresolved_items(
        self,
        pending_dict: Dict[str, str],
        collected: Dict[str, str],
        flagged_reasons: Dict[str, str],
        subtitle_dict: Dict[str, str],
        subtitle_chunk: Optional[List[SubtitleProcessData]],
    ) -> List[str]:
        """Stage-1 targeted single-item repair for items unresolved after batch retries.

        Atomically reserves a slot from the shared `RepairBudgetTracker` BEFORE issuing
        each repair request. Returns any keys skipped due to exhausted repair budget.
        """
        def sort_keys(keys: Iterable[str]) -> List[str]:
            return sorted(
                keys, key=lambda x: (0, int(x)) if str(x).isdigit() else (1, str(x))
            )

        if subtitle_chunk:
            ordered_items = list(subtitle_chunk)
            prev_edge_lines, next_edge_lines = self._get_chunk_neighbors(subtitle_chunk)
        else:
            ordered_items = [
                SubtitleProcessData(
                    index=int(k) if k.isdigit() else pos,
                    original_text=subtitle_dict[k],
                )
                for pos, k in enumerate(sort_keys(subtitle_dict.keys()), 1)
            ]
            prev_edge_lines, next_edge_lines = [], []

        with self._repair_lock:
            tracker = self._repair_budget
            if tracker is None:
                tracker = RepairBudgetTracker(
                    total_items=len(ordered_items),
                    max_repair_ratio=self.max_repair_ratio,
                )
                self._repair_budget = tracker
                self.last_repair_budget = tracker

        pos_by_key = {str(item.index): pos for pos, item in enumerate(ordered_items)}
        over_budget_keys: List[str] = []

        for key in sort_keys(list(pending_dict.keys())):
            pos = pos_by_key.get(key)
            if pos is None:
                target_item = SubtitleProcessData(
                    index=int(key) if key.isdigit() else 0,
                    original_text=pending_dict[key],
                )
                prev_ctx: List[Tuple[str, str]] = []
                next_ctx: List[Tuple[str, str]] = []
            else:
                target_item = ordered_items[pos]
                prev_ctx = [
                    (
                        ordered_items[i].original_text,
                        collected.get(str(ordered_items[i].index), ""),
                    )
                    for i in range(max(0, pos - 2), pos)
                ]
                if len(prev_ctx) < 2 and prev_edge_lines:
                    need = 2 - len(prev_ctx)
                    prev_ctx = [(ln, "") for ln in prev_edge_lines[-need:]] + prev_ctx

                next_ctx = [
                    (
                        ordered_items[i].original_text,
                        collected.get(str(ordered_items[i].index), ""),
                    )
                    for i in range(pos + 1, min(len(ordered_items), pos + 3))
                ]
                if len(next_ctx) < 2 and next_edge_lines:
                    need = 2 - len(next_ctx)
                    next_ctx = next_ctx + [(ln, "") for ln in next_edge_lines[:need]]

            if not tracker.try_reserve_item(target_item.index):
                over_budget_keys.append(key)
                logger.warning(
                    "Stage-1 repair budget exhausted (%d/%d); skipping over-budget key '%s'.",
                    len(tracker.reserved_ids),
                    tracker.max_unique_repairs,
                    key,
                )
                continue

            repaired = repair_structural_item(
                target_item,
                prev_context=prev_ctx,
                next_context=next_ctx,
                model=self.model,
                target_language=self.target_language,
                context_bundle=self.context_bundle,
                failure_reason=flagged_reasons.get(key, "validation_failure"),
                custom_prompt=self.custom_prompt,
                max_attempts=2,
                budget_tracker=tracker,
                active_glossary=self._get_active_glossary(),
            )
            if repaired is not None:
                collected[key] = repaired
                pending_dict.pop(key, None)
                with self._repair_lock:
                    self._structural_repaired_indices.add(target_item.index)
            elif tracker.is_skipped_over_budget(target_item.index):
                over_budget_keys.append(key)

        return over_budget_keys

    def _agent_loop(
        self,
        system_prompt: str,
        subtitle_dict: Dict[str, str],
        subtitle_chunk: Optional[List[SubtitleProcessData]] = None,
    ) -> Dict[str, str]:
        """Bounded validation & partial-recovery loop.

        Retains valid items when there are no extra/shifted keys, retrying only
        missing or invalid keys instead of re-generating the entire batch.
        When echo_anchoring and enable_targeted_repair are enabled, runs up to 2
        batch/residual attempts and falls back to single-item ±2 context repair
        before raising ValueError if any key remains unresolved.
        """
        def sort_keys(keys: Iterable[str]) -> List[str]:
            return sorted(
                keys, key=lambda x: (0, int(x)) if str(x).isdigit() else (1, str(x))
            )

        collected: Dict[str, str] = {}
        pending_dict: Dict[str, str] = dict(subtitle_dict)
        flagged_reasons: Dict[str, str] = {}
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(pending_dict, ensure_ascii=False)},
        ]
        last_error = "Unknown validation failure"
        batch_steps = (
            2 if (self._use_echo_mode and self.enable_targeted_repair) else self.MAX_STEPS
        )

        for step in range(batch_steps):
            response = call_llm(messages=messages, model=self.model)
            raw_content = (response.choices[0].message.content or "").strip()

            try:
                response_dict = _parse_json_strict_keys(raw_content)
            except DuplicateJSONKeyError as dup_err:
                last_error = str(dup_err)
                messages.append({"role": "assistant", "content": raw_content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Error: {last_error}\n\n"
                            f"Output ONLY a valid JSON object with each key in {sort_keys(pending_dict.keys())} appearing ONCE."
                        ),
                    }
                )
                continue

            if self._use_echo_mode:
                validation = validate_echo_batch(
                    response_dict,
                    pending_dict,
                    self.target_language,
                    allow_missing_echo_fallback=(step == batch_steps - 1),
                )
                if validation.is_valid:
                    if validation.degraded_missing_echo:
                        with self._repair_lock:
                            self.degraded_missing_echo_chunks += 1
                    collected.update(validation.accepted)
                    return collected

                last_error = validation.error_message
                flagged_reasons.update(validation.flagged)
                if not validation.has_extra_keys:
                    for k, tr_val in validation.accepted.items():
                        collected[k] = tr_val
                        pending_dict.pop(k, None)
                        flagged_reasons.pop(k, None)

                if not pending_dict:
                    return collected

                messages = [
                    {
                        "role": "system",
                        "content": (
                            system_prompt
                            + f"\n\n<validation_feedback>\nPrevious attempt failed ({last_error}). "
                            f'Return JSON mapping EXACTLY keys {sort_keys(pending_dict.keys())} to '
                            '{"src": "<verbatim original text>", "tr": "<non-empty translation>"}.\n'
                            "</validation_feedback>"
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(pending_dict, ensure_ascii=False),
                    },
                ]
                continue

            is_valid, error_message = self._validate_llm_response(
                response_dict, pending_dict
            )
            if is_valid:
                for k in pending_dict:
                    text_val = self._extract_item_text(response_dict[k])
                    assert text_val is not None
                    collected[k] = text_val
                return collected

            last_error = error_message
            # Partial recovery: only harvest valid items when there are NO extra keys (prevents index-shift corruption)
            if isinstance(response_dict, dict):
                extra_keys = set(response_dict.keys()) - set(pending_dict.keys())
                if not extra_keys:
                    for k in list(pending_dict.keys()):
                        if k in response_dict:
                            text_val = self._extract_item_text(response_dict[k])
                            if text_val is not None:
                                collected[k] = text_val
                                pending_dict.pop(k)

            if not pending_dict:
                return collected

            # Ask ONLY for the remaining unresolved items on the next step
            messages = [
                {
                    "role": "system",
                    "content": (
                        system_prompt
                        + f"\n\n<validation_feedback>\nPrevious attempt failed ({last_error}). "
                        f"Return non-empty string translations for EXACTLY these keys: {sort_keys(pending_dict.keys())}.\n</validation_feedback>"
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(pending_dict, ensure_ascii=False),
                },
            ]

        over_budget_keys: List[str] = []
        if pending_dict and self.enable_targeted_repair:
            over_budget_keys = self._repair_unresolved_items(
                pending_dict,
                collected,
                flagged_reasons,
                subtitle_dict,
                subtitle_chunk,
            )
            if not pending_dict:
                return collected

        unresolved = sort_keys(set(subtitle_dict.keys()) - set(collected.keys()))
        budget_note = ""
        if over_budget_keys:
            tracker = self._repair_budget
            cap_info = (
                f"{len(tracker.reserved_ids)}/{tracker.max_unique_repairs}"
                if tracker is not None
                else "exhausted"
            )
            budget_note = (
                f" [repair budget exhausted ({cap_info}); skipped over-budget keys {over_budget_keys}]"
            )
        raise ValueError(
            f"LLM translation validation failed after {batch_steps} attempts; "
            f"unresolved keys {unresolved}{budget_note}: {last_error}"
        )

    def _post_translate_all(
        self, translated_list: List[SubtitleProcessData]
    ) -> List[SubtitleProcessData]:
        """Stage-2 bounded speed-trim condensation after all chunks complete."""
        if not self.enable_targeted_repair or not translated_list:
            return translated_list

        with self._repair_lock:
            already_structural = len(self._structural_repaired_indices)
            tracker = self._repair_budget
            if tracker is None:
                tracker = RepairBudgetTracker(
                    total_items=len(translated_list),
                    max_repair_ratio=self.max_repair_ratio,
                )
                if already_structural > 0:
                    tracker.max_unique_repairs = max(
                        0, tracker.max_unique_repairs - already_structural
                    )
                self._repair_budget = tracker
                self.last_repair_budget = tracker

        repairs = run_targeted_repairs(
            translated_list,
            structural_failed_indices=[],
            already_repaired_structural_count=already_structural,
            model=self.model,
            target_language=self.target_language,
            context_bundle=self.context_bundle,
            max_repair_ratio=self.max_repair_ratio,
            speed_trim_threshold=self.speed_trim_threshold,
            speed_trim_min_slot_ms=self.speed_trim_min_slot_ms,
            thread_num=max(1, min(self.thread_num, 3)),
            custom_prompt=self.custom_prompt,
            budget_tracker=tracker,
            active_glossary=self._get_active_glossary(),
        )
        if repairs:
            for item in translated_list:
                repaired_text = repairs.get(item.index)
                if repaired_text and repaired_text.strip():
                    item.translated_text = repaired_text
        return translated_list

    def _validate_llm_response(
        self, response_dict: Any, subtitle_dict: Dict[str, str]
    ) -> Tuple[bool, str]:
        """严格验证LLM翻译结果（键集合一致 + 非空有效字符串 + 无编辑指令泄漏）"""
        if self._use_echo_mode:
            validation = validate_echo_batch(
                response_dict, subtitle_dict, self.target_language
            )
            return validation.is_valid, validation.error_message

        if not isinstance(response_dict, dict):
            return (
                False,
                f"Output must be a dict, got {type(response_dict).__name__}. Use format: {{'1': 'text'}}",
            )

        expected_keys = set(subtitle_dict.keys())
        actual_keys = set(response_dict.keys())

        def sort_keys(keys):
            return sorted(
                keys, key=lambda x: (0, int(x)) if str(x).isdigit() else (1, str(x))
            )

        if expected_keys != actual_keys:
            missing = expected_keys - actual_keys
            extra = actual_keys - expected_keys
            error_parts = []
            if missing:
                error_parts.append(
                    f"Missing keys {sort_keys(missing)} - you must translate these items"
                )
            if extra:
                error_parts.append(
                    f"Extra keys {sort_keys(extra)} - these keys are not in input, remove them"
                )
            return (False, "; ".join(error_parts))

        invalid_items: List[str] = []
        for key in sort_keys(expected_keys):
            value = response_dict[key]
            if self.is_reflect:
                if not isinstance(value, dict):
                    invalid_items.append(
                        f"Key '{key}': value must be a dict with non-empty 'native_translation', got {type(value).__name__}"
                    )
                    continue
                if "native_translation" not in value:
                    invalid_items.append(
                        f"Key '{key}': missing 'native_translation' field (found {list(value.keys())})"
                    )
                    continue
            extracted = self._extract_item_text(value)
            if extracted is None:
                invalid_items.append(
                    f"Key '{key}': translation must be a non-empty string without editor notes"
                )

        if invalid_items:
            return (False, "; ".join(invalid_items[:5]))

        return True, ""

    def _get_cache_key(self, chunk: List[SubtitleProcessData]) -> str:
        """生成完整依赖缓存键（含模式、自定义提示词、邻接上下文、渠道与提示词版本）"""
        prompt_text = self._build_system_prompt(chunk)
        prompt_digest = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:16]
        endpoint = normalize_base_url(os.getenv("OPENAI_BASE_URL", ""))
        payload = {
            "schema": TRANSLATE_CACHE_SCHEMA_VERSION,
            "class": self.__class__.__name__,
            "model": self.model,
            "endpoint": endpoint,
            "target_language": self.target_language.value,
            "is_reflect": bool(self.is_reflect),
            "echo_anchoring": bool(self.echo_anchoring),
            "prompt_digest": prompt_digest,
            "chunk": chunk,
        }
        return f"{self.__class__.__name__}:{generate_cache_key(payload)}"
