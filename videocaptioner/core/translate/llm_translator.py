"""LLM翻译器"""

import hashlib
import json
import os
import re
from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import json_repair
import openai

from videocaptioner.core.entities import SubtitleProcessData
from videocaptioner.core.llm.client import call_llm, normalize_base_url
from videocaptioner.core.prompts import get_prompt
from videocaptioner.core.translate.base import (
    TRANSLATE_CACHE_SCHEMA_VERSION,
    BaseTranslator,
    logger,
)
from videocaptioner.core.translate.types import TargetLanguage
from videocaptioner.core.utils.cache import generate_cache_key

MAX_STEPS = 3

# Editor/meta note patterns that must never leak into subtitle text
_LEAKED_NOTE_RE = re.compile(
    r"^\s*[\(（\[]\s*(?:与上一[句条]合并|合并处理|已合并|注[:：]|译注[:：]|Note\s*:|Merged\s+with).*[\)）\]]\s*$",
    re.I,
)
_TOP_LEVEL_KEY_RE = re.compile(r'(?:^|[{,])\s*"([^"]+)"\s*:', re.M)


class DuplicateJSONKeyError(ValueError):
    """Raised when an LLM JSON response contains duplicate keys."""

    def __init__(self, duplicate_keys: List[str]):
        self.duplicate_keys = duplicate_keys
        super().__init__(f"Duplicate JSON keys detected: {duplicate_keys}")


def _parse_json_strict_keys(raw_text: str) -> Any:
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
        # Check for obvious duplicate top-level keys before falling back to json_repair
        top_keys = _TOP_LEVEL_KEY_RE.findall(cleaned)
        dups = [k for k, cnt in Counter(top_keys).items() if cnt > 1]
        if dups:
            raise DuplicateJSONKeyError(dups)
        return json_repair.loads(cleaned)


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

    def _build_system_prompt(self, subtitle_chunk: List[SubtitleProcessData]) -> str:
        prompt_name = "translate/reflect" if self.is_reflect else "translate/standard"
        base_prompt = get_prompt(
            prompt_name,
            target_language=self.target_language,
            custom_prompt=self.custom_prompt,
        )

        extra_sections: List[str] = []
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
            clean_translations = self._agent_loop(prompt, subtitle_dict)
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

    def _agent_loop(
        self, system_prompt: str, subtitle_dict: Dict[str, str]
    ) -> Dict[str, str]:
        """Bounded validation & partial-recovery loop.

        Retains valid items when there are no extra/shifted keys, retrying only
        missing or invalid keys instead of re-generating the entire batch.
        Raises ValueError if any key remains unresolved after MAX_STEPS.
        """
        def sort_keys(keys: Iterable[str]) -> List[str]:
            return sorted(keys, key=lambda x: int(x) if x.isdigit() else x)

        collected: Dict[str, str] = {}
        pending_dict: Dict[str, str] = dict(subtitle_dict)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(pending_dict, ensure_ascii=False)},
        ]
        last_error = "Unknown validation failure"

        for _step in range(self.MAX_STEPS):
            response = call_llm(messages=messages, model=self.model)
            raw_content = response.choices[0].message.content.strip()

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
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(pending_dict, ensure_ascii=False),
                },
            ]
            # Append concise validation hint if structure/empty value was wrong
            messages[0] = {
                "role": "system",
                "content": (
                    system_prompt
                    + f"\n\n<validation_feedback>\nPrevious attempt failed ({last_error}). "
                    f"Return non-empty string translations for EXACTLY these keys: {sort_keys(pending_dict.keys())}.\n</validation_feedback>"
                ),
            }

        unresolved = sort_keys(set(subtitle_dict.keys()) - set(collected.keys()))
        raise ValueError(
            f"LLM translation validation failed after {self.MAX_STEPS} attempts; "
            f"unresolved keys {unresolved}: {last_error}"
        )

    def _validate_llm_response(
        self, response_dict: Any, subtitle_dict: Dict[str, str]
    ) -> Tuple[bool, str]:
        """严格验证LLM翻译结果（键集合一致 + 非空有效字符串 + 无编辑指令泄漏）"""
        if not isinstance(response_dict, dict):
            return (
                False,
                f"Output must be a dict, got {type(response_dict).__name__}. Use format: {{'1': 'text'}}",
            )

        expected_keys = set(subtitle_dict.keys())
        actual_keys = set(response_dict.keys())

        def sort_keys(keys):
            return sorted(keys, key=lambda x: int(x) if str(x).isdigit() else str(x))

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
            "prompt_digest": prompt_digest,
            "chunk": chunk,
        }
        return f"{self.__class__.__name__}:{generate_cache_key(payload)}"
