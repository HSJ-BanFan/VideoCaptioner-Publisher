"""翻译器基类"""

import atexit
import contextvars
import re
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Dict, List, Optional, Tuple, TypeGuard, cast

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.entities import SubtitleProcessData
from videocaptioner.core.translate.types import TargetLanguage
from videocaptioner.core.utils.cache import (
    generate_cache_key,
    get_translate_cache,
    is_cache_enabled,
)
from videocaptioner.core.utils.logger import setup_logger

logger = setup_logger("subtitle_translator")

TRANSLATE_CACHE_SCHEMA_VERSION = "v3"
_SENTENCE_END_RE = re.compile(r"[.!?。！？][\"'”’）\)\]】》]*$")


class BaseTranslator(ABC):
    """翻译器基类"""

    def __init__(
        self,
        thread_num: int,
        batch_num: int,
        target_language: TargetLanguage,
        update_callback: Optional[Callable],
        *,
        sentence_aware_batching: bool = False,
    ):
        self.thread_num = thread_num
        self.batch_num = batch_num
        self.target_language = target_language
        self.is_running = True
        self.update_callback = update_callback
        self.sentence_aware_batching = bool(sentence_aware_batching)
        self.executor = None
        self._cache = get_translate_cache()
        self._chunk_neighbors: Dict[int, Tuple[List[str], List[str]]] = {}

        self._init_thread_pool()

    def _init_thread_pool(self):
        """初始化线程池"""
        self.executor = ThreadPoolExecutor(max_workers=self.thread_num)
        atexit.register(self.stop)

    def translate_subtitle(self, subtitle_data: ASRData) -> ASRData:
        """翻译字幕文件"""
        try:
            asr_data = subtitle_data

            translate_data_list = [
                SubtitleProcessData(
                    index=i,
                    original_text=seg.text,
                    raw_text=getattr(seg, "raw_text", ""),
                    start_time=seg.start_time,
                    end_time=seg.end_time,
                    chapter_index=self._resolve_chapter_index(seg.start_time),
                )
                for i, seg in enumerate(asr_data.segments, 1)
            ]

            self._prepare_translate_data(translate_data_list)

            chunks = self._split_chunks(translate_data_list)
            self._build_chunk_neighbors(chunks)
            try:
                translated_list = self._parallel_translate(chunks)
            finally:
                self._chunk_neighbors.clear()

            translated_list.sort(key=lambda item: item.index)
            translated_list = self._post_translate_all(translated_list)

            new_segments = self._set_segments_translated_text(
                asr_data.segments, translated_list
            )

            return ASRData(
                new_segments,
                utterances=asr_data.utterances,
                schema_version=asr_data.schema_version,
                metadata=asr_data.metadata,
            )
        except Exception as e:
            logger.error(f"Translation failed: {str(e)}")
            raise RuntimeError(f"Translation failed: {str(e)}") from e

    def _resolve_chapter_index(self, start_time: int) -> int:
        """解析分章索引（子类可覆写以注入视频章节编号）"""
        return 0

    def _prepare_translate_data(
        self, translate_data_list: List[SubtitleProcessData]
    ) -> None:
        """并行翻译开始前基于完整有序字幕列表的预处理钩子（子类可覆写）"""
        return None

    def _post_translate_all(
        self, translated_list: List[SubtitleProcessData]
    ) -> List[SubtitleProcessData]:
        """全量翻译完成并按 index 排序后的后置钩子（子类可覆写）"""
        return translated_list

    def _build_chunk_neighbors(
        self, chunks: List[List[SubtitleProcessData]], window: int = 2
    ) -> None:
        """Record read-only adjacent source lines before and after each batch."""
        self._chunk_neighbors.clear()
        for idx, chunk in enumerate(chunks):
            if not chunk:
                continue
            prev_lines = (
                [d.original_text for d in chunks[idx - 1][-window:]] if idx > 0 else []
            )
            next_lines = (
                [d.original_text for d in chunks[idx + 1][:window]]
                if idx + 1 < len(chunks)
                else []
            )
            self._chunk_neighbors[chunk[0].index] = (prev_lines, next_lines)

    def _get_chunk_neighbors(
        self, chunk: List[SubtitleProcessData]
    ) -> Tuple[List[str], List[str]]:
        if not chunk:
            return [], []
        return self._chunk_neighbors.get(chunk[0].index, ([], []))

    @staticmethod
    def _ends_natural_sentence(item: SubtitleProcessData) -> bool:
        return bool(_SENTENCE_END_RE.search((item.original_text or "").strip()))

    def _slice_chapter_run(
        self, run: List[SubtitleProcessData]
    ) -> List[List[SubtitleProcessData]]:
        if not self.sentence_aware_batching or self.batch_num <= 1 or len(run) <= self.batch_num:
            return [
                run[j : j + self.batch_num] for j in range(0, len(run), self.batch_num)
            ]

        chunks: List[List[SubtitleProcessData]] = []
        n = len(run)
        pos = 0
        lookahead = max(2, min(6, self.batch_num // 2))
        min_batch = max(1, self.batch_num // 2)

        while pos < n:
            if n - pos <= self.batch_num:
                chunks.append(run[pos:])
                break
            nominal_end = pos + self.batch_num
            cut = nominal_end
            if not self._ends_natural_sentence(run[nominal_end - 1]):
                found_forward = None
                max_end = min(n, nominal_end + lookahead)
                for cand in range(nominal_end + 1, max_end + 1):
                    if self._ends_natural_sentence(run[cand - 1]):
                        found_forward = cand
                        break
                if found_forward is not None:
                    cut = found_forward
                else:
                    found_back = None
                    min_end = pos + min_batch
                    for cand in range(nominal_end - 1, min_end - 1, -1):
                        if self._ends_natural_sentence(run[cand - 1]):
                            found_back = cand
                            break
                    if found_back is not None:
                        cut = found_back
            chunks.append(run[pos:cut])
            pos = cut
        return chunks

    def _split_chunks(
        self, translate_data_list: List[SubtitleProcessData]
    ) -> List[List[SubtitleProcessData]]:
        """将字幕按章节边界优先、再按 batch_num 分割成块（opt-in 模式下尽量在自然句末边界切块）"""
        if not translate_data_list:
            return []
        chunks: List[List[SubtitleProcessData]] = []
        run_start = 0
        current_chapter = translate_data_list[0].chapter_index
        for i in range(1, len(translate_data_list)):
            if translate_data_list[i].chapter_index != current_chapter:
                chunks.extend(self._slice_chapter_run(translate_data_list[run_start:i]))
                run_start = i
                current_chapter = translate_data_list[i].chapter_index
        chunks.extend(self._slice_chapter_run(translate_data_list[run_start:]))
        return chunks

    def _parallel_translate(
        self, chunks: List[List[SubtitleProcessData]]
    ) -> List[SubtitleProcessData]:
        """并行翻译所有字幕块；任一块未通过完整性校验即显式失败，不静默回填原文。"""
        future_to_chunk = {}
        translated_list: List[SubtitleProcessData] = []
        failed_chunks: List[Tuple[int, int, str]] = []

        if self.executor is None:
            raise RuntimeError("Translator thread pool is not initialized")

        for chunk in chunks:
            ctx = contextvars.copy_context()
            future = self.executor.submit(ctx.run, self._safe_translate_chunk, chunk)
            future_to_chunk[future] = chunk

        for future in as_completed(future_to_chunk):
            if not self.is_running:
                break
            chunk = future_to_chunk[future]
            try:
                result = future.result()
                if not self._is_valid_chunk_result(chunk, result):
                    raise ValueError("Translated chunk failed completeness/non-empty validation")
                translated_list.extend(result)
            except Exception as e:
                logger.error(f"Translation chunk failed: {e}")
                start_idx = chunk[0].index if chunk else 0
                end_idx = chunk[-1].index if chunk else 0
                failed_chunks.append((start_idx, end_idx, str(e)))

        if failed_chunks:
            ranges = ", ".join(f"{s}-{e}" for s, e, _ in sorted(failed_chunks))
            first_err = failed_chunks[0][2]
            raise RuntimeError(
                f"Translation incomplete for segment range(s) [{ranges}]: {first_err}"
            )

        return translated_list

    @staticmethod
    def _is_valid_chunk_result(
        source_chunk: List[SubtitleProcessData],
        result_chunk: object,
    ) -> TypeGuard[List[SubtitleProcessData]]:
        """Verify 1-to-1 index/source binding and non-empty string translations."""
        if not isinstance(result_chunk, list) or len(result_chunk) != len(source_chunk):
            return False
        for src, res in zip(source_chunk, result_chunk):
            if not isinstance(res, SubtitleProcessData):
                return False
            if res.index != src.index or res.original_text != src.original_text:
                return False
            if not isinstance(res.translated_text, str) or not res.translated_text.strip():
                return False
        return True

    def _get_cache_key(self, chunk: List[SubtitleProcessData]) -> str:
        """生成缓存键"""
        class_name = self.__class__.__name__
        chunk_key = generate_cache_key(chunk)
        lang = self.target_language.value
        return f"{TRANSLATE_CACHE_SCHEMA_VERSION}:{class_name}:{chunk_key}:{lang}"

    def _safe_translate_chunk(
        self, chunk: List[SubtitleProcessData]
    ) -> List[SubtitleProcessData]:
        """安全的翻译块（遵守全局缓存开关并在缓存命中时重新校验结构完整性）"""
        try:
            cache_key = self._get_cache_key(chunk)
            if is_cache_enabled():
                try:
                    cached_result = self._cache.get(cache_key, default=None)
                except Exception:
                    cached_result = None
                    self._cache.delete(cache_key)
                if cached_result is not None:
                    if self._is_valid_chunk_result(chunk, cached_result):
                        valid_cached = cast(List[SubtitleProcessData], cached_result)
                        if self.update_callback:
                            self.update_callback(valid_cached)
                        return valid_cached
                    self._cache.delete(cache_key)

            result = self._translate_chunk(chunk)
            if not self._is_valid_chunk_result(chunk, result):
                raise ValueError("Translator returned invalid or empty segment translation")

            if self.update_callback:
                self.update_callback(result)

            if is_cache_enabled():
                self._cache.set(cache_key, result, expire=86400 * 7)
            return result

        except Exception as e:
            logger.exception(f"Translation failed: {str(e)}")
            raise

    @staticmethod
    def _set_segments_translated_text(
        original_segments: List[ASRDataSeg], translated_list: List[SubtitleProcessData]
    ) -> List[ASRDataSeg]:
        """设置Subtitle segment的翻译文本，保留原始证据字段并严禁缺失项静默通过"""
        translation_map = {data.index: data.translated_text for data in translated_list}
        missing_indices = []

        for i, seg in enumerate(original_segments, 1):
            text_val = translation_map.get(i, "")
            if not isinstance(text_val, str) or not text_val.strip():
                missing_indices.append(i)
                continue
            seg.translated_text = text_val

        if missing_indices:
            raise ValueError(f"Missing non-empty translation for segment(s): {missing_indices}")

        return original_segments

    @abstractmethod
    def _translate_chunk(
        self, subtitle_chunk: List[SubtitleProcessData]
    ) -> List[SubtitleProcessData]:
        """翻译字幕块"""
        pass

    def stop(self):
        """停止翻译器"""
        if not self.is_running:
            return

        self.is_running = False
        if hasattr(self, "executor") and self.executor is not None:
            try:
                self.executor.shutdown(wait=False, cancel_futures=True)
            except Exception as e:
                logger.error(f"Error closing thread pool: {str(e)}")
            finally:
                self.executor = None
