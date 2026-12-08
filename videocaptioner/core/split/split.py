import atexit
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Union

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.split.split_by_llm import split_by_llm
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.core.utils.text_utils import (
    count_words,
    ending_punctuation,
    is_mainly_cjk,
    is_pure_punctuation,
    is_space_separated_language,
)

logger = setup_logger("subtitle_splitter")

# ==================== 配置常量 ====================

# 字数限制
MAX_WORD_COUNT_CJK = 26  # CJK文本单行最大字数
MAX_WORD_COUNT_ENGLISH = 20  # 英文文本单行最大单词数

# 独立口水词前并入护栏
_EXPLICIT_BOUNDARY_PUNCT_RE = re.compile(r"[!?！？][\"'”’）\)\]】》]*$")
_LEADING_FILLER_RE = re.compile(
    r"^(?:so|uh|um|well|yeah|yep|okay|ok|right|now|and|but|like|actually|basically|you know)[,.\s]*$",
    re.I,
)
_LEADING_FILLER_MAX_DURATION_MS = 750
_LEADING_FILLER_MAX_WORDS = 2
_LEADING_FILLER_MAX_GAP_MS = 350
_LEADING_FILLER_WORD_HEADROOM = 3


def _combine_short_segments(left: ASRDataSeg, right: ASRDataSeg) -> ASRDataSeg:
    def join(a: str, b: str) -> str:
        if is_mainly_cjk(a) and is_mainly_cjk(b):
            return a.strip() + b.strip()
        return f"{a.strip()} {b.strip()}".strip()

    word_map = None
    if left.words is not None or right.words is not None:
        word_map = (left.words or [left]) + (right.words or [right])
    return ASRDataSeg(
        text=join(left.text, right.text),
        start_time=left.start_time,
        end_time=right.end_time,
        translated_text=join(left.translated_text, right.translated_text),
        raw_text=join(left.raw_text or left.text, right.raw_text or right.text),
        words=word_map,
    )


# Segments阈值
SEGMENT_WORD_THRESHOLD = 500  # 长文本Segments阈值(字数)

# 时间间隔
MAX_GAP = 1500  # 允许的最大时间间隔(毫秒)
MERGE_SHORT_GAP = 200  # 短Segments合并时间阈值(毫秒)
MERGE_VERY_SHORT_GAP = 500  # 极短Segments合并时间阈值(毫秒)

# 短Segments合并阈值
MERGE_MIN_WORDS = 5  # 短Segments最小字数阈值
MERGE_VERY_SHORT_WORDS = 3  # 极短Segments字数阈值

# 分割相关
SPLIT_SEARCH_RANGE = 30  # 分割点前后搜索范围
TIME_GAP_WINDOW_SIZE = 5  # 时间间隔窗口大小
TIME_GAP_MULTIPLIER = 3  # 大间隔判断倍数
MIN_GROUP_SIZE = 5  # 最小分组大小

# 规则分割
RULE_SPLIT_GAP = 500  # 规则分割时间间隔阈值(毫秒)
RULE_MIN_SEGMENT_SIZE = 4  # 规则分割最小Segments大小

# 常见词分割
PREFIX_WORD_RATIO = 0.6  # 前缀词分割比例
SUFFIX_WORD_RATIO = 0.4  # 后缀词分割比例

# 匹配相关
MATCH_SIMILARITY_THRESHOLD = 0.5  # 文本匹配相似度阈值
MATCH_MAX_SHIFT = 30  # 匹配滑动窗口最大偏移
MATCH_MAX_UNMATCHED = 5  # 允许的最大未匹配句子数
MATCH_LARGE_SHIFT = 100  # 未匹配时的大偏移量


def _merge_isolated_leading_fillers(
    segments: List[ASRDataSeg],
    *,
    max_word_count_cjk: int = MAX_WORD_COUNT_CJK,
    max_word_count_english: int = MAX_WORD_COUNT_ENGLISH,
) -> List[ASRDataSeg]:
    """Join short clause prefixes and isolated closers to their continuous host clause.

    Any segment ending with explicit question/exclamation punctuation ('[!?！？]'
    before optional closing quotes/brackets) is never treated as a leading filler
    or merged forward (e.g. 'Why?', 'What?', 'Stop!', 'Right?', 'Okay?', 'So?').
    """
    if len(segments) < 2:
        return list(segments)

    merged: List[ASRDataSeg] = [
        ASRDataSeg(
            text=seg.text,
            start_time=seg.start_time,
            end_time=seg.end_time,
            translated_text=seg.translated_text,
            raw_text=seg.raw_text,
            words=list(seg.words) if seg.words is not None else None,
        )
        for seg in segments
    ]

    for i in range(len(merged) - 2, -1, -1):
        cur = merged[i]
        nxt = merged[i + 1]
        cur_text = cur.text.strip()
        nxt_text = nxt.text.strip()
        if not cur_text or not nxt_text:
            continue

        duration = cur.end_time - cur.start_time
        if duration < 0 or duration > _LEADING_FILLER_MAX_DURATION_MS:
            continue
        word_count = count_words(cur_text)
        punctuation = ending_punctuation(cur_text)
        short_prefix = word_count <= 3 and punctuation in {",", ";", ":", "，", "；", "：", "—"}
        if word_count > _LEADING_FILLER_MAX_WORDS and not short_prefix:
            continue
        if _EXPLICIT_BOUNDARY_PUNCT_RE.search(cur_text):
            continue
        if not _LEADING_FILLER_RE.match(cur_text) and not short_prefix:
            continue

        gap = nxt.start_time - cur.end_time
        if gap < 0 or gap > _LEADING_FILLER_MAX_GAP_MS:
            continue

        if is_mainly_cjk(cur_text) and is_mainly_cjk(nxt_text):
            combined_text = f"{cur_text}{nxt_text}"
        else:
            combined_text = f"{cur_text} {nxt_text}"

        max_words = max_word_count_cjk if is_mainly_cjk(combined_text) else max_word_count_english
        if count_words(combined_text) > max_words + _LEADING_FILLER_WORD_HEADROOM:
            continue

        merged[i + 1] = _combine_short_segments(cur, nxt)
        del merged[i]

    i = 1
    while i < len(merged):
        previous, current = merged[i - 1], merged[i]
        gap = current.start_time - previous.end_time
        limit = (
            max_word_count_cjk
            if is_mainly_cjk(previous.text + current.text)
            else max_word_count_english
        )
        combined = _combine_short_segments(previous, current)
        if (
            0 <= current.end_time - current.start_time <= _LEADING_FILLER_MAX_DURATION_MS
            and count_words(current.text) <= 2
            and ending_punctuation(current.text) in {".", "。"}
            and ending_punctuation(previous.text) not in {".", "。", "!", "?", "！", "？"}
            and 0 <= gap <= _LEADING_FILLER_MAX_GAP_MS
            and count_words(combined.text) <= limit + _LEADING_FILLER_WORD_HEADROOM
        ):
            merged[i - 1] = combined
            del merged[i]
            i = max(1, i - 1)
        else:
            i += 1

    return merged


def preprocess_segments(segments: List[ASRDataSeg], need_lower: bool = True) -> List[ASRDataSeg]:
    """预处理ASRSegments

    1. 移除纯标点符号的Segments
    2. 为需要空格分隔的语言添加空格（英语、俄语、阿拉伯语等，不包括CJK）

    Args:
        segments: ASR数据Segments列表
        need_lower: 是否转小写（仅对拉丁和西里尔字母有效）

    Returns:
        处理后的Segments列表
    """
    new_segments = []
    for seg in segments:
        if not is_pure_punctuation(seg.text):
            text = seg.text.strip()
            # 检查是否为需要空格分隔的语言（不包括CJK）
            if is_space_separated_language(text):
                if need_lower:
                    text = text.lower()
                seg.text = text + " "
            new_segments.append(seg)
    return new_segments


class SubtitleSplitter:
    """字幕智能分割器

    使用LLM进行语义Segments,支持缓存、并发处理和规则降级。
    """

    def __init__(
        self,
        thread_num,
        model,
        max_word_count_cjk: int = MAX_WORD_COUNT_CJK,
        max_word_count_english: int = MAX_WORD_COUNT_ENGLISH,
    ):
        """初始化分割器

        Args:
            thread_num: 并发线程数
            model: LLM模型名称
            max_word_count_cjk: CJK最大字数
            max_word_count_english: 英文最大单词数
        """
        self.thread_num = thread_num
        self.model = model
        self.max_word_count_cjk = max_word_count_cjk
        self.max_word_count_english = max_word_count_english
        self.is_running = True
        self._init_thread_pool()

    def _init_thread_pool(self):
        """初始化线程池并注册清理"""
        self.executor = ThreadPoolExecutor(max_workers=self.thread_num)
        atexit.register(self.stop)

    def split_subtitle(self, subtitle_data: Union[str, ASRData]) -> ASRData:
        """分割字幕(主入口)

        处理流程:
        1. Reading并预处理字幕
        2. 按字数Segments
        3. 并发调用LLM处理
        4. 合并结果并优化

        Args:
            subtitle_data: 字幕文件路径或ASRData对象

        Returns:
            分割后的ASRData对象

        Raises:
            RuntimeError: Raised on split failure
        """
        try:
            # 1. Reading字幕
            if isinstance(subtitle_data, str):
                asr_data = ASRData.from_subtitle_file(subtitle_data)
            else:
                asr_data = subtitle_data

            if not asr_data.is_word_timestamp():
                asr_data = asr_data.split_to_word_segments()

            # 2. 预处理
            asr_data.segments = preprocess_segments(asr_data.segments, need_lower=False)
            txt = asr_data.to_txt().replace("\n", "")

            # 3. 确定Segments数并分割
            total_word_count = count_words(txt)
            num_segments = self._determine_num_segments(total_word_count)
            logger.debug(
                f"Based on word count {total_word_count},determined segment count: {num_segments}"
            )

            asr_data_list = self._split_asr_data(asr_data, num_segments)

            # 4. 并发处理
            processed_segments = self._process_segments(asr_data_list)

            # 5. 合并并优化
            final_segments = self._merge_processed_segments(processed_segments)
            final_segments = self._merge_isolated_leading_fillers(final_segments)
            if re.sub(r"\s", "", "".join(seg.text for seg in final_segments)) != re.sub(r"\s", "", txt):
                raise ValueError("Split output changed or omitted source text")

            return ASRData(final_segments)

        except Exception as e:
            logger.error(f"Split failed:{str(e)}")
            raise RuntimeError(f"Split failed:{str(e)}")

    def _determine_num_segments(
        self, word_count: int, threshold: int = SEGMENT_WORD_THRESHOLD
    ) -> int:
        """Based on word count确定Segments数

        Args:
            word_count: 总字数
            threshold: 每段目标字数

        Returns:
            Segments数(最小为1)
        """
        num_segments = word_count // threshold
        if word_count % threshold > 0:
            num_segments += 1
        return max(1, num_segments)

    def _split_asr_data(self, asr_data: ASRData, num_segments: int) -> List[ASRData]:
        """按时间间隔智能分割长文本

        策略:
        1. 计算平均分割点
        2. 在分割点附近寻找最大时间间隔
        3. 在间隔处切分以保证语义完整

        Args:
            asr_data: ASR数据对象
            num_segments: 目标Segments数

        Returns:
            分割后的ASRData列表
        """
        total_segs = len(asr_data.segments)
        total_word_count = count_words(asr_data.to_txt())
        words_per_segment = total_word_count // num_segments

        if num_segments <= 1 or total_segs <= num_segments:
            return [asr_data]

        # 计算初始分割点
        split_indices = [i * words_per_segment for i in range(1, num_segments)]

        # 调整分割点:在附近寻找最大时间间隔
        adjusted_split_indices = []
        for split_point in split_indices:
            start = max(0, split_point - SPLIT_SEARCH_RANGE)
            end = min(total_segs - 1, split_point + SPLIT_SEARCH_RANGE)

            # 寻找最大间隔点
            max_gap = -1
            best_index = split_point

            for j in range(start, end):
                gap = asr_data.segments[j + 1].start_time - asr_data.segments[j].end_time
                if gap > max_gap:
                    max_gap = gap
                    best_index = j

            adjusted_split_indices.append(best_index)

        # 去重并排序
        adjusted_split_indices = sorted(list(set(adjusted_split_indices)))

        # 执行分割
        segments = []
        prev_index = 0
        for index in adjusted_split_indices:
            part = ASRData(asr_data.segments[prev_index : index + 1])
            segments.append(part)
            prev_index = index + 1

        if prev_index < total_segs:
            part = ASRData(asr_data.segments[prev_index:])
            segments.append(part)

        return segments

    def _process_segments(self, asr_data_list: List[ASRData]) -> List[List[ASRDataSeg]]:
        """并发处理AllSegments"""
        futures = []
        for asr_data in asr_data_list:
            if not self.executor:
                raise ValueError("Thread pool not initialized")
            future = self.executor.submit(self._process_single_segment, asr_data)
            futures.append(future)

        processed_segments = []
        for future in as_completed(futures):
            if not self.is_running:
                raise RuntimeError("Subtitle splitting was cancelled")
            try:
                result = future.result()
                processed_segments.append(result)
            except Exception as e:
                raise RuntimeError(f"Segment processing failed:{str(e)}") from e

        return processed_segments

    def _process_single_segment(self, asr_data_part: ASRData) -> List[ASRDataSeg]:
        """处理单个Segments(带重试和降级)"""
        if not asr_data_part.segments:
            return []
        try:
            return self._process_by_llm(asr_data_part.segments)
        except Exception as e:
            logger.warning(f"LLM processing failed, falling back to rules: {str(e)}")
            return self._process_by_rules(asr_data_part.segments)

    def _process_by_llm(self, segments: List[ASRDataSeg]) -> List[ASRDataSeg]:
        """使用LLM进行智能Segments

        Args:
            segments: ASRSegments列表

        Returns:
            处理后的Segments列表
        """
        txt = "".join([seg.text for seg in segments])
        logger.debug(f"Calling API for segmentation,text length: {count_words(txt)}")

        sentences = split_by_llm(
            text=txt,
            model=self.model,
            max_word_count_cjk=self.max_word_count_cjk,
            max_word_count_english=self.max_word_count_english,
        )

        return self._merge_segments_based_on_sentences(segments, sentences)

    def _process_by_rules(self, segments: List[ASRDataSeg]) -> List[ASRDataSeg]:
        """Use bounded sentence/clause fallback while retaining the ordered source words."""
        from .sentence_grouper import group_words_to_sentences

        return group_words_to_sentences(
            ASRData(segments),
            max_words_en=self.max_word_count_english,
            max_chars_cjk=self.max_word_count_cjk,
            pause_gap_ms=RULE_SPLIT_GAP,
            llm_model=None,
        ).segments

    def _group_by_time_gaps(
        self,
        segments: List[ASRDataSeg],
        max_gap: int = MAX_GAP,
        check_large_gaps: bool = False,
    ) -> List[List[ASRDataSeg]]:
        """Grouped by time gaps

        Args:
            segments: Segments列表
            max_gap: 最大允许间隔(ms)
            check_large_gaps: 是否检查异常大间隔

        Returns:
            分组后的列表
        """
        if not segments:
            return []

        result = []
        current_group = [segments[0]]
        recent_gaps = []

        for i in range(1, len(segments)):
            time_gap = segments[i].start_time - segments[i - 1].end_time

            # 检查异常大间隔
            if check_large_gaps:
                recent_gaps.append(time_gap)
                if len(recent_gaps) > TIME_GAP_WINDOW_SIZE:
                    recent_gaps.pop(0)
                if len(recent_gaps) == TIME_GAP_WINDOW_SIZE:
                    avg_gap = sum(recent_gaps) / len(recent_gaps)
                    if (
                        time_gap > avg_gap * TIME_GAP_MULTIPLIER
                        and len(current_group) > MIN_GROUP_SIZE
                    ):
                        result.append(current_group)
                        current_group = []
                        recent_gaps = []

            # 超过最大间隔则分组
            if time_gap > max_gap:
                result.append(current_group)
                current_group = []
                recent_gaps = []

            current_group.append(segments[i])

        if current_group:
            result.append(current_group)

        return result

    def _split_by_common_words(self, segments: List[ASRDataSeg]) -> List[List[ASRDataSeg]]:
        """在常见连接词处分割

        Args:
            segments: ASRSegments列表

        Returns:
            分割后的分组列表
        """
        # 前缀分割词(在这些词前面分割)
        prefix_split_words = {
            # 英文
            "and",
            "or",
            "but",
            "if",
            "then",
            "because",
            "as",
            "until",
            "while",
            "what",
            "when",
            "where",
            "nor",
            "yet",
            "so",
            "for",
            "however",
            "moreover",
            # 中文
            "和",
            "及",
            "与",
            "但",
            "而",
            "或",
            "因",
            "我",
            "你",
            "他",
            "她",
            "它",
            "咱",
            "您",
            "这",
            "那",
            "哪",
        }

        # 后缀分割词(在这些词后面分割)
        suffix_split_words = {
            # 标点
            ".",
            ",",
            "!",
            "?",
            "。",
            "，",
            "！",
            "？",
            # 中文语气词
            "的",
            "了",
            "着",
            "过",
            "吗",
            "呢",
            "吧",
            "啊",
            "呀",
            "嘛",
            "啦",
            # 英文代词
            "mine",
            "yours",
            "hers",
            "its",
            "ours",
            "theirs",
            "either",
            "neither",
        }

        result = []
        current_group = []

        for i, seg in enumerate(segments):
            max_word_count = (
                self.max_word_count_cjk if is_mainly_cjk(seg.text) else self.max_word_count_english
            )

            # 前缀词分割
            if any(seg.text.lower().startswith(word) for word in prefix_split_words) and len(
                current_group
            ) >= int(max_word_count * PREFIX_WORD_RATIO):
                result.append(current_group)
                logger.debug(f"Split before prefix word {seg.text} ")
                current_group = []

            # 后缀词分割
            if (
                i > 0
                and any(segments[i - 1].text.lower().endswith(word) for word in suffix_split_words)
                and len(current_group) >= int(max_word_count * SUFFIX_WORD_RATIO)
            ):
                result.append(current_group)
                logger.debug(f"Split after suffix word {segments[i - 1].text} ")
                current_group = []

            current_group.append(seg)

        if current_group:
            result.append(current_group)

        return result

    def _split_long_segment(self, segments: List[ASRDataSeg]) -> List[ASRDataSeg]:
        """Keep valid model groups intact; use natural boundaries for oversized groups."""
        if not segments:
            return []
        text = "".join(seg.text for seg in segments).strip()
        limit = self.max_word_count_cjk if is_mainly_cjk(text) else self.max_word_count_english
        if count_words(text) <= limit or len(segments) < RULE_MIN_SEGMENT_SIZE:
            return [
                ASRDataSeg(
                    text, segments[0].start_time, segments[-1].end_time, words=list(segments)
                )
            ]
        return self._process_by_rules(segments)

    def _merge_processed_segments(
        self, processed_segments: List[List[ASRDataSeg]]
    ) -> List[ASRDataSeg]:
        """合并All处理后的Segments并排序"""
        final_segments = []
        for segments in processed_segments:
            final_segments.extend(segments)

        final_segments.sort(key=lambda seg: seg.start_time)
        return final_segments

    def _merge_isolated_leading_fillers(self, segments: List[ASRDataSeg]) -> List[ASRDataSeg]:
        """Fold standalone leading filler fragments into the following semantic segment."""
        return _merge_isolated_leading_fillers(
            segments,
            max_word_count_cjk=self.max_word_count_cjk,
            max_word_count_english=self.max_word_count_english,
        )

    def merge_short_segment(self, segments: List[ASRDataSeg]) -> None:
        """deprecated
        合并短Segments优化

        合并条件:
        1. 时间间隔小 + 字数少
        2. 合并后不超过最大字数限制

        Args:
            segments: Segments列表(原地修改)
        """
        if not segments:
            return

        i = 0
        while i < len(segments) - 1:
            current_seg = segments[i]
            next_seg = segments[i + 1]

            time_gap = abs(next_seg.start_time - current_seg.end_time)
            current_words = count_words(current_seg.text)
            next_words = count_words(next_seg.text)
            total_words = current_words + next_words
            max_word_count = (
                self.max_word_count_cjk
                if is_mainly_cjk(current_seg.text)
                else self.max_word_count_english
            )

            # 判断是否合并
            should_merge = (
                time_gap < MERGE_SHORT_GAP
                and (current_words < MERGE_MIN_WORDS or next_words < MERGE_MIN_WORDS)
                and total_words <= max_word_count
            ) or (
                time_gap < MERGE_VERY_SHORT_GAP
                and (current_words < MERGE_VERY_SHORT_WORDS or next_words < MERGE_VERY_SHORT_WORDS)
                and total_words <= max_word_count
            )

            if should_merge:
                logger.debug(
                    f"合并短Segments: {current_seg.text} + {next_seg.text} (间隔:{time_gap}ms)"
                )

                # 合并文本
                if is_mainly_cjk(current_seg.text):
                    current_seg.text += next_seg.text
                else:
                    current_seg.text += " " + next_seg.text
                current_seg.end_time = next_seg.end_time

                segments.pop(i + 1)
            else:
                i += 1

    def _merge_segments_based_on_sentences(
        self,
        segments: List[ASRDataSeg],
        sentences: List[str],
        max_unmatched: int = MATCH_MAX_UNMATCHED,
    ) -> List[ASRDataSeg]:
        """Reanchor model breakpoints to the complete original word stream."""

        from .sentence_grouper import reanchor_breakpoints_to_words

        groups = reanchor_breakpoints_to_words(segments, sentences)
        if groups is None:
            raise ValueError("Model split boundaries cannot be anchored to the original words")
        result: List[ASRDataSeg] = []
        for group in groups:
            for continuous in self._group_by_time_gaps(group, max_gap=MAX_GAP):
                result.extend(self._split_long_segment(continuous))
        return result

    def stop(self):
        """停止分割器并清理资源"""
        if not self.is_running:
            return
        self.is_running = False
        if hasattr(self, "executor") and self.executor is not None:
            try:
                self.executor.shutdown(wait=False, cancel_futures=True)
            except Exception as e:
                logger.error(f"Error closing thread pool:{str(e)}")
            finally:
                self.executor = None
