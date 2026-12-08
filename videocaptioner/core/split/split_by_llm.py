import difflib
import re
import unicodedata
from typing import List, Tuple

from ..llm import call_llm
from ..prompts import get_prompt
from ..utils.logger import setup_logger
from ..utils.text_utils import count_words, is_mainly_cjk

logger = setup_logger("split_by_llm")

MAX_STEPS = 2  # Agent loop max retry count

_LEXICAL_UNIT_RE = re.compile(
    r"https?://[^\s，。！？<>]+|[\w.+-]+@[\w.-]+"
    r"|[+\-−]?\d+(?:[.,:]\d+)*(?:[%‰°])?"
    r"|[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)+(?:/[^\s，。！？<>]*)?"
    r"|[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]"
    r"|[^\W\d_]+(?:['’\-/][^\W\d_]+)*|\w+|[=<>]",
    re.UNICODE,
)


def _lexical_units(text: str) -> List[str]:
    """Keep internal punctuation in numbers, names and technical tokens significant."""
    text = unicodedata.normalize("NFKC", text).replace("’", "'")
    return [m.group().rstrip(".!?,;:") for m in _LEXICAL_UNIT_RE.finditer(text)]


def split_by_llm(
    text: str,
    model: str = "gpt-4o-mini",
    max_word_count_cjk: int = 18,
    max_word_count_english: int = 12,
) -> List[str]:
    """使用LLM进行文本断句（固定使用句子Segments）

    Args:
        text: 待断句的文本
        model: LLM模型名称
        max_word_count_cjk: 中文最大字符数
        max_word_count_english: 英文最大单词数

    Returns:
        断句后的文本列表
    """
    try:
        return _split_with_agent_loop(text, model, max_word_count_cjk, max_word_count_english)
    except Exception as e:
        logger.error(f"Sentence splitting failed: {e}")
        return [text]


def _split_with_agent_loop(
    text: str,
    model: str,
    max_word_count_cjk: int,
    max_word_count_english: int,
) -> List[str]:
    """使用agent loop 建立反馈循环进行文本断句，自动验证和修正"""
    prompt_path = "split/sentence"
    system_prompt = get_prompt(
        prompt_path,
        max_word_count_cjk=max_word_count_cjk,
        max_word_count_english=max_word_count_english,
    )

    user_prompt = f"Please use multiple <br> tags to separate the following sentence:\n{text}"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    for step in range(MAX_STEPS):
        response = call_llm(
            messages=messages,
            model=model,
            temperature=0.1,
        )

        result_text = response.choices[0].message.content

        # 解析结果
        result_text_cleaned = re.sub(r"\n+", "", result_text)
        split_result = [
            segment.strip() for segment in result_text_cleaned.split("<br>") if segment.strip()
        ]

        # 验证结果
        is_valid, error_message = _validate_split_result(
            original_text=text,
            split_result=split_result,
            max_word_count_cjk=max_word_count_cjk,
            max_word_count_english=max_word_count_english,
        )

        if is_valid:
            return split_result

        # 添加反馈到对话
        logger.warning(
            f"Split validation failed. Feedback loop (第{step + 1}次尝试):\n {error_message}\n\n"
        )
        messages.append({"role": "assistant", "content": result_text})
        messages.append(
            {
                "role": "user",
                "content": f"Error: {error_message}\nFix the errors above and output the COMPLETE corrected text with <br> tags (include ALL segments, not just the fixed ones), no explanation.",
            }
        )

    logger.warning("All split attempts failed validation; preserving source for rule fallback")
    return [text]


def _validate_split_result(
    original_text: str,
    split_result: List[str],
    max_word_count_cjk: int,
    max_word_count_english: int,
) -> Tuple[bool, str]:
    """验证断句结果: 内容一致性、Segments数量、长度限制

    Returns: (is_valid, error_feedback)
    """
    # 检查是否为空
    if not split_result:
        return False, "No segments found. Split the text with <br> tags."

    # 检查内容是否被修改（使用difflib精确定位差异，允许标点旁纯空白规范化差异）
    def _norm_punct_ws(s: str) -> str:
        s = re.sub(r"\s+", " ", s).strip()
        return re.sub(r"\s*([,.;:?!，。！？；：\"'“”‘’()\[\]{}（）【】《》「」『』—…-])\s*", r"\1", s)

    original_cleaned = _norm_punct_ws(original_text)
    text_is_cjk = is_mainly_cjk(original_cleaned)

    merged_char = "" if text_is_cjk else " "
    merged = merged_char.join(split_result)
    merged_cleaned = _norm_punct_ws(merged)

    # 使用SequenceMatcher计算相似度和差异
    matcher = difflib.SequenceMatcher(None, original_cleaned, merged_cleaned, autojunk=False)
    similarity_ratio = matcher.ratio()

    # Similarity is diagnostic; permitted punctuation whitespace is already normalized.
    if original_cleaned != merged_cleaned and _lexical_units(original_text) != _lexical_units(merged):
        differences = []
        context_size = 5 if text_is_cjk else 20

        for opcode, a0, a1, b0, b1 in matcher.get_opcodes():
            if opcode == "replace":
                # 获取前后文
                before = original_cleaned[max(0, a0 - context_size) : a0]
                orig_part = original_cleaned[a0:a1]
                after = original_cleaned[a1 : a1 + context_size]

                new_part = merged_cleaned[b0:b1]

                differences.append(f"...{before}[{orig_part}]{after}... → changed to [{new_part}]")

            elif opcode == "delete":
                before = original_cleaned[max(0, a0 - context_size) : a0]
                deleted_part = original_cleaned[a0:a1]
                after = original_cleaned[a1 : a1 + context_size]

                differences.append(f"...{before}[{deleted_part}]{after}... → deleted")

            elif opcode == "insert":
                # 对于插入，显示插入位置的上下文
                before = merged_cleaned[max(0, b0 - context_size) : b0]
                inserted_part = merged_cleaned[b0:b1]
                after = merged_cleaned[b1 : b1 + context_size]

                differences.append(
                    f"Wrongly inserted [{inserted_part}] between '...{before}' and '{after}...'"
                )

        if differences:
            error_msg = f"Content modified (similarity: {similarity_ratio:.1%}):\n"
            error_msg += "\n".join(f"- {diff}" for diff in differences[:5])
            error_msg += "\nKeep original text unchanged, only insert <br> between words."
            return False, error_msg

    # 检查每段长度是否超限
    violations = []
    for i, segment in enumerate(split_result, 1):
        word_count = count_words(segment)

        max_allowed = max_word_count_cjk if text_is_cjk else max_word_count_english

        if word_count > max_allowed:
            segment_preview = segment[:40] + "..." if len(segment) > 40 else segment
            violations.append(
                f"Segment {i} '{segment_preview}': {word_count} {'chars' if text_is_cjk else 'words'} > {max_allowed} limit"
            )

    if violations:
        error_msg = "Length violations:\n" + "\n".join(f"- {v}" for v in violations)
        error_msg += "\n\nSplit these long segments further with <br>, then output the COMPLETE text with ALL segments (not just the fixed ones)."
        return False, error_msg

    return True, ""


if __name__ == "__main__":
    sample_text = "大家好我叫杨玉溪来自有着良好音乐氛围的福建厦门自记事起我眼中的世界就是朦胧的童话书是各色杂乱的线条电视机是颜色各异的雪花小伙伴是只听其声不便骑行的马赛克后来我才知道这是一种眼底黄斑疾病虽不至于失明但终身无法治愈"
    sentences = split_by_llm(sample_text)
    print(f"断句结果 ({len(sentences)} 段):")
    for i, seg in enumerate(sentences, 1):
        print(f"  {i}. {seg}")
