"""Offline unit tests for Module A (ASRDataSeg/SubtitleProcessData) & Module B (sentence_grouper)."""

from __future__ import annotations

import re
from typing import List

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.entities import SubtitleProcessData
from videocaptioner.core.split import sentence_grouper
from videocaptioner.core.split import split as split_module
from videocaptioner.core.split.sentence_grouper import (
    MIN_ANCHOR_SIMILARITY,
    _extract_skeleton,
    cjk_display_weight,
    group_words_to_sentences,
    reanchor_breakpoints_to_words,
    split_chinese_clauses_balanced,
    split_translated_sentences_for_display,
)
from videocaptioner.core.split.split import (
    MAX_WORD_COUNT_CJK,
    MAX_WORD_COUNT_ENGLISH,
    SubtitleSplitter,
    _merge_isolated_leading_fillers,
)


def _make_word_segs(
    tokens: List[str],
    *,
    start_ms: int = 0,
    word_dur_ms: int = 200,
    gap_ms: int = 50,
    custom_gaps: dict[int, int] | None = None,
) -> List[ASRDataSeg]:
    """Helper to synthesize monotonic word-level ASRDataSegs.

    custom_gaps maps word index `i` to the gap (ms) AFTER word `i`.
    """
    custom_gaps = custom_gaps or {}
    segs: List[ASRDataSeg] = []
    t = start_ms
    for i, tok in enumerate(tokens):
        s = t
        e = s + word_dur_ms
        segs.append(ASRDataSeg(tok, s, e))
        t = e + custom_gaps.get(i, gap_ms)
    return segs


class TestModuleADataContracts:
    """Backward compatibility contracts for ASRDataSeg and SubtitleProcessData."""

    def test_asr_data_seg_words_default_and_not_serialized_in_to_json(self):
        w1 = ASRDataSeg("Hello", 0, 200)
        w2 = ASRDataSeg("world.", 250, 500)
        seg_no_words = ASRDataSeg("Plain", 0, 500)
        assert seg_no_words.words is None

        seg_with_words = ASRDataSeg(
            "Hello world.",
            0,
            500,
            translated_text="你好世界。",
            words=[w1, w2],
        )
        assert seg_with_words.words == [w1, w2]

        asr = ASRData([seg_with_words])
        json_out = asr.to_json()
        assert list(json_out.keys()) == ["1"]
        assert set(json_out["1"].keys()) == {
            "start_time",
            "end_time",
            "original_subtitle",
            "translated_subtitle",
        }
        assert "words" not in json_out["1"]

        asr.remove_punctuation()
        assert asr.segments[0].translated_text == "你好世界"
        assert asr.segments[0].words == [w1, w2]

    def test_subtitle_process_data_backward_compatible_defaults(self):
        legacy = SubtitleProcessData(index=1, original_text="Hello")
        assert legacy.translated_text == ""
        assert legacy.optimized_text == ""
        assert legacy.raw_text == ""
        assert legacy.start_time == 0
        assert legacy.end_time == 0
        assert legacy.chapter_index == 0

        positional = SubtitleProcessData(2, "Hi", "嗨", "Hi!", "hi")
        assert positional.start_time == 0
        assert positional.end_time == 0
        assert positional.chapter_index == 0

        full = SubtitleProcessData(
            index=3,
            original_text="Test",
            start_time=1000,
            end_time=4500,
            chapter_index=2,
        )
        assert full.start_time == 1000
        assert full.end_time == 4500
        assert full.chapter_index == 2


class TestSkeletonReanchoring:
    """Tests for _extract_skeleton and reanchor_breakpoints_to_words."""

    def test_extract_skeleton_nfkd_and_offsets(self):
        chars, offsets = _extract_skeleton("Café Ａ1! 你好")
        assert "".join(chars) == "cafea1你好"
        assert len(chars) == len(offsets)
        assert offsets[0] == 0
        assert offsets[-1] == len("Café Ａ1! 你好") - 1

    def test_reanchor_tolerates_case_fullwidth_and_punctuation_tweaks(self):
        words = _make_word_segs(
            [
                "I",
                "think",
                "Wayfinder",
                "works",
                "well",
                "and",
                "then",
                "we",
                "ship",
                "v1.2",
                "fast",
            ]
        )
        original_snapshot = [(w.text, w.start_time, w.end_time) for w in words]

        # Fullwidth/case/punctuation tweaks should still achieve >= 0.96 skeleton similarity
        llm_lines = [
            "i think Ｗayfinder works well,",
            "and then we ship v1.2 fast!",
        ]
        groups = reanchor_breakpoints_to_words(words, llm_lines)
        assert groups is not None
        assert len(groups) == 2
        assert [w.text for w in groups[0]] == ["I", "think", "Wayfinder", "works", "well"]
        assert [w.text for w in groups[1]] == ["and", "then", "we", "ship", "v1.2", "fast"]

        # Source ASRDataSeg instances must never be mutated
        assert [(w.text, w.start_time, w.end_time) for w in words] == original_snapshot

    def test_reanchor_rejects_heavy_rewrite_below_threshold(self):
        words = _make_word_segs(
            [
                "We",
                "built",
                "a",
                "lightweight",
                "tool",
                "to",
                "plan",
                "complex",
                "tasks",
            ]
        )
        llm_lines = [
            "This completely rewritten line",
            "does not match the original transcript at all",
        ]
        assert reanchor_breakpoints_to_words(words, llm_lines) is None
        assert MIN_ANCHOR_SIMILARITY == 0.96

    def test_reanchor_insert_at_line_end_does_not_steal_next_word(self):
        words = _make_word_segs(
            [
                "We",
                "configured",
                "the",
                "entire",
                "pipeline",
                "yesterday",
                "morning",
                "and",
                "deployed",
                "everything",
                "safely",
                "today",
            ]
        )
        # Single extra character 's' inserted at end of line 1 ("mornings")
        llm_lines = [
            "We configured the entire pipeline yesterday mornings",
            "and deployed everything safely today",
        ]
        groups = reanchor_breakpoints_to_words(words, llm_lines)
        assert groups is not None
        assert len(groups) == 2
        assert groups[0][-1].text == "morning"
        assert groups[1][0].text == "and"

    def test_reanchor_empty_inputs_return_none(self):
        words = _make_word_segs(["hello", "world"])
        assert reanchor_breakpoints_to_words([], ["hello"]) is None
        assert reanchor_breakpoints_to_words(words, []) is None
        assert reanchor_breakpoints_to_words(words, ["...", "   "]) is None


class TestGroupWordsToSentences:
    """Tests for word-level and fragment-level natural sentence grouping."""

    def test_english_punctuated_stream_abbreviations_decimals_and_pauses(self):
        tokens = [
            "Hello",
            "Dr.",
            "Smith,",
            "e.g.",
            "version",
            "3.5",
            "works.",
            "Next",
            "sentence",
            "without",
            "period",
            "after",
            "pause",
            "starts",
            "here.",
        ]
        # 900ms silence after "period" (index 10)
        words = _make_word_segs(tokens, custom_gaps={10: 900})
        asr = ASRData(words)
        assert asr.is_word_timestamp()

        grouped = group_words_to_sentences(asr)
        assert len(grouped.segments) == 3

        s0, s1, s2 = grouped.segments
        assert s0.text == "Hello Dr. Smith, e.g. version 3.5 works."
        assert s0.start_time == words[0].start_time
        assert s0.end_time == words[6].end_time
        assert s0.words is not None
        assert [w.text for w in s0.words] == tokens[:7]

        assert s1.text == "Next sentence without period"
        assert s1.words is not None
        assert [w.text for w in s1.words] == tokens[7:11]

        assert s2.text == "after pause starts here."
        assert s2.words is not None
        assert [w.text for w in s2.words] == tokens[11:]

    def test_short_complete_questions_and_exclamations_keep_boundary_with_zero_gap(self):
        # Exact regression from contract test: "Why?" + "Because the UI forces two steps."
        words = _make_word_segs(
            ["Why?", "Because", "the", "UI", "forces", "two", "steps."],
            start_ms=0,
            word_dur_ms=250,
            gap_ms=0,
        )
        grouped = group_words_to_sentences(ASRData(words))
        assert len(grouped.segments) == 2

        q_seg, a_seg = grouped.segments
        assert q_seg.text == "Why?"
        assert q_seg.start_time == 0
        assert q_seg.end_time == 250
        assert q_seg.words == [words[0]]

        assert a_seg.text == "Because the UI forces two steps."
        assert a_seg.start_time == 250
        assert a_seg.end_time == 1750
        assert a_seg.words == words[1:]

        # "What?" + answer (gap=0)
        what_words = _make_word_segs(
            ["What?", "It", "just", "rebuilds", "automatically."],
            word_dur_ms=200,
            gap_ms=0,
        )
        grouped_what = group_words_to_sentences(ASRData(what_words))
        assert [s.text for s in grouped_what.segments] == [
            "What?",
            "It just rebuilds automatically.",
        ]

        # "Stop!" + next sentence (gap=0)
        stop_words = _make_word_segs(
            ["Stop!", "Do", "not", "merge", "that", "PR."],
            word_dur_ms=200,
            gap_ms=0,
        )
        grouped_stop = group_words_to_sentences(ASRData(stop_words))
        assert [s.text for s in grouped_stop.segments] == [
            "Stop!",
            "Do not merge that PR.",
        ]

        # Period guard on 1-word list markers ("1.") stays safe
        guarded = _make_word_segs(
            ["1.", "Dr.", "Smith", "uses", "e.g.", "3.5", "here."],
            word_dur_ms=200,
            gap_ms=0,
        )
        grouped_guarded = group_words_to_sentences(ASRData(guarded))
        assert len(grouped_guarded.segments) == 1
        assert grouped_guarded.segments[0].text == "1. Dr. Smith uses e.g. 3.5 here."

        # Explicit [!?！？] boundary precedence: even filler words ending in ?/! stay separate
        for token, answer_tokens in (
            ("Right?", ["No,", "keep", "the", "record."]),
            ("Okay?", ["Yes,", "keep", "the", "record."]),
            ("So?", ["Let's", "move", "on."]),
            ('"Right?"', ["No,", "keep", "the", "record."]),
        ):
            words_q = _make_word_segs(
                [token, *answer_tokens],
                word_dur_ms=150,
                gap_ms=0,
            )
            grouped_q = group_words_to_sentences(ASRData(words_q))
            assert [s.text for s in grouped_q.segments] == [
                token,
                " ".join(answer_tokens),
            ]

            # Fragment-level input must also preserve explicit [!?！？] boundaries
            frags_q = [
                ASRDataSeg(token, 0, 150),
                ASRDataSeg(" ".join(answer_tokens), 150, 1800),
            ]
            grouped_frag_q = group_words_to_sentences(ASRData(frags_q))
            assert [s.text for s in grouped_frag_q.segments] == [
                token,
                " ".join(answer_tokens),
            ]

        # Non-question fillers ("Right,", "Okay,") still fold cleanly into the next sentence
        for filler in ("Right,", "Okay,", "So,"):
            frags_f = [
                ASRDataSeg(filler, 0, 150),
                ASRDataSeg("keep the record.", 200, 1800),
            ]
            grouped_f = group_words_to_sentences(ASRData(frags_f))
            assert [s.text for s in grouped_f.segments] == [f"{filler} keep the record."]

    def test_leading_filler_so_merges_into_next_sentence(self):
        # Case 1: Word-level stream where "So." has terminal period + 350ms gap
        words = [
            ASRDataSeg("We", 0, 200),
            ASRDataSeg("finished", 250, 500),
            ASRDataSeg("that.", 550, 900),
            ASRDataSeg("So.", 1000, 1150),  # 0.15s filler with period
            ASRDataSeg("Let's", 1500, 1750),  # 350ms gap -> triggers Condition 1, then filler merge
            ASRDataSeg("look", 1800, 2000),
            ASRDataSeg("at", 2050, 2200),
            ASRDataSeg("Wayfinder.", 2250, 2700),
        ]
        grouped = group_words_to_sentences(ASRData(words))
        assert len(grouped.segments) == 2
        assert grouped.segments[0].text == "We finished that."
        assert grouped.segments[1].text == "So. Let's look at Wayfinder."
        assert grouped.segments[1].start_time == 1000
        assert grouped.segments[1].end_time == 2700
        assert grouped.segments[1].words is not None
        assert grouped.segments[1].words[0].text == "So."

        # Case 2: Word-level stream with 0.15s "So," comma
        words_comma = [
            ASRDataSeg("Done", 0, 200),
            ASRDataSeg("here.", 250, 500),
            ASRDataSeg("So,", 600, 750),  # 0.15s
            ASRDataSeg("let's", 900, 1100),
            ASRDataSeg("begin.", 1150, 1500),
        ]
        grouped_comma = group_words_to_sentences(ASRData(words_comma))
        assert len(grouped_comma.segments) == 2
        assert grouped_comma.segments[1].text == "So, let's begin."

        # Case 3: Fragment SRT where "So," is its own 0.15s segment
        frags = [
            ASRDataSeg("We finished the setup.", 0, 1200),
            ASRDataSeg("So,", 1300, 1450),
            ASRDataSeg("let's open the terminal now.", 1600, 3200),
        ]
        grouped_frag = group_words_to_sentences(ASRData(frags))
        assert len(grouped_frag.segments) == 2
        assert grouped_frag.segments[1].text == "So, let's open the terminal now."
        assert grouped_frag.segments[1].words is not None
        assert len(grouped_frag.segments[1].words) == 2

    def test_leading_filler_does_not_merge_across_large_gap(self):
        words = [
            ASRDataSeg("So.", 0, 150),
            ASRDataSeg("Let's", 900, 1100),  # 750ms gap > 350ms
            ASRDataSeg("begin.", 1150, 1500),
        ]
        grouped = group_words_to_sentences(ASRData(words))
        assert len(grouped.segments) == 2
        assert grouped.segments[0].text == "So."

    def test_rule_split_priority_comma_gap_conjunction(self):
        # 16 words exceeding max_words_en=10, comma at index 7
        tokens = [
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight,",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
        ]
        words = _make_word_segs(tokens, word_dur_ms=100, gap_ms=50)
        grouped = group_words_to_sentences(ASRData(words), max_words_en=10)
        assert len(grouped.segments) == 2
        assert grouped.segments[0].text.endswith("eight,")
        assert grouped.segments[1].text.startswith("nine")

        # No commas, inter-word gap >= 220ms at index 7
        tokens_plain = [t.rstrip(",") for t in tokens]
        words_gap = _make_word_segs(
            tokens_plain, word_dur_ms=100, gap_ms=50, custom_gaps={7: 300}
        )
        grouped_gap = group_words_to_sentences(ASRData(words_gap), max_words_en=10)
        assert len(grouped_gap.segments) == 2
        assert grouped_gap.segments[0].text.endswith("eight")
        assert grouped_gap.segments[1].text.startswith("nine")

        # No commas, no big gap, conjunction "because" at index 8
        tokens_conj = list(tokens_plain)
        tokens_conj[8] = "because"
        words_conj = _make_word_segs(tokens_conj, word_dur_ms=100, gap_ms=50)
        grouped_conj = group_words_to_sentences(ASRData(words_conj), max_words_en=10)
        assert len(grouped_conj.segments) == 2
        assert grouped_conj.segments[1].text.startswith("because")

    def test_unpunctuated_long_stream_uses_llm_and_falls_back_on_low_similarity(
        self, monkeypatch
    ):
        tokens = [f"word{i}" for i in range(40)]
        words = _make_word_segs(tokens, word_dur_ms=100, gap_ms=40)
        asr = ASRData(words)

        calls: List[str] = []

        def fake_split_ok(text: str, **kwargs):
            calls.append(text)
            return [
                " ".join(tokens[:20]),
                " ".join(tokens[20:]),
            ]

        monkeypatch.setattr(sentence_grouper, "split_by_llm", fake_split_ok)
        grouped = group_words_to_sentences(asr, max_words_en=28, llm_model="mock-llm")
        assert len(calls) == 1
        assert len(grouped.segments) == 2
        assert grouped.segments[0].words is not None
        assert len(grouped.segments[0].words) == 20
        assert grouped.segments[1].words is not None
        assert len(grouped.segments[1].words) == 20

        # Now make LLM hallucinate heavily -> similarity < 0.96 -> falls back cleanly to rules
        def fake_split_bad(text: str, **kwargs):
            return ["completely different sentence one", "totally hallucinated sentence two"]

        monkeypatch.setattr(sentence_grouper, "split_by_llm", fake_split_bad)
        grouped_fallback = group_words_to_sentences(asr, max_words_en=28, llm_model="mock-llm")
        assert len(grouped_fallback.segments) >= 2
        recovered = [w.text for seg in grouped_fallback.segments for w in (seg.words or [])]
        assert recovered == tokens

    def test_unpunctuated_long_stream_llm_exception_falls_back_to_rules(self, monkeypatch):
        tokens = [f"tok{i}" for i in range(40)]
        words = _make_word_segs(tokens, word_dur_ms=100, gap_ms=40)

        def boom(text: str, **kwargs):
            raise RuntimeError("simulated network error")

        monkeypatch.setattr(sentence_grouper, "split_by_llm", boom)
        grouped = group_words_to_sentences(ASRData(words), max_words_en=28, llm_model="mock-llm")
        assert len(grouped.segments) >= 2
        recovered = [w.text for seg in grouped.segments for w in (seg.words or [])]
        assert recovered == tokens

    def test_cjk_word_stream_and_max_duration_limit(self):
        # CJK word stream with consecutive English tokens ("Claude", "Code")
        cjk_words = _make_word_segs(
            ["我们", "今天", "使用", "Claude", "Code", "工具", "。", "效果", "非常", "不错", "。"],
            word_dur_ms=200,
            gap_ms=40,
        )
        grouped_cjk = group_words_to_sentences(ASRData(cjk_words))
        assert len(grouped_cjk.segments) == 2
        assert grouped_cjk.segments[0].text == "我们今天使用Claude Code工具。"
        assert grouped_cjk.segments[1].text == "效果非常不错。"

        # Short word count (10 words) but > max_duration_ms (12s > 10s) triggers split
        slow_words = _make_word_segs(
            [f"slow{i}" for i in range(10)],
            word_dur_ms=1100,
            gap_ms=100,
        )
        grouped_slow = group_words_to_sentences(ASRData(slow_words), max_duration_ms=10000)
        assert len(grouped_slow.segments) >= 2
        for seg in grouped_slow.segments:
            assert seg.end_time - seg.start_time <= 10000

    def test_fragment_srt_merges_incomplete_clauses_and_preserves_words(self):
        frags = [
            ASRDataSeg("When you run this command", 0, 1500),
            ASRDataSeg("it builds the entire project.", 1700, 3500),
            ASRDataSeg("Then you can inspect the logs.", 3800, 5500),
        ]
        asr = ASRData(frags)
        assert not asr.is_word_timestamp()

        grouped = group_words_to_sentences(asr)
        assert len(grouped.segments) == 2
        assert grouped.segments[0].text == "When you run this command it builds the entire project."
        assert grouped.segments[0].words is not None
        assert len(grouped.segments[0].words) == 2
        assert grouped.segments[1].text == "Then you can inspect the logs."
        assert grouped.segments[1].words == [frags[2]]

    def test_empty_asr_data_returns_empty(self):
        assert len(group_words_to_sentences(ASRData([]))) == 0


class TestDisplayClauseSplitter:
    """Tests for cjk_display_weight, split_chinese_clauses_balanced, and display split."""

    def test_cjk_display_weight_mixed_text(self):
        assert cjk_display_weight("") == 0.0
        assert cjk_display_weight("你好世界") == 4.0
        assert cjk_display_weight("Wayfinder") == 4.5
        # 4 CJK chars (4.0) + 9 Latin + 2 spaces (5.5) = 9.5
        w = cjk_display_weight("使用 Wayfinder 技能")
        assert 9.0 <= w <= 11.0

    def test_short_to_26_weighted_sentences_stay_intact(self):
        # 24 CJK chars + Wayfinder? Wait: 20 CJK + " Wayfinder " (5.5) = 25.5 <= 26
        sentence = "我们可以直接用 Wayfinder 来规划任意规模的开发任务。"
        weight = cjk_display_weight(sentence)
        assert 20.0 <= weight <= 26.0
        parts = split_chinese_clauses_balanced(sentence, max_display_cjk=24, soft_tolerance=2)
        assert parts == [(sentence, 0, len(sentence))]

    def test_zero_max_display_cjk_disables_splitting(self):
        long_text = "这是一句非常长非常长的中文句子，包含了很多细节和上下文内容，按理说平时需要拆分成两行展示。"
        parts = split_chinese_clauses_balanced(long_text, max_display_cjk=0)
        assert parts == [(long_text, 0, len(long_text))]

    def test_long_35_char_sentence_balanced_split_exact_slices_and_no_orphans(self):
        text = "如果你正在使用 Claude Code 来重构大型仓库，建议先通过规划工具拆解任务。"
        assert cjk_display_weight(text) > 26.0

        parts = split_chinese_clauses_balanced(
            text, max_display_cjk=24, soft_tolerance=2, min_chunk_weight=4.0
        )
        assert len(parts) == 2

        prev_end = 0
        for sub, s, e in parts:
            assert 0 <= s < e <= len(text)
            assert s >= prev_end
            assert text[s:e] == sub
            assert cjk_display_weight(sub) >= 4.0
            assert cjk_display_weight(sub) <= 26.0
            prev_end = e

        # Should cut cleanly after the comma
        assert parts[0][0].endswith("，")
        assert parts[1][0].startswith("建议先")

    def test_never_splits_inside_ascii_tokens(self):
        text = "我们现在直接调用 CourseWriteService 接口以及 grill-me 命令完成 v1.2.3 的全量迁移。"
        parts = split_chinese_clauses_balanced(
            text, max_display_cjk=18, soft_tolerance=1, min_chunk_weight=4.0
        )
        assert len(parts) >= 2

        protected_spans = [
            (m.start(), m.end()) for m in re.finditer(r"[A-Za-z0-9_.-]+", text)
        ]
        for sub, s, e in parts:
            assert text[s:e] == sub
            for a, b in protected_spans:
                assert not (a < s < b), f"Split start {s} broke token {text[a:b]!r}"
                assert not (a < e < b), f"Split end {e} broke token {text[a:b]!r}"

        joined = " ".join(sub for sub, _, _ in parts)
        assert "CourseWriteService" in joined
        assert "grill-me" in joined
        assert "v1.2.3" in joined

    def test_anti_orphan_tail_protection(self):
        # Comma near the very end leaves only "对吧。" (weight 3.0 < 4.0)
        text = "今天我们要详细介绍一个全新的自动化工作流测试框架和部署方案，对吧。"
        parts = split_chinese_clauses_balanced(
            text, max_display_cjk=24, soft_tolerance=2, min_chunk_weight=4.0
        )
        assert len(parts) >= 2
        for sub, s, e in parts:
            assert text[s:e] == sub
            assert cjk_display_weight(sub) >= 4.0

    def test_conjunction_split_and_closing_quote_binding(self):
        text = "他当时在屏幕上直接问：“这个方案真的可行吗？”但是大家最后还是决定先试一试效果。"
        parts = split_chinese_clauses_balanced(
            text, max_display_cjk=24, soft_tolerance=2, min_chunk_weight=4.0
        )
        assert len(parts) == 2
        assert parts[0][0].endswith("？”")
        assert parts[1][0].startswith("但是")
        for sub, s, e in parts:
            assert text[s:e] == sub

    def test_three_clause_long_sentence_and_colon_protection(self):
        text = "请先在 10:30 访问 https://example.com 下载配置，然后运行本地测试验证脚本，最后把改动推送到远端仓库。"
        parts = split_chinese_clauses_balanced(
            text, max_display_cjk=24, soft_tolerance=2, min_chunk_weight=4.0
        )
        assert len(parts) == 3
        for sub, s, e in parts:
            assert text[s:e] == sub
            assert cjk_display_weight(sub) >= 4.0
        combined = " ".join(sub for sub, _, _ in parts)
        assert "10:30" in combined
        assert "https://example.com" in combined

    def test_single_giant_ascii_token_stays_intact(self):
        giant = "super_long_identifier_without_any_breaks_at_all_1234567890_abcdefg"
        parts = split_chinese_clauses_balanced(giant, max_display_cjk=12, soft_tolerance=1)
        assert parts == [(giant, 0, len(giant))]

    def test_split_translated_sentences_for_display_with_and_without_words(self):
        words = _make_word_segs(
            [
                "If",
                "you",
                "are",
                "using",
                "Claude",
                "Code",
                "to",
                "refactor",
                "a",
                "large",
                "repo,",
                "try",
                "planning",
                "first.",
            ],
            start_ms=1000,
            word_dur_ms=200,
            gap_ms=50,
        )
        long_zh = "如果你正在使用 Claude Code 来重构大型仓库，建议先通过规划工具拆解任务。"
        seg_with_words = ASRDataSeg(
            text=" ".join(w.text for w in words),
            start_time=words[0].start_time,
            end_time=words[-1].end_time,
            translated_text=long_zh,
            words=words,
        )
        seg_short = ASRDataSeg(
            text="That is it.",
            start_time=6000,
            end_time=7000,
            translated_text="差不多就是这样。",
        )
        seg_no_words = ASRDataSeg(
            text="Another long sentence without word level timestamps attached to it here.",
            start_time=8000,
            end_time=12000,
            translated_text="这是另一条没有附带底层词级时间戳的长中文译文，用来测试线性回退切分。",
        )

        result = split_translated_sentences_for_display(
            ASRData([seg_with_words, seg_short, seg_no_words]),
            max_display_cjk=24,
            soft_tolerance=2,
        )
        # seg_with_words -> 2, seg_short -> 1, seg_no_words -> 2 => 5 total
        assert len(result.segments) == 5

        # First two come from seg_with_words and partition all underlying words
        p0, p1 = result.segments[0], result.segments[1]
        assert p0.start_time == seg_with_words.start_time
        assert p1.end_time == seg_with_words.end_time
        assert p0.end_time <= p1.start_time
        assert (p0.words or []) + (p1.words or []) == words
        assert p0.translated_text + p1.translated_text == long_zh

        # Short sentence untouched
        assert result.segments[2].translated_text == "差不多就是这样。"

        # Fallback linear split without seg.words is monotonic and spans [8000, 12000]
        f0, f1 = result.segments[3], result.segments[4]
        assert f0.start_time == 8000
        assert f1.end_time == 12000
        assert f0.end_time <= f1.start_time
        assert f0.text.strip() != ""
        assert f1.text.strip() != ""


class TestSubtitleSplitterDefaultsAndFillerPostPass:
    """Tests for Route A SubtitleSplitter natural phrase defaults and leading filler post-pass."""

    def test_subtitle_splitter_natural_phrase_defaults(self):
        assert MAX_WORD_COUNT_CJK == 26
        assert MAX_WORD_COUNT_ENGLISH == 20

        splitter = SubtitleSplitter(thread_num=1, model="mock-model")
        try:
            assert splitter.max_word_count_cjk == 26
            assert splitter.max_word_count_english == 20
        finally:
            splitter.stop()

    def test_merge_isolated_leading_fillers_folds_short_fillers_only(self):
        segs = [
            ASRDataSeg("We finished the first pass.", 0, 1500),
            ASRDataSeg("So,", 1600, 1750),  # 0.15s filler, gap 100ms -> fold
            ASRDataSeg("let's check the next step.", 1850, 3400),
            ASRDataSeg("Uh,", 3500, 3700),  # 0.20s filler, gap 50ms -> fold
            ASRDataSeg("Well,", 3750, 3950),  # chained short filler, gap 50ms -> fold
            ASRDataSeg("it works cleanly.", 4000, 5200),
            ASRDataSeg("Right,", 5300, 5450),  # comma filler -> fold
            ASRDataSeg("Okay,", 5500, 5650),  # comma filler -> fold
            ASRDataSeg("keep the record.", 5700, 7000),
        ]
        result = _merge_isolated_leading_fillers(segs)
        assert [s.text for s in result] == [
            "We finished the first pass.",
            "So, let's check the next step.",
            "Uh, Well, it works cleanly.",
            "Right, Okay, keep the record.",
        ]
        assert result[1].start_time == 1600
        assert result[1].end_time == 3400
        assert result[2].start_time == 3500
        assert result[2].end_time == 5200
        assert result[3].start_time == 5300
        assert result[3].end_time == 7000

    def test_merge_isolated_leading_fillers_preserves_questions_gaps_and_budget(self):
        # Any segment ending with explicit [!?！？] (even filler words like Right?/Okay?/So?)
        # must stay independent even at gap=0
        question_segs = [
            ASRDataSeg("Why?", 0, 250),
            ASRDataSeg("Because the UI forces two steps.", 250, 1750),
            ASRDataSeg("What?", 1800, 2000),
            ASRDataSeg("It updates live.", 2000, 3000),
            ASRDataSeg("Stop!", 3050, 3250),
            ASRDataSeg("Do not merge yet.", 3250, 4200),
            ASRDataSeg("Right?", 4300, 4450),
            ASRDataSeg("No, keep the record.", 4450, 6100),
            ASRDataSeg("Okay?", 6200, 6350),
            ASRDataSeg("Yes, keep the record.", 6350, 7900),
            ASRDataSeg("So?", 8000, 8150),
            ASRDataSeg("Let's move on.", 8150, 9200),
            ASRDataSeg('"Right?"', 9300, 9450),
            ASRDataSeg("No, keep the record.", 9450, 10800),
        ]
        res_q = _merge_isolated_leading_fillers(question_segs)
        assert [(s.text, s.start_time, s.end_time) for s in res_q] == [
            ("Why?", 0, 250),
            ("Because the UI forces two steps.", 250, 1750),
            ("What?", 1800, 2000),
            ("It updates live.", 2000, 3000),
            ("Stop!", 3050, 3250),
            ("Do not merge yet.", 3250, 4200),
            ("Right?", 4300, 4450),
            ("No, keep the record.", 4450, 6100),
            ("Okay?", 6200, 6350),
            ("Yes, keep the record.", 6350, 7900),
            ("So?", 8000, 8150),
            ("Let's move on.", 8150, 9200),
            ('"Right?"', 9300, 9450),
            ("No, keep the record.", 9450, 10800),
        ]

        # Large gap (>350ms), long duration (>750ms), and over-budget (> max_words + 3) stay separate
        gap_segs = [
            ASRDataSeg("So,", 0, 150),
            ASRDataSeg("let's pause first.", 600, 2000),  # 450ms gap > 350ms
        ]
        assert [s.text for s in _merge_isolated_leading_fillers(gap_segs)] == [
            "So,",
            "let's pause first.",
        ]

        slow_filler = [
            ASRDataSeg("Well,", 0, 900),  # 900ms > 750ms
            ASRDataSeg("that took a while.", 950, 2000),
        ]
        assert [s.text for s in _merge_isolated_leading_fillers(slow_filler)] == [
            "Well,",
            "that took a while.",
        ]

        long_next = " ".join(f"w{i}" for i in range(23))  # 1 + 23 = 24 > 20 + 3
        over_budget = [
            ASRDataSeg("So,", 0, 150),
            ASRDataSeg(long_next, 200, 5000),
        ]
        assert [s.text for s in _merge_isolated_leading_fillers(over_budget)] == [
            "So,",
            long_next,
        ]

    def test_subtitle_splitter_split_subtitle_runs_filler_post_pass(self, monkeypatch):
        words = _make_word_segs(
            [
                "So,",
                "let's",
                "check",
                "the",
                "pipeline.",
                "Why?",
                "Because",
                "it",
                "keeps",
                "boundaries",
                "clean.",
            ],
            start_ms=0,
            word_dur_ms=150,
            gap_ms=50,
            custom_gaps={0: 100, 5: 0},
        )

        def fake_split_by_llm(text: str, **kwargs):
            return [
                "So,",
                "let's check the pipeline.",
                "Why?",
                "Because it keeps boundaries clean.",
            ]

        monkeypatch.setattr(split_module, "split_by_llm", fake_split_by_llm)

        splitter = SubtitleSplitter(thread_num=1, model="mock-model")
        try:
            result = splitter.split_subtitle(ASRData(words))
        finally:
            splitter.stop()

        assert [s.text for s in result.segments] == [
            "So, let's check the pipeline.",
            "Why?",
            "Because it keeps boundaries clean.",
        ]
        assert result.segments[0].start_time == words[0].start_time
        assert result.segments[1].start_time == words[5].start_time
        assert result.segments[1].end_time == words[5].end_time

