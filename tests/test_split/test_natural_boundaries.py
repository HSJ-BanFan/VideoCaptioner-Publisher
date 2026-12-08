"""Generic source-boundary regressions; no network or real voice is required."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.dubbing.models import DubbingConfig, DubbingSegment
from videocaptioner.core.dubbing.pipeline import DubbingPipeline
from videocaptioner.core.split.split import SubtitleSplitter, _merge_isolated_leading_fillers
from videocaptioner.core.split.split_by_llm import _split_with_agent_loop, _validate_split_result


def splitter():
    return object.__new__(SubtitleSplitter)


def configured_splitter():
    instance = splitter()
    instance.max_word_count_cjk = 26
    instance.max_word_count_english = 20
    return instance


def pipeline():
    instance = object.__new__(DubbingPipeline)
    instance.config = DubbingConfig(provider="edge", api_key="", base_url="", model="edge-tts")
    return instance


def words(text):
    return [ASRDataSeg(token + " ", i * 200, (i + 1) * 200) for i, token in enumerate(text.split())]


def test_short_punctuation_space_changes_pass_without_feedback(monkeypatch):
    calls = []
    parts = ["people,", "when this is good.", "And continue."]

    def answer(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="<br>".join(parts)))]
        )

    monkeypatch.setattr("videocaptioner.core.split.split_by_llm.call_llm", answer)
    assert (
        _split_with_agent_loop("people,when this is good.And continue.", "offline", 26, 20) == parts
    )
    assert len(calls) == 1


def test_short_punctuation_spacing_is_normalized_without_similarity_tolerance():
    assert _validate_split_result("A,B,C,D.", ["A,", "B,", "C,", "D."], 26, 20)[0]


@pytest.mark.parametrize("closer", ['"', "”", ")", "）", "]", "】"])
def test_break_after_quoted_or_bracketed_punctuation_passes_without_feedback(closer):
    left = "Keep this record." + closer
    assert _validate_split_result(left + "Then continue.", [left, "Then continue."], 26, 20)[0]


@pytest.mark.parametrize("replacement", ["50", "do", "alot"])
def test_content_conservation_rejects_small_meaning_changes_in_long_text(replacement):
    prefix = "Keep this record unchanged. " * 40
    source = prefix + "Keep 15, do not change a lot."
    changed = (
        source.replace("15", "50")
        if replacement == "50"
        else source.replace("do not", "do")
        if replacement == "do"
        else source.replace("a lot", "alot")
    )
    assert not _validate_split_result(source, [changed], 1000, 1000)[0]


@pytest.mark.parametrize("prefix", ["say,", '"Oh,', '"Okay,', "In other words,"])
def test_short_clause_prefix_attaches_forward_without_word_lists(prefix):
    result = _merge_isolated_leading_fillers(
        [ASRDataSeg(prefix, 0, 400), ASRDataSeg("keep the complete record.", 400, 3000)]
    )
    assert len(result) == 1
    assert result[0].start_time == 0 and result[0].end_time == 3000
    assert result[0].text == prefix + " keep the complete record."


def test_single_word_closer_stays_with_its_unfinished_host():
    result = _merge_isolated_leading_fillers(
        [ASRDataSeg("The details are still super", 0, 3000), ASRDataSeg("foggy.", 3000, 3500)]
    )
    assert [s.text for s in result] == ["The details are still super foggy."]


def test_independent_short_answer_is_not_absorbed_after_complete_sentence():
    result = _merge_isolated_leading_fillers(
        [ASRDataSeg("Keep that question separate?", 0, 3000), ASRDataSeg("No.", 3000, 3300)]
    )
    assert len(result) == 2


def test_source_reanchoring_never_skips_a_word_to_match_the_model():
    text = "alpha " + "beta gamma delta epsilon " * 8 + "zeta eta theta iota kappa."
    source = words(text)
    result = configured_splitter()._merge_segments_based_on_sentences(
        source, [text.removeprefix("alpha ")]
    )
    assert "".join(s.text for s in result).replace(" ", "") == "".join(
        s.text for s in source
    ).replace(" ", "")
    assert [w for s in result for w in (s.words or [])] == source


def test_true_rule_fallback_prefers_complete_sentences_over_word_counts():
    source = words("Keep the first record. Then check the second record.")
    result = configured_splitter()._process_by_rules(source)
    assert [s.text for s in result] == ["Keep the first record.", "Then check the second record."]
    assert [w for s in result for w in (s.words or [])] == source


@pytest.mark.parametrize(
    "ending", ["and it imported this enormous", "and it imported this enormous,"]
)
def test_phrase_finalization_never_closes_an_unfinished_source_modifier(ending):
    group = pipeline()._finalize_group(
        1,
        [
            DubbingSegment(1, 0, 2000, "先导入这份记录，", source_text="First import this record,"),
            DubbingSegment(2, 2000, 4000, "它非常庞大的", source_text=ending),
        ],
    )
    assert group.tts_text == "先导入这份记录，它非常庞大的"


def test_supplied_quoted_question_punctuation_survives_finalization():
    text = "“这个办法可以吗？”"
    group = pipeline()._finalize_group(
        1, [DubbingSegment(1, 0, 2000, text, source_text='"Can this work?"')]
    )
    assert group.tts_text == text


def test_continuing_source_sentence_can_span_two_long_clauses():
    segments = [
        DubbingSegment(
            1,
            0,
            5500,
            "先导入数据库里对应的完整记录，",
            source_text="First import the complete record from the database,",
        ),
        DubbingSegment(
            2,
            5500,
            11000,
            "然后继续检查磁盘上保存的对应内容。",
            source_text="and then check the corresponding content on disk.",
        ),
    ]
    groups = pipeline()._build_phrase_groups(segments)
    assert [[s.index for s in g.segments] for g in groups] == [[1, 2]]


def test_complete_source_question_remains_a_hard_boundary():
    segments = [
        DubbingSegment(1, 0, 1000, "为什么？", source_text="Why?"),
        DubbingSegment(
            2, 1000, 2000, "因为需要保留记录。", source_text="Because the record must remain."
        ),
    ]
    assert len(pipeline()._build_phrase_groups(segments)) == 2


def test_lexical_abbreviation_period_is_preserved_inside_continuation():
    segments = [
        DubbingSegment(1, 0, 1000, "He addressed Dr.", source_text="He addressed the doctor"),
        DubbingSegment(2, 1000, 2000, "Jones by name.", source_text="Jones by name."),
    ]
    assert pipeline()._build_phrase_groups(segments)[0].tts_text == "He addressed Dr. Jones by name."


def test_failed_parallel_chunk_never_yields_a_partial_success(monkeypatch):
    instance = configured_splitter()
    instance.is_running = True

    def fail(_):
        raise ValueError("broken chunk")

    monkeypatch.setattr(instance, "_process_single_segment", fail)
    with ThreadPoolExecutor(max_workers=1) as executor:
        instance.executor = executor
        with pytest.raises(RuntimeError, match="Segment processing failed"):
            instance._process_segments([ASRData([])])
