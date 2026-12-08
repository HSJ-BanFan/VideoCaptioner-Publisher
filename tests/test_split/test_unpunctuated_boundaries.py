"""Semantic splitting must not mistake technical punctuation for sentence boundaries."""

import logging

import pytest

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.split import sentence_grouper


@pytest.mark.parametrize("technical", ["twitch.tv/", "https://example.com/a", "a@b.com", "1.5", "v1.3.2", "U.S."])
def test_technical_dots_do_not_disable_semantic_splitting(technical, monkeypatch):
    tokens = ["visit", technical] + [f"word{i}" for i in range(40)]
    words = [ASRDataSeg(t, i * 150, (i + 1) * 150) for i, t in enumerate(tokens)]
    calls = []

    def answer(text, **kwargs):
        calls.append(text)
        return [" ".join(tokens[:21]), " ".join(tokens[21:])]

    monkeypatch.setattr(sentence_grouper, "split_by_llm", answer)
    result = sentence_grouper.group_words_to_sentences(ASRData(words), llm_model="offline")
    assert len(calls) == 1
    assert [w for s in result.segments for w in (s.words or [])] == words


def test_semantic_failure_reports_rule_coverage(monkeypatch, caplog):
    words = [ASRDataSeg(f"word{i}", i * 100, (i + 1) * 100) for i in range(40)]
    monkeypatch.setattr(sentence_grouper, "split_by_llm", lambda *a, **kw: ["changed", "content"])
    with caplog.at_level(logging.WARNING):
        result = sentence_grouper.group_words_to_sentences(ASRData(words), llm_model="offline")
    assert "40 words" in caplog.text
    assert "rule" in caplog.text.lower()
    assert [w for s in result.segments for w in (s.words or [])] == words


@pytest.mark.parametrize("tail", ["your", "the", "a", "as", "to", "of", "with"])
def test_rule_fallback_avoids_hanging_function_word(tail):
    tokens = ["flower"] * 9 + [tail] + ["palette"] * 9
    words = [ASRDataSeg(t, i * 100, (i + 1) * 100) for i, t in enumerate(tokens)]
    result = sentence_grouper.group_words_to_sentences(ASRData(words), max_words_en=10)
    assert result.segments[0].text.split()[-1] != tail
    assert [w for s in result.segments for w in (s.words or [])] == words
