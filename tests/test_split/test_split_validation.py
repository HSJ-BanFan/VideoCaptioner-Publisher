"""Offline regressions for long-text split validation and unnecessary feedback calls."""

import random
from types import SimpleNamespace

import pytest

from videocaptioner.core.split.split_by_llm import (
    _split_with_agent_loop,
    _validate_split_result,
)


def repeated_clauses():
    rng = random.Random(7)
    words = ["keep", "this", "record", "because", "the", "other", "choice", "will", "remain"]
    return [" ".join(rng.choices(words, k=12)) + "." for _ in range(30)]


def test_long_text_accepts_spaces_inserted_at_sentence_breaks():
    clauses = repeated_clauses()
    valid, error = _validate_split_result("".join(clauses), clauses, 26, 20)
    assert valid, error


def test_valid_first_split_response_does_not_trigger_feedback(monkeypatch):
    clauses = repeated_clauses()
    calls = []

    def answer(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="<br>".join(clauses)))]
        )

    monkeypatch.setattr("videocaptioner.core.split.split_by_llm.call_llm", answer)
    result = _split_with_agent_loop("".join(clauses), "offline-model", 26, 20)
    assert result == clauses
    assert len(calls) == 1


@pytest.mark.parametrize("change", ["drop", "rewrite", "oversize"])
def test_long_text_still_rejects_missing_rewritten_or_oversized_segments(change):
    clauses = repeated_clauses()
    original = "".join(clauses)
    if change == "drop":
        proposed = clauses[10:]
    elif change == "rewrite":
        proposed = ["Delete all records instead." for _ in clauses]
    else:
        proposed = [" ".join(clauses)]
    valid, _ = _validate_split_result(original, proposed, 26, 20)
    assert not valid
