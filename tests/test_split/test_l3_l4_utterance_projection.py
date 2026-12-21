"""Offline unit and integration tests for L3+L4 utterance/display decoupling."""

from __future__ import annotations

import json
from argparse import Namespace
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

import pytest

from videocaptioner.cli.commands.process import (
    _prepare_dubbing_subtitle_input,
    _sync_subtitle_to_dubbing_plan,
)
from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.asr.speech_activity import (
    SpeechActivityTrack,
    find_parakeet_report_for_subtitle,
)
from videocaptioner.core.entities import SubtitleProcessData
from videocaptioner.core.optimize.optimize import SubtitleOptimizer
from videocaptioner.core.split.utterance_projection import (
    AssPixelLineCounter,
    UtteranceDisplayConfig,
    group_words_to_utterances,
    project_utterances_to_display_cues,
    resolve_utterance_display_config,
    validate_and_anchor_bilingual_slices,
)
from videocaptioner.core.translate.base import BaseTranslator
from videocaptioner.core.translate.types import TargetLanguage

# ---------------------------------------------------------------------------
# 1. SpeechActivityTrack & VAD boundary policy
# ---------------------------------------------------------------------------


class TestSpeechActivityTrack:
    def test_full_contiguous_silence_vs_window_clipped(self):
        # 16kHz: speech [0..1000ms] and [1512..2500ms] -> 512ms true silence gap.
        sr = 16000
        track = SpeechActivityTrack.from_speech_intervals_samples(
            [(0, 1000 * sr // 1000), (1512 * sr // 1000, 2500 * sr // 1000)],
            sample_rate=sr,
        )
        assert track.available is True
        # Parakeet-clamped adjacent word timestamps (left_end=1000, right_start=1000):
        # search window is [840, 1160]; full_contiguous_silence reports full 512ms gap,
        # while window_clipped truncates to the [1000, 1160] overlap (160ms).
        full_ms = track.boundary_silence_ms(1000, 1000, mode="full_contiguous_silence")
        clipped_ms = track.boundary_silence_ms(1000, 1000, mode="window_clipped")
        assert full_ms == 512
        assert clipped_ms == 160

    def test_null_vs_zero_vs_positive_contract(self):
        sr = 16000
        continuous = SpeechActivityTrack.from_speech_intervals_samples(
            [(0, 3 * sr)], sample_rate=sr
        )
        assert continuous.boundary_silence_ms(1000, 1000) == 0

        unavail = SpeechActivityTrack.unavailable()
        assert unavail.available is False
        assert unavail.boundary_silence_ms(1000, 1000) is None

        policy = continuous.policy_dict()
        assert policy["mode"] == "full_contiguous_silence"
        assert policy["boundary_lookback_ms"] == 160
        assert policy["boundary_lookahead_ms"] == 160
        assert policy["frame_ms"] == 32.0
        assert policy["null_meaning"] == "vad_unavailable"
        assert policy["zero_meaning"] == "continuous_speech"

    def test_boundary_silence_span_exposes_interval_identity(self):
        sr = 16000
        track = SpeechActivityTrack.from_speech_intervals_samples(
            [(0, 1000 * sr // 1000), (1512 * sr // 1000, 2500 * sr // 1000)],
            sample_rate=sr,
        )
        assert track.boundary_silence_span_ms(1000, 1000) == (512, 1000, 1512)
        assert track.boundary_silence_ms(1000, 1000) == 512

        continuous = SpeechActivityTrack.from_speech_intervals_samples(
            [(0, 3 * sr)], sample_rate=sr
        )
        assert continuous.boundary_silence_span_ms(1000, 1000) is None
        assert continuous.boundary_silence_ms(1000, 1000) == 0

        unavailable = SpeechActivityTrack.unavailable()
        assert unavailable.boundary_silence_span_ms(1000, 1000) is None

    def test_from_parakeet_report_valid_missing_and_corrupt(self, tmp_path: Path):
        valid = tmp_path / "clip.parakeet.json"
        valid.write_text(
            json.dumps(
                {
                    "vad": {
                        "enabled": True,
                        "frame_samples": 512,
                        "raw_speech_intervals_samples": [[0, 16000], [24000, 48000]],
                    }
                }
            ),
            encoding="utf-8",
        )
        track = SpeechActivityTrack.from_parakeet_report(valid)
        assert track.available is True
        assert track.boundary_silence_ms(1000, 1000) == 500

        missing = SpeechActivityTrack.from_parakeet_report(tmp_path / "nope.parakeet.json")
        assert missing.available is False
        assert missing.boundary_silence_ms(1000, 1000) is None

        corrupt = tmp_path / "broken.parakeet.json"
        corrupt.write_text("{not json", encoding="utf-8")
        broken = SpeechActivityTrack.from_parakeet_report(corrupt)
        assert broken.available is False

    def test_find_parakeet_report_for_subtitle(self, tmp_path: Path):
        sub = tmp_path / "demo.srt"
        sub.write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n", encoding="utf-8")
        assert find_parakeet_report_for_subtitle(sub) is None

        report = tmp_path / "demo.parakeet.json"
        report.write_text("{}", encoding="utf-8")
        assert find_parakeet_report_for_subtitle(sub) == report


# ---------------------------------------------------------------------------
# 2. ASRData v1/v2 dual-track serialization & word preservation
# ---------------------------------------------------------------------------


class TestASRDataV2Contract:
    def test_default_v1_json_remains_flat_and_backward_compatible(self):
        words = [ASRDataSeg("Hello", 0, 500), ASRDataSeg("world.", 500, 1000)]
        seg = ASRDataSeg("Hello world.", 0, 1000, "你好世界。", words=words)
        data = ASRData([seg])
        payload = data.to_json()
        assert list(payload.keys()) == ["1"]
        assert "schema_version" not in payload
        assert "words" not in payload["1"]

    def test_v2_json_roundtrip_and_utterances_from_json(self):
        w1 = ASRDataSeg("Hello", 0, 450)
        w2 = ASRDataSeg("world.", 450, 1000)
        utt = ASRDataSeg(
            "Hello world.",
            0,
            1000,
            "你好，世界。",
            words=[w1, w2],
            raw_text="hello world.",
            utterance_id="u_0001",
            vad_silence_after_ms=420,
            is_sentence_end=True,
            projection="passthrough",
            optimized_word_map=[(0, 1), (1, 2)],
        )
        cue = ASRDataSeg(
            "Hello world.",
            0,
            1000,
            "你好，世界。",
            utterance_id="u_0001",
            cue_id="c_0001",
            source_origin="utterance_passthrough",
            word_span=(0, 2),
            zh_char_span=(0, 6),
            projection="passthrough",
        )
        v2 = ASRData(
            segments=[cue],
            utterances=[utt],
            schema_version=2,
            metadata={"timing_clock": "source_audio", "timing_state": "untrimmed_source_audio"},
        )
        payload = v2.to_json()
        assert payload["schema_version"] == 2
        assert payload["timing_clock"] == "source_audio"
        assert payload["timing_state"] == "untrimmed_source_audio"
        assert payload["time_unit"] == "ms"
        assert len(payload["utterances"]) == 1
        assert payload["utterances"][0]["utterance_id"] == "u_0001"
        assert payload["utterances"][0]["vad_silence_after_ms"] == 420
        assert len(payload["utterances"][0]["words"]) == 2
        assert len(payload["display_cues"]) == 1
        assert payload["display_cues"][0]["cue_id"] == "c_0001"

        reloaded = ASRData.from_json(payload)
        assert reloaded.schema_version == 2
        assert len(reloaded.segments) == 1
        assert reloaded.segments[0].cue_id == "c_0001"
        assert reloaded.utterances is not None
        assert len(reloaded.utterances) == 1
        assert reloaded.utterances[0].utterance_id == "u_0001"
        assert reloaded.utterances[0].words is not None
        assert len(reloaded.utterances[0].words) == 2
        assert reloaded.utterances[0].vad_silence_after_ms == 420

        utt_only = ASRData.utterances_from_json(payload)
        assert len(utt_only) == 1
        assert utt_only[0].utterance_id == "u_0001"
        assert utt_only[0].translated_text == "你好，世界。"

        v1_payload = {
            "1": {
                "start_time": 0,
                "end_time": 1000,
                "original_subtitle": "Hi",
                "translated_subtitle": "嗨",
            }
        }
        v1_utt = ASRData.utterances_from_json(v1_payload)
        assert len(v1_utt) == 1
        assert v1_utt[0].text == "Hi"

    def test_merge_segments_and_merge_with_next_preserve_words(self):
        s1 = ASRDataSeg("Hello", 0, 400, words=[ASRDataSeg("Hello", 0, 400)], raw_text="hello")
        s2 = ASRDataSeg("world", 400, 900, words=[ASRDataSeg("world", 400, 900)], raw_text="world")
        data = ASRData([s1, s2])
        data.merge_segments(0, 1)
        assert len(data.segments) == 1
        assert data.segments[0].words is not None
        assert [w.text for w in data.segments[0].words] == ["Hello", "world"]

        s3 = ASRDataSeg("foo", 0, 300, words=[ASRDataSeg("foo", 0, 300)])
        s4 = ASRDataSeg("bar", 300, 600, words=[ASRDataSeg("bar", 300, 600)])
        data2 = ASRData([s3, s4])
        data2.merge_with_next_segment(0)
        assert len(data2.segments) == 1
        assert data2.segments[0].words is not None
        assert [w.text for w in data2.segments[0].words] == ["foo", "bar"]


# ---------------------------------------------------------------------------
# 3. SubtitleOptimizer word preservation & optimized_word_map
# ---------------------------------------------------------------------------


class TestOptimizerWordPreservation:
    def test_build_optimized_word_mapping_handles_asr_typo_and_merge(self):
        words = [
            ASRDataSeg("I", 0, 100),
            ASRDataSeg("use", 100, 300),
            ASRDataSeg("a", 300, 400),
            ASRDataSeg("sprite", 400, 800),
            ASRDataSeg("for", 800, 1000),
            ASRDataSeg("pixle", 1000, 1400),
            ASRDataSeg("art.", 1400, 1800),
        ]
        mapping = SubtitleOptimizer.build_optimized_word_mapping(
            words, "I use Aseprite for pixel art."
        )
        assert mapping is not None
        assert len(mapping) == 6  # "a sprite" -> "Aseprite", "pixle" -> "pixel"
        assert mapping[0] == (0, 1)
        assert mapping[1] == (1, 2)
        assert mapping[2] == (2, 4)
        assert mapping[3] == (4, 5)
        assert mapping[4] == (5, 6)
        assert mapping[5] == (6, 7)

    def test_create_segments_preserves_words_raw_text_and_metadata(self):
        words = [
            ASRDataSeg("a", 0, 200),
            ASRDataSeg("sprite", 200, 600),
            ASRDataSeg("works.", 600, 1000),
        ]
        orig = ASRDataSeg(
            "a sprite works.",
            0,
            1000,
            words=words,
            raw_text="a sprite works.",
            utterance_id="u_0007",
            vad_silence_after_ms=350,
            is_sentence_end=True,
        )
        opt = SubtitleOptimizer.__new__(SubtitleOptimizer)
        out = opt._create_segments([orig], {"1": "Aseprite works."})
        assert len(out) == 1
        assert out[0].text == "Aseprite works."
        assert out[0].raw_text == "a sprite works."
        assert out[0].words is not None
        assert [w.text for w in out[0].words] == ["a", "sprite", "works."]
        assert out[0].utterance_id == "u_0007"
        assert out[0].vad_silence_after_ms == 350
        assert out[0].is_sentence_end is True
        assert out[0].optimized_word_map is not None
        assert out[0].optimized_word_map[0] == (0, 2)


# ---------------------------------------------------------------------------
# 4. BaseTranslator opt-in sentence_aware_batching & cache-key invariance
# ---------------------------------------------------------------------------


class _DummyTranslator(BaseTranslator):
    def __init__(self, batch_num: int = 4, sentence_aware_batching: bool = False):
        super().__init__(
            thread_num=1,
            batch_num=batch_num,
            target_language=TargetLanguage.SIMPLIFIED_CHINESE,
            update_callback=None,
            sentence_aware_batching=sentence_aware_batching,
        )
        self.seen_batches: list[list[int]] = []

    def _translate_chunk(
        self, subtitle_chunk: list[SubtitleProcessData]
    ) -> list[SubtitleProcessData]:
        self.seen_batches.append([item.index for item in subtitle_chunk])
        return [
            SubtitleProcessData(
                index=item.index,
                original_text=item.original_text,
                translated_text=f"ZH:{item.original_text}",
                start_time=item.start_time,
                end_time=item.end_time,
                chapter_index=item.chapter_index,
            )
            for item in subtitle_chunk
        ]


class TestSentenceAwareBatching:
    def test_subtitle_process_data_schema_unchanged_for_cache_key_invariance(self):
        field_names = [f.name for f in fields(SubtitleProcessData)]
        assert field_names == [
            "index",
            "original_text",
            "translated_text",
            "optimized_text",
            "raw_text",
            "start_time",
            "end_time",
            "chapter_index",
        ]

    def test_default_legacy_batching_vs_opt_in_sentence_aware_batching(self):
        texts = [
            "First clause,",
            "still going,",
            "almost there,",
            "not ended yet,",
            "now it ends.",  # idx 5 (sentence terminal, 1 past batch_num=4)
            "Second starts,",
            "and finishes.",  # idx 7
            "Third finishes.",  # idx 8
        ]
        segs = [ASRDataSeg(t, i * 1000, (i + 1) * 1000) for i, t in enumerate(texts)]
        data = ASRData(segs, metadata={"source": "unit"})

        legacy = _DummyTranslator(batch_num=4, sentence_aware_batching=False)
        try:
            legacy.translate_subtitle(data)
            assert legacy.seen_batches == [[1, 2, 3, 4], [5, 6, 7, 8]]
        finally:
            legacy.stop()

        aware = _DummyTranslator(batch_num=4, sentence_aware_batching=True)
        try:
            out = aware.translate_subtitle(data)
            # Boundary snaps forward to index 5 (sentence end) instead of cutting mid-sentence at 4.
            assert aware.seen_batches[0] == [1, 2, 3, 4, 5]
            assert aware.seen_batches[1] == [6, 7, 8]
            assert out.metadata == {"source": "unit"}
        finally:
            aware.stop()

    def test_sentence_aware_batching_never_crosses_chapter_boundary(self):
        items = [
            SubtitleProcessData(1, "ch0 part a,", chapter_index=0),
            SubtitleProcessData(2, "ch0 part b,", chapter_index=0),
            SubtitleProcessData(3, "ch1 ends.", chapter_index=1),
            SubtitleProcessData(4, "ch1 next.", chapter_index=1),
        ]
        t = _DummyTranslator(batch_num=3, sentence_aware_batching=True)
        try:
            chunks = t._split_chunks(items)
            assert [[c.index for c in ch] for ch in chunks] == [[1, 2], [3, 4]]
        finally:
            t.stop()


# ---------------------------------------------------------------------------
# 5. L4 Acoustic-Syntactic Grouping
# ---------------------------------------------------------------------------


def _make_word_stream(tokens: list[tuple[str, int, int]]) -> ASRData:
    return ASRData([ASRDataSeg(tok, s, e) for tok, s, e in tokens])


class TestL4Grouping:
    def test_splits_on_parakeet_vad_pause_despite_zero_word_gap_and_conserves_words(self):
        # Parakeet clamps word ends to next word starts (gap == 0ms),
        # while Silero VAD shows a 480ms pause between word 3 ("here.") and word 4 ("Next").
        words = _make_word_stream(
            [
                ("We", 0, 200),
                ("start", 200, 500),
                ("right", 500, 800),
                ("here.", 800, 1480),
                ("Next", 1480, 1700),
                ("we", 1700, 1900),
                ("draw.", 1900, 2300),
            ]
        )
        sr = 16000
        track = SpeechActivityTrack.from_speech_intervals_samples(
            [(0, 1000 * sr // 1000), (1480 * sr // 1000, 2300 * sr // 1000)],
            sample_rate=sr,
        )
        grouped = group_words_to_utterances(words, speech_activity=track)
        assert len(grouped.segments) == 2
        assert grouped.segments[0].text == "We start right here."
        assert grouped.segments[0].vad_silence_after_ms == 480
        assert grouped.segments[0].is_sentence_end is True
        assert grouped.segments[1].text == "Next we draw."
        assert sum(len(s.words or []) for s in grouped.segments) == 7

    def test_mid_phrase_short_vad_hesitation_does_not_strand_preposition(self):
        # Brief 256ms mid-phrase pauses after "psychology" and "of" must NOT create
        # a 1-word dangling "of" utterance.
        words = _make_word_stream(
            [
                ("So", 0, 200),
                ("the", 200, 350),
                ("psychology", 350, 900),
                ("of", 1156, 1300),
                ("visual", 1556, 1900),
                ("interpretation", 1900, 2500),
                ("started", 2500, 2900),
                ("early.", 2900, 3400),
            ]
        )
        sr = 16000
        track = SpeechActivityTrack.from_speech_intervals_samples(
            [
                (0, 900 * sr // 1000),
                (1156 * sr // 1000, 1300 * sr // 1000),
                (1556 * sr // 1000, 3400 * sr // 1000),
            ],
            sample_rate=sr,
        )
        grouped = group_words_to_utterances(words, speech_activity=track)
        assert len(grouped.segments) == 1
        assert grouped.segments[0].text == "So the psychology of visual interpretation started early."

    def test_vad_unavailable_fallback_sets_null_silence(self):
        words = _make_word_stream(
            [
                ("First", 0, 400),
                ("sentence.", 400, 900),
                ("Second", 1400, 1800),
                ("sentence.", 1800, 2300),
            ]
        )
        grouped = group_words_to_utterances(
            words, speech_activity=SpeechActivityTrack.unavailable()
        )
        assert len(grouped.segments) == 2
        assert grouped.segments[0].vad_silence_after_ms is None
        assert grouped.segments[1].vad_silence_after_ms is None


class TestL4GroupingRegression:
    """Regression guards for boundary drift, dangling fragments, and acoustic artifacts."""

    @staticmethod
    def _track_with_silences(
        total_ms: int,
        silences: list[tuple[int, int]],
    ) -> SpeechActivityTrack:
        """Build a 16kHz track whose speech intervals are exactly the gaps between silences."""
        sr = 16000
        silences = sorted(silences)
        speech: list[tuple[int, int]] = []
        cursor = 0
        for s_ms, e_ms in silences:
            if s_ms > cursor:
                speech.append((cursor * sr // 1000, s_ms * sr // 1000))
            cursor = max(cursor, e_ms)
        if total_ms > cursor:
            speech.append((cursor * sr // 1000, total_ms * sr // 1000))
        return SpeechActivityTrack.from_speech_intervals_samples(speech, sample_rate=sr)

    def test_0740_verb_preposition_boundary_matches_stage1_t02(self):
        # Mirrors the Stage 2 clip around 07:40: a 384ms pause after "talk" precedes
        # "about", and a 256ms pause follows "images". Splitting at talk|about used to
        # produce "…can talk" / "about the way …" and swallow the Stage 1 T02 sentence
        # ("and the difference between … straightforward.", 19 words, 1Z+2E).
        first = "And there are real scientific ways that we can talk about the way that people interpret images".split()
        second = (
            "and the difference between something that's messy and not easy to recognize "
            "and something that's very clear and straightforward."
        ).split()
        third = "So the psychology of visual interpretation started in like the late 1800s".split()
        tokens = first + second + third
        step = 200
        words = _make_word_stream(
            [(tok, i * step, (i + 1) * step) for i, tok in enumerate(tokens)]
        )
        talk_end = len(first[: first.index("talk") + 1]) * step  # after "talk"
        images_end = len(first) * step  # after "images"
        track = self._track_with_silences(
            len(tokens) * step + 1000,
            [
                (talk_end, talk_end + 384),
                (images_end, images_end + 256),
            ],
        )

        grouped = group_words_to_utterances(words, speech_activity=track)
        utts = grouped.segments
        assert len(utts) == 3
        assert utts[0].text == " ".join(first)
        assert utts[0].end_time == images_end
        assert utts[1].text == " ".join(second)
        assert utts[1].start_time == images_end
        assert len(utts[1].words or []) == 19  # exact Stage 1 T02 core sentence
        assert "talk about" in utts[0].text
        assert all(not u.text.strip().lower().startswith("about") for u in utts)

    def test_never_splits_before_leading_dependent_or_after_dangling_word(self):
        cases = [
            # Pause before "of" must not strand a half-sentence fragment.
            (
                "Justin posted this post of a re-sprite of the original Princess Peach character.".split(),
                "post",
                480,
                "of",
            ),
            (
                "It's really awesome seeing lots of different pixel artists come out and try to make their kind of mark on this trend.".split(),
                "kind",
                480,
                "of",
            ),
            # Long pause (>=800ms) after an auxiliary must not produce a single-word "go." tail.
            (
                "And I think this is because they're expecting me to explain where the pixels should go.".split(),
                "should",
                864,
                "go.",
            ),
            # Pause before an object pronoun must not strand a single-word "them." cue.
            (
                "I'll draw lines for the grooves of the wood and I'll just not complete them.".split(),
                "complete",
                256,
                "them.",
            ),
            # Pause before a phrasal particle must not strand a single-word "out." cue.
            (
                "Typically our eyes are drawn to things that have more contrast than things that are kind of more washed out.".split(),
                "washed",
                640,
                "out.",
            ),
        ]
        step = 220
        for raw_tokens, split_after, pause_ms, forbidden_start in cases:
            tokens: list[str] = [str(tok) for tok in raw_tokens]
            words = _make_word_stream(
                [(tok, i * step, (i + 1) * step) for i, tok in enumerate(tokens)]
            )
            boundary = (tokens.index(split_after) + 1) * step
            track = self._track_with_silences(
                len(tokens) * step + 1000,
                [(boundary, boundary + pause_ms)],
            )
            grouped = group_words_to_utterances(words, speech_activity=track)
            assert len(grouped.segments) == 1, (split_after, [u.text for u in grouped.segments])
            assert grouped.segments[0].text == " ".join(tokens)
            assert not grouped.segments[0].text.strip().lower().startswith(forbidden_start)

    def test_single_long_silence_cannot_cascade_into_repeated_fragments(self):
        # With derived Parakeet word ends, one 1.3s silence can overlap several consecutive
        # word boundaries. It must be consumed as a single utterance break, not emit
        # "know what" as a standalone two-word fragment.
        tokens = ["I", "don't", "really", "know", "what", "I'm", "gonna", "go."]
        times = [
            (0, 200),
            (200, 600),
            (600, 1000),
            (1000, 1200),
            (1400, 1600),
            (1600, 1700),
            (1700, 1900),
            (1900, 2300),
        ]
        words = _make_word_stream([(t, s, e) for t, (s, e) in zip(tokens, times, strict=True)])
        track = self._track_with_silences(3300, [(1000, 2300)])
        # Boundary windows after "know"/"what"/"I'm" all overlap the same [1000, 2300] silence.
        grouped = group_words_to_utterances(words, speech_activity=track)
        assert [u.text for u in grouped.segments] == [
            "I don't really",
            "know what I'm gonna go.",
        ]

    def test_single_word_terminal_tail_merges_into_preceding_phrase(self):
        # 4.6s silence starts within lookahead of the talk|about|it boundary; the full
        # sentence "Let's talk about it." must stay intact and then "Hey pals, welcome back."
        tokens = ["Let's", "talk", "about", "it.", "Hey", "pals,", "welcome", "back."]
        times = [
            (0, 400),
            (400, 800),
            (800, 1200),
            (1200, 1800),
            (4000, 4400),
            (4400, 4800),
            (4800, 5200),
            (5200, 6000),
        ]
        words = _make_word_stream([(t, s, e) for t, (s, e) in zip(tokens, times, strict=True)])
        track = self._track_with_silences(7000, [(1250, 4000)])
        grouped = group_words_to_utterances(words, speech_activity=track)
        assert [u.text for u in grouped.segments] == [
            "Let's talk about it.",
            "Hey pals, welcome back.",
        ]

    def test_where_is_single_word_artifact_merges_with_following_predicate(self):
        # The 1.3s silence before "Where's" must not also cut after it to leave a lone
        # "Where's" cue in front of "your eye looking?".
        tokens = ["So,", "for", "example.", "Where's", "your", "eye", "looking?"]
        times = [
            (0, 400),
            (400, 700),
            (700, 1200),
            (1600, 2000),
            (2000, 2200),
            (2200, 2400),
            (2400, 2800),
        ]
        words = _make_word_stream([(t, s, e) for t, (s, e) in zip(tokens, times, strict=True)])
        track = self._track_with_silences(3800, [(1000, 1900)])
        grouped = group_words_to_utterances(words, speech_activity=track)
        assert [u.text for u in grouped.segments] == [
            "So, for example.",
            "Where's your eye looking?",
        ]


# ---------------------------------------------------------------------------
# 6. L3-B Selective Bilingual Display Projection & 3 Deterministic Gates
# ---------------------------------------------------------------------------


def _make_utterance(
    uid: str,
    en_tokens: list[tuple[str, int, int]],
    zh: str,
    optimized_text: str | None = None,
) -> ASRDataSeg:
    words = [ASRDataSeg(tok, s, e) for tok, s, e in en_tokens]
    raw_en = " ".join(tok for tok, _, _ in en_tokens)
    text = optimized_text if optimized_text is not None else raw_en
    opt_map = (
        SubtitleOptimizer.build_optimized_word_mapping(words, text)
        if optimized_text is not None
        else None
    )
    return ASRDataSeg(
        text=text,
        start_time=words[0].start_time,
        end_time=words[-1].end_time,
        translated_text=zh,
        words=words,
        raw_text=raw_en,
        utterance_id=uid,
        vad_silence_after_ms=300,
        is_sentence_end=True,
        optimized_word_map=opt_map,
    )


class TestL3BProjection:
    def test_1z1e_and_1z2e_passthrough_without_calling_projector(self, monkeypatch):
        # Exercise the 1Z+2E policy independently of the host's installed fonts.
        en_1z2e = [
            (w, i * 250, (i + 1) * 250)
            for i, w in enumerate(
                "One of the most important things is finding the sweet spot between simplicity and detail.".split()
            )
        ]
        utt = _make_utterance(
            "u_0001",
            en_1z2e,
            "最重要的事情之一，就是在简洁和细节之间找到最佳平衡点。",
        )
        cfg = UtteranceDisplayConfig(enabled=True)
        counter = AssPixelLineCounter()
        monkeypatch.setattr(counter, "count_bilingual_lines", lambda _zh, _en: (1, 2))
        zh_l, en_l = counter.count_bilingual_lines(utt.translated_text, utt.text)
        assert zh_l == 1 and en_l == 2
        assert counter.needs_projection(zh_l, en_l, cfg) is False

        called = False

        def fail_if_called(_u, _sils):
            nonlocal called
            called = True
            return None

        result = project_utterances_to_display_cues(
            ASRData([utt]), config=cfg, projector=fail_if_called, line_counter=counter
        )
        assert called is False
        assert result.schema_version == 2
        assert len(result.segments) == 1
        assert result.segments[0].projection == "passthrough"

    def test_natural_short_utterance_passthrough_is_exempt_from_gate3(self):
        """Natural short spoken turns stay 1:1 on the source clock; Gate 3 only gates slices."""
        utt = _make_utterance("u_0002", [("Right?", 0, 400)], "对吧？")
        cfg = UtteranceDisplayConfig(enabled=True)
        assert utt.end_time - utt.start_time == 400 < cfg.min_cue_duration_ms

        called = False

        def fail_if_called(_u, _sils):
            nonlocal called
            called = True
            return [("Right", "对"), ("?", "吧？")]

        res = project_utterances_to_display_cues(
            ASRData([utt]), config=cfg, projector=fail_if_called
        )
        assert called is False
        assert len(res.segments) == 1
        cue = res.segments[0]
        assert cue.projection == "passthrough"
        assert cue.source_origin == "utterance_passthrough"
        assert (cue.start_time, cue.end_time) == (0, 400)

    def test_valid_conserved_slices_pass_all_3_gates_and_anchor_to_words(self):
        tokens_a = "First we establish the core silhouette using broad shapes and clear proportions,".split()
        tokens_b = "then we refine the highlights so the character reads clearly at small scale.".split()
        all_tokens = tokens_a + tokens_b
        en_words = [(w, i * 220, (i + 1) * 220) for i, w in enumerate(all_tokens)]
        zh_a = "首先我们用大块形状和清晰比例建立核心剪影，"
        zh_b = "接着再细化高光，让角色在小尺寸下也能清楚辨识。"
        utt = _make_utterance("u_0010", en_words, zh_a + zh_b)

        def good_projector(_u, _sils):
            return [
                (" ".join(tokens_a), zh_a),
                (" ".join(tokens_b), zh_b),
            ]

        res = project_utterances_to_display_cues(ASRData([utt]), projector=good_projector)
        assert len(res.segments) == 2
        assert res.segments[0].projection == "aligned_slice"
        assert res.segments[0].start_time == 0
        assert res.segments[0].end_time == len(tokens_a) * 220
        assert res.segments[1].start_time == len(tokens_a) * 220
        assert res.segments[1].end_time == len(all_tokens) * 220
        assert "".join(c.translated_text for c in res.segments) == zh_a + zh_b
        assert res.utterances is not None and len(res.utterances) == 1
        assert res.utterances[0].projection == "aligned_slice"

    def test_gate1_rejects_chinese_rewrite_and_falls_back_to_wrap(self):
        tokens = (
            "First we establish the core silhouette using broad shapes and clear proportions, "
            "then we refine the highlights so the character reads clearly at small scale."
        ).split()
        en_words = [(w, i * 220, (i + 1) * 220) for i, w in enumerate(tokens)]
        zh = "首先我们用大块形状和清晰比例建立核心剪影，接着再细化高光，让角色在小尺寸下也能清楚辨识。"
        utt = _make_utterance("u_0011", en_words, zh)

        # Projector drops one Chinese character ("也") -> Gate 1 must reject!
        def rewriting_projector(_u, _sils):
            return [
                (" ".join(tokens[:13]), "首先我们用大块形状和清晰比例建立核心剪影，"),
                (" ".join(tokens[13:]), "接着再细化高光，让角色在小尺寸下能清楚辨识。"),
            ]

        res = project_utterances_to_display_cues(ASRData([utt]), projector=rewriting_projector)
        assert len(res.segments) == 1
        assert res.segments[0].projection == "fallback_wrap"
        assert res.segments[0].translated_text == zh

    def test_gate2_anchors_with_optimized_word_map_and_rejects_en_drop(self):
        # Raw ASR had "a sprite", optimizer corrected to "Aseprite"
        raw_tokens = (
            "First we open a sprite and sketch the core silhouette with clean proportions, "
            "then we refine the highlights so every frame reads clearly on screen."
        ).split()
        en_words = [(w, i * 220, (i + 1) * 220) for i, w in enumerate(raw_tokens)]
        opt_en = (
            "First we open Aseprite and sketch the core silhouette with clean proportions, "
            "then we refine the highlights so every frame reads clearly on screen."
        )
        zh_a = "首先我们打开Aseprite并用干净的比例勾勒核心剪影，"
        zh_b = "接着我们细化高光，让每一帧在屏幕上都清晰易读。"
        utt = _make_utterance("u_0012", en_words, zh_a + zh_b, optimized_text=opt_en)

        cfg = UtteranceDisplayConfig(enabled=True)
        res_ok = validate_and_anchor_bilingual_slices(
            utt,
            [
                ("First we open Aseprite and sketch the core silhouette with clean proportions,", zh_a),
                ("then we refine the highlights so every frame reads clearly on screen.", zh_b),
            ],
            config=cfg,
        )
        assert res_ok.is_valid is True, res_ok.reason
        assert len(res_ok.cues) == 2
        assert res_ok.cues[0].word_span == (0, 13)  # half-open [0, 13), includes "a" + "sprite"
        assert res_ok.cues[1].word_span == (13, len(raw_tokens))

        # Dropping an English word ("core") must fail Gate 2
        res_bad = validate_and_anchor_bilingual_slices(
            utt,
            [
                ("First we open Aseprite and sketch the silhouette with clean proportions,", zh_a),
                ("then we refine the highlights so every frame reads clearly on screen.", zh_b),
            ],
            config=cfg,
        )
        assert res_bad.is_valid is False
        assert "en_skeleton" in res_bad.reason

    def test_gate3_rejects_short_flash_slice(self):
        tokens = (
            "One two three four five six seven eight nine ten eleven twelve thirteen fourteen "
            "fifteen sixteen seventeen eighteen nineteen twenty twenty-one twenty-two."
        ).split()
        en_words = [(w, i * 200, (i + 1) * 200) for i, w in enumerate(tokens[:-2])]
        t_end = en_words[-1][2]
        en_words.append((tokens[-2], t_end, t_end + 150))
        en_words.append((tokens[-1], t_end + 150, t_end + 300))
        zh = "这是一段需要被测试的足够长的双语字幕内容，用来触发投影并检查最后超短闪现片段是否被拦截。"
        utt = _make_utterance("u_0013", en_words, zh)

        res = validate_and_anchor_bilingual_slices(
            utt,
            [
                (" ".join(tokens[:-2]), zh[:-4]),
                (" ".join(tokens[-2:]), zh[-4:]),
            ],
            config=UtteranceDisplayConfig(enabled=True),
        )
        assert res.is_valid is False
        assert "short_flash" in res.reason

    def test_strong_inversion_fallback_wrap_and_zero_llm_default(self):
        tokens = (
            "Because the palette shifts dramatically when you move from warm daylight shadows "
            "into cool moonlight reflections, every single pixel value needs careful adjustment."
        ).split()
        en_words = [(w, i * 220, (i + 1) * 220) for i, w in enumerate(tokens)]
        zh = "当你从暖色日光阴影过渡到冷色月光反射时，由于调色板会发生剧烈变化，因此每一个像素值都需要仔细调整。"
        utt = _make_utterance("u_0014", en_words, zh)

        # Projector declines strong inversion (returns None) -> fallback_wrap
        res = project_utterances_to_display_cues(
            ASRData([utt]),
            projector=lambda _u, _sils: None,
        )
        assert len(res.segments) == 1
        assert res.segments[0].projection == "fallback_wrap"
        assert res.segments[0].translated_text == zh

        # No projector and no LLM model -> clean fallback_wrap, zero network calls
        res_offline = project_utterances_to_display_cues(ASRData([utt]))
        assert len(res_offline.segments) == 1
        assert res_offline.segments[0].projection == "fallback_wrap"

    def test_cancel_check_propagates_cleanly(self):
        tokens = (
            "First we establish the core silhouette using broad shapes and clear proportions, "
            "then we refine the highlights so the character reads clearly at small scale."
        ).split()
        en_words = [(w, i * 220, (i + 1) * 220) for i, w in enumerate(tokens)]
        utt = _make_utterance(
            "u_0015",
            en_words,
            "首先我们用大块形状和清晰比例建立核心剪影，接着再细化高光，让角色在小尺寸下也能清楚辨识。",
        )
        with pytest.raises(RuntimeError, match="cancelled"):
            project_utterances_to_display_cues(
                ASRData([utt]),
                projector=lambda _u, _sils: None,
                cancel_check=lambda: True,
            )


# ---------------------------------------------------------------------------
# 7. CLI integration & L1+L2 backward compatibility
# ---------------------------------------------------------------------------


class TestCLIIntegrationAndL1L2Compat:
    def test_opt_in_config_default_is_disabled(self):
        cfg = resolve_utterance_display_config({}, Namespace())
        assert cfg.enabled is False
        cfg_on = resolve_utterance_display_config(
            {"subtitle": {"decouple_utterance_display": True}}, Namespace()
        )
        assert cfg_on.enabled is True
        cfg_arg = resolve_utterance_display_config(
            {}, Namespace(decouple_utterance_display=True)
        )
        assert cfg_arg.enabled is True

    def test_prepare_dubbing_subtitle_input_preserves_v1_and_adapts_v2_to_utterances(
        self, tmp_path: Path
    ):
        v1_path = tmp_path / "legacy.json"
        v1_path.write_text(
            json.dumps(
                {
                    "1": {
                        "start_time": 0,
                        "end_time": 1000,
                        "original_subtitle": "Hi",
                        "translated_subtitle": "嗨",
                    }
                }
            ),
            encoding="utf-8",
        )
        assert _prepare_dubbing_subtitle_input(str(v1_path), tmp_path) == str(v1_path)

        utt = ASRDataSeg("One full sentence.", 0, 2000, "一句完整的中文。", utterance_id="u_0001")
        cue1 = ASRDataSeg("One full", 0, 900, "一句完整的", utterance_id="u_0001", cue_id="c_0001")
        cue2 = ASRDataSeg("sentence.", 900, 2000, "中文。", utterance_id="u_0001", cue_id="c_0002")
        v2_path = tmp_path / "decoupled.json"
        ASRData([cue1, cue2], utterances=[utt], schema_version=2).save(str(v2_path))

        handoff = _prepare_dubbing_subtitle_input(str(v2_path), tmp_path)
        assert handoff != str(v2_path)
        handoff_payload = json.loads(Path(handoff).read_text(encoding="utf-8"))
        assert "schema_version" not in handoff_payload
        assert list(handoff_payload.keys()) == ["1"]
        assert handoff_payload["1"]["translated_subtitle"] == "一句完整的中文。"

    def test_sync_subtitle_to_dubbing_plan_keeps_v2_bilingual_source_clock_and_utterances(
        self, tmp_path: Path
    ):
        utt = ASRDataSeg("One full sentence.", 1000, 3000, "一句完整的中文。", utterance_id="u_0001")
        cue1 = ASRDataSeg("One full", 1000, 1900, "一句完整的", utterance_id="u_0001", cue_id="c_0001")
        cue2 = ASRDataSeg("sentence.", 1900, 3000, "中文。", utterance_id="u_0001", cue_id="c_0002")
        v2_path = tmp_path / "sub.json"
        ASRData([cue1, cue2], utterances=[utt], schema_version=2).save(str(v2_path))

        dub_report = tmp_path / "dub_report.json"
        dub_report.write_text(
            json.dumps(
                {
                    "segments": [
                        {
                            "start_ms": 1000,
                            "end_ms": 3000,
                            "dubbed_start_ms": 1000,
                            "dubbed_end_ms": 2400,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        synced = _sync_subtitle_to_dubbing_plan(
            str(v2_path),
            dub_report,
            tmp_path / "synced.srt",
            {"synthesize": {"layout": "target-above"}},
            Namespace(layout="target-above"),
        )
        synced_payload = json.loads(Path(synced).read_text(encoding="utf-8"))
        assert synced_payload["schema_version"] == 2
        # Display cues stay on source clock (1000..1900, 1900..3000), NOT compressed to 2400
        assert synced_payload["display_cues"][0]["start_time"] == 1000
        assert synced_payload["display_cues"][0]["end_time"] == 1900
        assert synced_payload["display_cues"][1]["end_time"] == 3000
        # Utterance track remains intact with spoken punctuation
        assert synced_payload["utterances"][0]["translated_subtitle"] == "一句完整的中文。"

    def test_subtitle_cli_opt_in_decoupled_smoke_offline(self, tmp_path: Path):
        """End-to-end subtitle.run with opt-in decouple_utterance_display=True and stub translator."""
        from videocaptioner.cli.commands.subtitle import run as subtitle_run

        srt_path = tmp_path / "clip.srt"
        words = [
            ("First", 0, 250),
            ("we", 250, 450),
            ("draw", 450, 750),
            ("cleanly.", 750, 1400),
            ("Then", 1400, 1650),
            ("we", 1650, 1850),
            ("shade.", 1850, 2200),
        ]
        ASRData([ASRDataSeg(w, s, e) for w, s, e in words]).save(str(srt_path))
        sr = 16000
        (tmp_path / "clip.parakeet.json").write_text(
            json.dumps(
                {
                    "vad": {
                        "enabled": True,
                        "frame_samples": 512,
                        "raw_speech_intervals_samples": [
                            [0, 950 * sr // 1000],
                            [1400 * sr // 1000, 2200 * sr // 1000],
                        ],
                    }
                }
            ),
            encoding="utf-8",
        )

        out_json = tmp_path / "out.json"
        dummy_translator = _DummyTranslator(batch_num=20, sentence_aware_batching=True)

        args = Namespace(
            input=str(srt_path),
            output=str(out_json),
            format="json",
            optimize=False,
            no_optimize=True,
            no_translate=False,
            no_split=False,
            sentence_first=False,
            legacy_split=False,
            display_split=False,
            display_max_cjk=None,
            decouple_utterance_display=True,
            verbose=False,
            quiet=True,
            config=None,
            api_key=None,
            api_base=None,
            model=None,
            translator="google",
            target_language="zh-Hans",
            reflect=False,
            glossary=None,
            metadata_file=None,
            context_file=None,
            no_auto_glossary=True,
            chapter_minutes=None,
            no_echo_anchoring=False,
            no_targeted_repair=False,
            max_repair_ratio=None,
            max_cjk=None,
            max_english=None,
            prompt=None,
            prompt_file=None,
            thread_num=1,
            batch_size=20,
            layout=None,
        )
        cfg = {
            "subtitle": {"decouple_utterance_display": True, "optimize": False, "translate": True},
            "translate": {"service": "google", "target_language": "zh-Hans", "batch_size": 20},
            "output": {"format": "json"},
        }
        try:
            with patch(
                "videocaptioner.core.translate.TranslatorFactory.create_translator",
                return_value=dummy_translator,
            ):
                rc = subtitle_run(args, cfg)
            assert rc == 0
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            assert payload["schema_version"] == 2
            assert len(payload["utterances"]) == 2
            assert payload["utterances"][0]["vad_silence_after_ms"] == 450
            assert len(payload["display_cues"]) == 2
        finally:
            dummy_translator.stop()


    def test_cli_parser_decouple_utterance_display_flag_and_default_off(self):
        from videocaptioner.cli.main import _build_cli_overrides, build_parser

        parser = build_parser()

        sub_default = parser.parse_args(["subtitle", "demo.srt"])
        assert sub_default.decouple_utterance_display is False
        assert "subtitle" not in _build_cli_overrides(sub_default) or (
            "decouple_utterance_display" not in _build_cli_overrides(sub_default).get("subtitle", {})
        )

        sub_on = parser.parse_args(["subtitle", "demo.srt", "--decouple-utterance-display"])
        assert sub_on.decouple_utterance_display is True
        assert _build_cli_overrides(sub_on)["subtitle"]["decouple_utterance_display"] is True

        proc_default = parser.parse_args(["process", "demo.mp4"])
        assert proc_default.decouple_utterance_display is False

        proc_on = parser.parse_args(["process", "demo.mp4", "--decouple-utterance-display"])
        assert proc_on.decouple_utterance_display is True
        assert _build_cli_overrides(proc_on)["subtitle"]["decouple_utterance_display"] is True

    def test_toml_config_entries_work_without_cli_config_edits(self, tmp_path: Path):
        from videocaptioner.cli.config import build_config
        from videocaptioner.cli.main import _build_cli_overrides, build_parser

        parser = build_parser()
        args_default = parser.parse_args(["subtitle", "demo.srt"])
        cli_ov = _build_cli_overrides(args_default)

        cases = [
            ("default_off.toml", "", False),
            ("sub_flag.toml", "[subtitle]\ndecouple_utterance_display = true\n", True),
            ("sub_ud.toml", "[subtitle.utterance_display]\nenabled = true\n", True),
            ("top_ud.toml", "[utterance_display]\nenabled = true\n", True),
        ]
        for fname, body, expected in cases:
            cfg_file = tmp_path / fname
            cfg_file.write_text(body, encoding="utf-8")
            merged = build_config(cli_overrides=cli_ov, config_path=cfg_file)
            resolved = resolve_utterance_display_config(merged, args_default)
            assert resolved.enabled is expected, fname

    def test_subtitle_cli_default_off_emits_legacy_v1_flat_json(self, tmp_path: Path):
        from videocaptioner.cli.commands.subtitle import run as subtitle_run

        srt_path = tmp_path / "legacy_in.srt"
        ASRData([ASRDataSeg("Hello world.", 0, 1200)]).save(str(srt_path))
        out_json = tmp_path / "legacy_out.json"
        dummy = _DummyTranslator(batch_num=20, sentence_aware_batching=False)
        args = Namespace(
            input=str(srt_path),
            output=str(out_json),
            format="json",
            optimize=False,
            no_optimize=True,
            no_translate=False,
            no_split=True,
            sentence_first=False,
            legacy_split=False,
            display_split=False,
            display_max_cjk=None,
            decouple_utterance_display=False,
            verbose=False,
            quiet=True,
            config=None,
            api_key=None,
            api_base=None,
            model=None,
            translator="google",
            target_language="zh-Hans",
            reflect=False,
            glossary=None,
            metadata_file=None,
            context_file=None,
            no_auto_glossary=True,
            chapter_minutes=None,
            no_echo_anchoring=False,
            no_targeted_repair=False,
            max_repair_ratio=None,
            max_cjk=None,
            max_english=None,
            prompt=None,
            prompt_file=None,
            thread_num=1,
            batch_size=20,
            layout=None,
        )
        cfg = {
            "subtitle": {"optimize": False, "translate": True, "split": False},
            "translate": {"service": "google", "target_language": "zh-Hans", "batch_size": 20},
            "output": {"format": "json"},
        }
        try:
            with patch(
                "videocaptioner.core.translate.TranslatorFactory.create_translator",
                return_value=dummy,
            ):
                rc = subtitle_run(args, cfg)
            assert rc == 0
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            assert "schema_version" not in payload
            assert "utterances" not in payload
            assert "display_cues" not in payload
            assert list(payload.keys()) == ["1"]
        finally:
            dummy.stop()


# ---------------------------------------------------------------------------
# 8. Optional local frozen-artifact smoke check (skipped cleanly in CI)
# ---------------------------------------------------------------------------


def test_optional_frozen_parakeet_word_conservation():
    repo_root = Path(__file__).resolve().parents[3]
    run_dir = (
        repo_root
        / "work-dir"
        / "runs"
        / "adamcyounis"
        / "remake_p2_elastic_v2_20261217_01"
        / "01_Gu7xtenFnNQ"
    )
    srt = run_dir / "source.srt"
    pk = run_dir / "source.parakeet.json"
    if not (srt.exists() and pk.exists()):
        pytest.skip("Local frozen AdamCYounis artifacts not present")

    raw = ASRData.from_subtitle_file(str(srt))
    track = SpeechActivityTrack.from_parakeet_report(pk)
    assert track.available is True
    grouped = group_words_to_utterances(raw, speech_activity=track)
    assert sum(len(s.words or []) for s in grouped.segments) == len(raw.segments)
    window_utts = [s for s in grouped.segments if s.end_time >= 459000 and s.start_time <= 469000]
    assert len(window_utts) >= 1
    assert all(u.start_time < u.end_time for u in window_utts)
