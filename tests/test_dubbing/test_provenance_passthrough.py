import json
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from videocaptioner.core.dubbing import DubbingConfig, DubbingPipeline
from videocaptioner.core.dubbing.models import DubbingSegment
from videocaptioner.core.dubbing.subtitle_parser import load_dubbing_segments
from videocaptioner.core.speech import SynthesisResult


def _write_tone_wav(path: str, duration_ms: int, sample_rate: int = 24000) -> None:
    frames = max(1, round(duration_ms * sample_rate / 1000))
    time_axis = np.arange(frames, dtype=np.float64) / sample_rate
    pcm = (np.sin(2.0 * np.pi * 220.0 * time_axis) * 6000.0).astype("<i2")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


class _FixedDurationSynthesizer:
    supports_request_speed = False

    def __init__(self, ms_per_char: float = 100.0):
        self.ms_per_char = ms_per_char
        self.config = SimpleNamespace(speed=1.0)
        self.calls: list[str] = []

    def synthesize(self, request):
        self.calls.append(request.text)
        duration_ms = max(60, int(round(len(request.text) * self.ms_per_char)))
        _write_tone_wav(request.output_path, duration_ms)
        return SynthesisResult(
            output_path=str(request.output_path),
            voice=request.voice or "mock",
            format="wav",
            provider_metadata={},
        )


def _config() -> DubbingConfig:
    return DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="mock",
        voice="Kore",
        speed=1.0,
        trim_silence=False,
        fit_mode="tempo",
        max_speed=1.35,
        scheduler="global_qp",
        pilot_speed_calibration=False,
        global_qp_soft_max_rate=1.20,
        merge_phrases=True,
        tts_workers=2,
    )


def _plain_two_utterance_data() -> dict[str, dict[str, object]]:
    return {
        "1": {
            "start_time": 0,
            "end_time": 2200,
            "original_subtitle": "And we can discuss the first clause,",
            "translated_subtitle": "而且我们可以讨论前半句，",
        },
        "2": {
            "start_time": 2300,
            "end_time": 4200,
            "original_subtitle": "and the clear distinction after it.",
            "translated_subtitle": "以及后半句清晰的区别。",
        },
    }


def _provenance_data() -> dict[str, dict[str, object]]:
    data = _plain_two_utterance_data()
    data["1"].update(
        {
            "utterance_id": "utt-1",
            "display_cue_ids": ["cue-1", "cue-2"],
            "raw_subtitle": "And we can discuss the first clause,",
            "vad_silence_after_ms": 120,
            "is_sentence_end": False,
            "projection_status": "projected",
            "optimized_word_map": {"0": [0, 1]},
            "timing_clock": "source_clock_marker",
            "timing_state": {"phase": "planned"},
            "vad_boundary_policy": "preserve",
        }
    )
    data["2"].update(
        {
            "utterance_id": "utt-2",
            "display_cue_ids": ["cue-2", "cue-3"],
            "raw_subtitle": "and the clear distinction after it.",
            "vad_silence_after_ms": 0,
            "is_sentence_end": True,
            "projection_status": "exact",
            "optimized_word_map": [{"raw": 2, "optimized": 2}],
            "timing_clock": "source_clock_marker",
            "timing_state": {"phase": "projected"},
            "vad_boundary_policy": "trim_to_speech",
        }
    )
    return data


def test_segment_defaults_unchanged_without_provenance():
    segment = DubbingSegment(index=1, start_ms=0, end_ms=1000, text="hello")
    assert segment.provenance is None


def test_json_provenance_roundtrip_and_invalid_types_are_ignored(tmp_path):
    data = _provenance_data()
    data["3"] = {
        "start_time": 4300,
        "end_time": 5200,
        "original_subtitle": "Third line.",
        "translated_subtitle": "第三行。",
        "utterance_id": {"bad": "type"},
        "display_cue_ids": "not-a-list",
        "raw_subtitle": 123,
        "vad_silence_after_ms": "120",
        "is_sentence_end": 1,
        "projection_status": ["bad"],
        "optimized_word_map": "not-a-map",
        "timing_clock": 42,
        "timing_state": 3.14,
        "vad_boundary_policy": False,
    }
    data["4"] = {
        "start_time": 5300,
        "end_time": 6100,
        "original_subtitle": "Fourth line.",
        "translated_subtitle": "第四行。",
        "utterance_id": "utt-4",
        "raw_subtitle": "Fourth line.",
        "vad_silence_after_ms": -5,
        "optimized_word_map": {"kept": True},
    }
    path = tmp_path / "provenance.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    segments = load_dubbing_segments(str(path))

    assert len(segments) == 4
    assert segments[0].text == "而且我们可以讨论前半句，"
    assert segments[0].source_text == "And we can discuss the first clause,"
    assert segments[0].provenance == {
        "utterance_id": "utt-1",
        "display_cue_ids": ["cue-1", "cue-2"],
        "raw_subtitle": "And we can discuss the first clause,",
        "vad_silence_after_ms": 120,
        "is_sentence_end": False,
        "projection_status": "projected",
        "optimized_word_map": {"0": [0, 1]},
        "timing_clock": "source_clock_marker",
        "timing_state": {"phase": "planned"},
        "vad_boundary_policy": "preserve",
    }
    assert segments[1].text == "以及后半句清晰的区别。"
    assert segments[1].provenance == {
        "utterance_id": "utt-2",
        "display_cue_ids": ["cue-2", "cue-3"],
        "raw_subtitle": "and the clear distinction after it.",
        "vad_silence_after_ms": 0,
        "is_sentence_end": True,
        "projection_status": "exact",
        "optimized_word_map": [{"raw": 2, "optimized": 2}],
        "timing_clock": "source_clock_marker",
        "timing_state": {"phase": "projected"},
        "vad_boundary_policy": "trim_to_speech",
    }
    assert segments[2].text == "第三行。"
    assert segments[2].provenance is None
    assert segments[3].text == "第四行。"
    assert segments[3].provenance == {
        "utterance_id": "utt-4",
        "raw_subtitle": "Fourth line.",
        "optimized_word_map": {"kept": True},
    }


def test_plain_json_without_provenance_has_none(tmp_path):
    path = tmp_path / "plain.json"
    path.write_text(
        json.dumps(_plain_two_utterance_data(), ensure_ascii=False), encoding="utf-8"
    )
    segments = load_dubbing_segments(str(path))
    assert len(segments) == 2
    assert all(segment.provenance is None for segment in segments)


def _run_pipeline(tmp_path, monkeypatch, payload, name):
    synth = _FixedDurationSynthesizer()
    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: synth,
    )
    subtitle = tmp_path / f"{name}.json"
    subtitle.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    out_wav = tmp_path / f"{name}.wav"
    DubbingPipeline(_config()).run(
        str(subtitle), str(out_wav), work_dir=str(tmp_path / f"{name}_parts")
    )
    return json.loads(out_wav.with_suffix(".dubbing.json").read_text(encoding="utf-8"))


def test_pipeline_report_passes_through_provenance_without_changing_legacy_shape(
    tmp_path, monkeypatch
):
    plain_report = _run_pipeline(
        tmp_path, monkeypatch, _plain_two_utterance_data(), "plain"
    )
    rich_report = _run_pipeline(
        tmp_path, monkeypatch, _provenance_data(), "provenance"
    )

    assert plain_report["group_count"] == 1
    assert len(plain_report["groups"]) == 1
    assert plain_report["groups"][0]["segment_indices"] == [1, 2]
    assert all("provenance" not in segment for segment in plain_report["segments"])
    assert all(
        "utterance_ids" not in group and "display_cue_ids" not in group
        for group in plain_report["groups"]
    )

    assert rich_report["group_count"] == 1
    assert rich_report["groups"][0]["segment_indices"] == [1, 2]
    assert rich_report["groups"][0]["utterance_ids"] == ["utt-1", "utt-2"]
    assert rich_report["groups"][0]["display_cue_ids"] == [
        "cue-1",
        "cue-2",
        "cue-3",
    ]
    assert rich_report["segments"][0]["provenance"] == {
        "utterance_id": "utt-1",
        "display_cue_ids": ["cue-1", "cue-2"],
        "raw_subtitle": "And we can discuss the first clause,",
        "vad_silence_after_ms": 120,
        "is_sentence_end": False,
        "projection_status": "projected",
        "optimized_word_map": {"0": [0, 1]},
        "timing_clock": "source_clock_marker",
        "timing_state": {"phase": "planned"},
        "vad_boundary_policy": "preserve",
    }
    assert rich_report["segments"][1]["provenance"] == {
        "utterance_id": "utt-2",
        "display_cue_ids": ["cue-2", "cue-3"],
        "raw_subtitle": "and the clear distinction after it.",
        "vad_silence_after_ms": 0,
        "is_sentence_end": True,
        "projection_status": "exact",
        "optimized_word_map": [{"raw": 2, "optimized": 2}],
        "timing_clock": "source_clock_marker",
        "timing_state": {"phase": "projected"},
        "vad_boundary_policy": "trim_to_speech",
    }
    assert set(rich_report["segments"][0]) - set(plain_report["segments"][0]) == {
        "provenance"
    }
    assert set(rich_report["groups"][0]) - set(plain_report["groups"][0]) == {
        "utterance_ids",
        "display_cue_ids",
    }
    tts_text = rich_report["groups"][0]["tts_text"]
    assert tts_text == plain_report["groups"][0]["tts_text"]
    assert "timing_clock" not in tts_text
    assert "source_clock_marker" not in tts_text
    assert "而且我们可以讨论前半句" in tts_text
    assert "以及后半句清晰的区别" in tts_text
    assert rich_report["display_cue_count"] == plain_report["display_cue_count"]
