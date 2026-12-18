"""Offline joint L3+L4 -> dubbing handoff -> L1+L2 pipeline -> sync integration test.

Real path exercised end to end:

L3 default optimize (CLI parser -> ``subtitle.run`` -> ``SubtitleOptimizer`` ->
``LLMTranslator``/``BaseTranslator`` -> utterance projection -> schema v2 JSON)
-> ``process._prepare_dubbing_subtitle_input`` flat v1 utterance handoff ->
``load_dubbing_segments`` -> ``DubbingPipeline`` (``scheduler="global_qp"``,
optional pause-aware energy VAD) -> dubbing report + synced SRT ->
``process._sync_subtitle_to_dubbing_plan`` for bilingual and target-only layouts.

Only the network/model boundary (``_call_llm_api``) and the TTS provider
boundary (``create_speech_synthesizer``) are replaced with deterministic
in-process fakes. Local ``ffmpeg`` is used for tempo/timeline/VAD decoding.
Python sockets are blocked for the whole test.
"""

from __future__ import annotations

import ast
import copy
import json
import re
import socket
import wave
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from videocaptioner.cli.commands import process as process_cmd
from videocaptioner.cli.main import main
from videocaptioner.core.asr.asr_data import ASRData
from videocaptioner.core.dubbing import DubbingConfig, DubbingPipeline
from videocaptioner.core.dubbing.models import DubbingSegment
from videocaptioner.core.dubbing.subtitle_parser import load_dubbing_segments
from videocaptioner.core.speech import SynthesisResult

RAW_EN_1 = (
    "First we open a sprite and fix dont pixle settings, then we refine "
    "the highlights so every frame reads clearly on screen."
)
OPT_EN_1 = (
    "First we open Aseprite and fix do not pixel settings, then we refine "
    "the highlights so every frame reads clearly on screen."
)
EN_A = "First we open Aseprite and fix do not pixel settings,"
EN_B = "then we refine the highlights so every frame reads clearly on screen."
ZH_1 = (
    "首先我们打开Aseprite并修正像素设置，接着细化高光层次，"
    "让每一帧在屏幕上都能清晰易读。"
)
ZH_A = "首先我们打开Aseprite并修正像素设置，"
ZH_B = "接着细化高光层次，让每一帧在屏幕上都能清晰易读。"
RAW_EN_2 = (
    "Because the palette shifts dramatically when you move from warm daylight "
    "shadows into cool moonlight reflections, every single pixel needs careful "
    "adjustment."
)
ZH_2 = (
    "当你从暖色日光阴影过渡到冷色月光反射时，由于调色板会发生剧烈变化，"
    "因此每一个像素都需要仔细调整。"
)
EN_3 = "Right?"
ZH_3 = "对吗？"

EXPECTED_RAW_1_WORDS = RAW_EN_1.split()
EXPECTED_RAW_2_WORDS = RAW_EN_2.split()
UTTERANCE_INTERVALS = [(0, 4840), (5320, 10160), (10560, 10880)]
CUE_INTERVALS = [(0, 2200), (2200, 4840), (5320, 10160), (10560, 10880)]
SOURCE_SPEECH_INTERVALS = UTTERANCE_INTERVALS
FAKE_TTS_MS_PER_CHAR = 115.0
FAKE_TTS_BASE_SPEED = 1.05


def _srt_ts(ms: int) -> str:
    hours, remainder = divmod(ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _write_srt(entries: list[tuple[str, int, int]], path: Path) -> None:
    blocks = [
        f"{idx}\n{_srt_ts(start)} --> {_srt_ts(end)}\n{text}\n"
        for idx, (text, start, end) in enumerate(entries, 1)
    ]
    path.write_text("\n".join(blocks), encoding="utf-8")


def _write_offline_config(path: Path) -> None:
    path.write_text(
        """
[llm]
api_key = "offline-test-placeholder"
model = "offline-test-model"
api_base = "http://offline.invalid/v1"

[translate]
service = "llm"
target_language = "zh-Hans"
auto_glossary = false

[synthesize]
style = "bilingual-clean"
layout = "target-above"

[output]
format = "json"
""".strip()
        + "\n",
        encoding="utf-8",
    )


def _build_default_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Write the same deterministic word-level SRT + VAD sidecar fixture as L3 tests."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    u1_words = [
        (word, index * 220, (index + 1) * 220)
        for index, word in enumerate(EXPECTED_RAW_1_WORDS)
    ]
    cursor = u1_words[-1][2] + 480
    u2_words = [
        (word, cursor + index * 220, cursor + (index + 1) * 220)
        for index, word in enumerate(EXPECTED_RAW_2_WORDS)
    ]
    cursor = u2_words[-1][2] + 400
    u3_words = [(EN_3, cursor, cursor + 320)]

    srt_path = tmp_path / "fixture.srt"
    _write_srt(u1_words + u2_words + u3_words, srt_path)

    sample_rate = 16_000
    speech_ms = [
        (u1_words[0][1], u1_words[-1][2]),
        (u2_words[0][1], u2_words[-1][2]),
        (u3_words[0][1], u3_words[-1][2]),
    ]
    (tmp_path / "fixture.parakeet.json").write_text(
        json.dumps(
            {
                "vad": {
                    "enabled": True,
                    "frame_samples": 512,
                    "raw_speech_intervals_samples": [
                        [
                            start * sample_rate // 1000,
                            end * sample_rate // 1000,
                        ]
                        for start, end in speech_ms
                    ],
                }
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    cfg_path = tmp_path / "offline.toml"
    _write_offline_config(cfg_path)
    return srt_path, cfg_path


def _fake_response(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def _block_python_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if any Python-level network connection is attempted."""

    def blocked(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("offline joint test must not open network sockets")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


def _install_offline_model_layer(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Fake only the LLM model call boundary; unexpected prompts fail loudly."""
    calls: dict[str, Any] = {
        "optimizer": 0,
        "translator": 0,
        "projector": 0,
        "projector_payloads": [],
    }
    translations = {
        OPT_EN_1: ZH_1,
        RAW_EN_2: ZH_2,
        EN_3: ZH_3,
    }

    def fake_call_llm_api(
        messages: list[dict[str, Any]],
        model: str,
        temperature: float | int = 1,
        **kwargs: Any,
    ) -> SimpleNamespace:
        del model, temperature, kwargs
        system = str(messages[0]["content"])
        user = str(messages[-1]["content"])
        if "professional subtitle correction expert" in system:
            calls["optimizer"] += 1
            match = re.search(r"<input_subtitle>(.*?)</input_subtitle>", user, re.S)
            assert match is not None
            chunk = ast.literal_eval(match.group(1))
            optimized = {
                key: text.replace("a sprite", "Aseprite")
                .replace("dont", "do not")
                .replace("pixle", "pixel")
                for key, text in chunk.items()
            }
            return _fake_response(json.dumps(optimized, ensure_ascii=False))
        if "strict bilingual subtitle boundary marker" in system:
            calls["projector"] += 1
            payload = json.loads(user)
            calls["projector_payloads"].append(payload)
            if payload["en"] == OPT_EN_1:
                return _fake_response(
                    json.dumps(
                        {
                            "splittable": True,
                            "slices": [
                                {"en": EN_A, "zh": ZH_A},
                                {"en": EN_B, "zh": ZH_B},
                            ],
                        },
                        ensure_ascii=False,
                    )
                )
            if payload["en"] == RAW_EN_2:
                return _fake_response(
                    json.dumps({"splittable": False, "reason": "strong_inversion"})
                )
            raise AssertionError(f"unexpected projector payload: {payload}")
        if "professional video subtitle and voiceover translator" in system:
            calls["translator"] += 1
            chunk = json.loads(user)
            out: dict[str, dict[str, str]] = {}
            for key, src in chunk.items():
                if src not in translations:
                    raise AssertionError(f"unexpected translator source: {src!r}")
                out[key] = {"src": src, "tr": translations[src]}
            return _fake_response(json.dumps(out, ensure_ascii=False))
        raise AssertionError(f"unexpected model request: {system[:120]!r}")

    monkeypatch.setattr(
        "videocaptioner.core.llm.client._call_llm_api", fake_call_llm_api
    )

    def _network_client_forbidden() -> Any:
        raise AssertionError("real LLM client must not be created for offline fixture")

    monkeypatch.setattr(
        "videocaptioner.core.llm.client.get_llm_client", _network_client_forbidden
    )
    monkeypatch.setattr("videocaptioner.core.utils.cache._cache_enabled", False)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://offline.invalid/v1")
    monkeypatch.setenv("OPENAI_MODEL", "offline-test-model")
    monkeypatch.delenv("VIDEOCAPTIONER_LLM_API_KEY", raising=False)
    monkeypatch.delenv("VIDEOCAPTIONER_LLM_API_BASE", raising=False)
    monkeypatch.delenv("VIDEOCAPTIONER_LLM_MODEL", raising=False)
    monkeypatch.delenv("VIDEOCAPTIONER_PRODUCTION_MODE", raising=False)
    monkeypatch.delenv("VIDEOCAPTIONER_TARGET_LANG", raising=False)
    monkeypatch.delenv("VIDEOCAPTIONER_GLOSSARY_FILE", raising=False)
    return calls


def _run_default_optimize_cli(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    calls = _install_offline_model_layer(monkeypatch)
    srt_path, cfg_path = _build_default_fixture(work_dir)
    out_path = work_dir / "default_optimize_v2.json"
    rc = main(
        [
            "subtitle",
            str(srt_path),
            "--config",
            str(cfg_path),
            "--decouple-utterance-display",
            "--translator",
            "llm",
            "--target-language",
            "zh-Hans",
            "--format",
            "json",
            "-o",
            str(out_path),
            "--thread-num",
            "1",
            "--batch-size",
            "20",
            "--quiet",
        ]
    )
    assert rc == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    return payload, out_path, calls


def _write_sine_wav(
    path: str | Path,
    duration_ms: int,
    *,
    sample_rate: int = 24_000,
    frequency: float = 220.0,
    amplitude: float = 6_000.0,
) -> None:
    frames = max(1, round(duration_ms * sample_rate / 1000))
    time_axis = np.arange(frames, dtype=np.float64) / sample_rate
    pcm = (np.sin(2.0 * np.pi * frequency * time_axis) * amplitude).astype("<i2")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def _write_source_audio(path: Path, speech_intervals: list[tuple[int, int]]) -> None:
    """Deterministic 16 kHz source track with speech energy only in known intervals."""
    sample_rate = 16_000
    total_ms = max(end for _start, end in speech_intervals)
    total_samples = int(round(total_ms * sample_rate / 1000))
    samples = np.zeros(total_samples, dtype=np.float64)
    for start, end in speech_intervals:
        start_idx = int(round(start * sample_rate / 1000))
        end_idx = min(total_samples, int(round(end * sample_rate / 1000)))
        indexes = np.arange(start_idx, end_idx, dtype=np.float64)
        samples[start_idx:end_idx] = (
            np.sin(2.0 * np.pi * 440.0 * indexes / sample_rate) * 0.35
        )
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


class _OfflineToneSynthesizer:
    """Minimal legal fake TTS provider: deterministic tone + character boundaries."""

    supports_request_speed = True

    def __init__(self, ms_per_char: float = FAKE_TTS_MS_PER_CHAR) -> None:
        self.ms_per_char = ms_per_char
        self.requests: list[dict[str, Any]] = []

    def synthesize(self, request: Any) -> SynthesisResult:
        speed = (
            float(request.speed)
            if request.speed is not None
            else FAKE_TTS_BASE_SPEED
        )
        duration_ms = max(
            120, int(round(len(request.text) * self.ms_per_char / speed))
        )
        _write_sine_wav(request.output_path, duration_ms)
        self.requests.append(
            {
                "text": request.text,
                "speed": request.speed,
                "duration_ms": duration_ms,
            }
        )
        char_count = max(1, len(request.text))
        boundaries = []
        for index, char in enumerate(request.text):
            offset = int(round(duration_ms * index / char_count))
            end = int(round(duration_ms * (index + 1) / char_count))
            boundaries.append(
                {
                    "text": char,
                    "offset_ms": offset,
                    "duration_ms": max(1, end - offset),
                }
            )
        return SynthesisResult(
            request.output_path,
            request.voice or "offline-fake-voice",
            "wav",
            {},
            boundaries,
        )


def _run_dubbing_pipeline(
    handoff_path: str,
    out_wav: Path,
    work_dir: Path,
    synthesizer: _OfflineToneSynthesizer,
    *,
    pause_aware: bool,
    source_wav: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Any, dict[str, Any], DubbingConfig]:
    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda config: synthesizer,
    )

    def _forbidden_real_tts_factory(config: Any) -> Any:
        raise AssertionError("real TTS provider factory must not run offline")

    monkeypatch.setattr(
        "videocaptioner.core.speech.create_speech_synthesizer",
        _forbidden_real_tts_factory,
    )
    config = DubbingConfig(
        provider="siliconflow",
        api_key="offline-placeholder",
        base_url="http://offline.invalid",
        model="offline-tts-model",
        voice="offline-voice",
        response_format="wav",
        use_cache=False,
        scheduler="global_qp",
        pause_aware_grouping=pause_aware,
        source_audio_path=str(source_wav) if pause_aware else "",
    )
    result = DubbingPipeline(config).run(
        handoff_path,
        str(out_wav),
        work_dir=str(work_dir),
        text_track="target",
    )
    report_path = out_wav.with_suffix(".dubbing.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return result, report, config


def _prepare_joint_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, Any], Path, dict[str, Any], str, dict[str, Any], list[DubbingSegment]]:
    _block_python_network(monkeypatch)
    payload, v2_path, calls = _run_default_optimize_cli(tmp_path / "l3", monkeypatch)
    handoff_dir = tmp_path / "handoff"
    handoff_dir.mkdir(parents=True, exist_ok=True)
    handoff_path = process_cmd._prepare_dubbing_subtitle_input(
        str(v2_path), handoff_dir
    )
    handoff_data = json.loads(Path(handoff_path).read_text(encoding="utf-8"))
    segments = load_dubbing_segments(handoff_path, text_track="target")
    return payload, v2_path, calls, handoff_path, handoff_data, segments


def _source_audio_path(tmp_path: Path) -> Path:
    path = tmp_path / "source_audio.wav"
    _write_source_audio(path, SOURCE_SPEECH_INTERVALS)
    return path


def _expected_provenance(payload: dict[str, Any], index: int) -> dict[str, Any]:
    item = payload["utterances"][index]
    expected: dict[str, Any] = {}
    for key in (
        "utterance_id",
        "display_cue_ids",
        "vad_silence_after_ms",
        "is_sentence_end",
        "projection_status",
    ):
        if key in item:
            expected[key] = item[key]
    raw_text = item.get("raw_subtitle")
    if not isinstance(raw_text, str) or not raw_text:
        fallback = item.get("original_subtitle")
        raw_text = fallback if isinstance(fallback, str) else ""
    if raw_text:
        expected["raw_subtitle"] = raw_text
    if item.get("optimized_word_map") is not None:
        expected["optimized_word_map"] = item["optimized_word_map"]
    for key in ("timing_clock", "timing_state", "vad_boundary_policy"):
        if key in payload:
            expected[key] = payload[key]
    return expected


def _merge_fixture_payload() -> dict[str, Any]:
    """Two short utterances 100ms apart that L2 must merge into one phrase group."""
    return {
        "schema_version": 2,
        "timing_clock": "source_audio",
        "timing_state": "untrimmed_source_audio",
        "time_unit": "ms",
        "vad_boundary_policy": {
            "source": "parakeet_report",
            "mode": "full_contiguous_silence",
            "boundary_lookback_ms": 160,
            "boundary_lookahead_ms": 160,
            "frame_ms": 32.0,
            "time_unit": "ms",
            "null_meaning": "vad_unavailable",
            "zero_meaning": "continuous_speech",
        },
        "utterances": [
            {
                "utterance_id": "u_m1",
                "start_time": 0,
                "end_time": 1100,
                "original_subtitle": "And we can discuss the first clause,",
                "raw_subtitle": "And we can discus the first clause,",
                "translated_subtitle": "而且先讨论前半句，",
                "is_sentence_end": False,
                "vad_silence_after_ms": 120,
                "projection_status": "aligned_slice",
                "display_cue_ids": ["c_m1", "c_shared"],
                "words": [
                    {"text": "And", "start_time": 0, "end_time": 200},
                    {"text": "we", "start_time": 200, "end_time": 400},
                ],
                "optimized_word_map": [[0, 1], [1, 2]],
            },
            {
                "utterance_id": "u_m2",
                "start_time": 1200,
                "end_time": 2300,
                "original_subtitle": "and the clear distinction after it.",
                "raw_subtitle": "and the clear distinction after it.",
                "translated_subtitle": "以及后半句的区别。",
                "is_sentence_end": True,
                "vad_silence_after_ms": 0,
                "projection_status": "passthrough",
                "display_cue_ids": ["c_shared", "c_m2"],
                "words": [
                    {"text": "and", "start_time": 1200, "end_time": 1400},
                    {"text": "after", "start_time": 1900, "end_time": 2300},
                ],
                "optimized_word_map": [[0, 1]],
            },
        ],
        "display_cues": [
            {
                "cue_id": "c_m1",
                "utterance_id": "u_m1",
                "start_time": 0,
                "end_time": 1100,
                "original_subtitle": "And we can discuss the first clause,",
                "translated_subtitle": "而且先讨论前半句，",
                "projection": "aligned_slice",
                "source_origin": "llm_bilingual_projector",
                "word_span": [0, 2],
                "zh_char_span": [0, 9],
            },
            {
                "cue_id": "c_shared",
                "utterance_id": "u_m1",
                "start_time": 1000,
                "end_time": 1100,
                "original_subtitle": "clause,",
                "translated_subtitle": "前半句，",
                "projection": "aligned_slice",
                "source_origin": "llm_bilingual_projector",
                "word_span": [0, 1],
                "zh_char_span": [0, 3],
            },
            {
                "cue_id": "c_m2",
                "utterance_id": "u_m2",
                "start_time": 1200,
                "end_time": 2300,
                "original_subtitle": "and the clear distinction after it.",
                "translated_subtitle": "以及后半句的区别。",
                "projection": "passthrough",
                "source_origin": "utterance_passthrough",
                "word_span": [0, 2],
                "zh_char_span": [0, 9],
            },
        ],
    }


def _has(structured: Any, key: str) -> bool:
    if isinstance(structured, dict):
        if key in structured:
            return True
        provenance = structured.get("provenance")
        return isinstance(provenance, dict) and key in provenance
    if hasattr(structured, key):
        return True
    provenance = getattr(structured, "provenance", None)
    return isinstance(provenance, dict) and key in provenance


def _text_present(structured: Any, primary: str, fallback: str) -> bool:
    if isinstance(structured, dict):
        value = structured.get(primary, structured.get(fallback, ""))
    else:
        value = getattr(structured, primary, None) or getattr(
            structured, fallback, ""
        )
    return bool(str(value or "").strip())


def _field_presence_matrix(
    payload: dict[str, Any],
    handoff_data: dict[str, Any],
    segments: list[DubbingSegment],
    report: dict[str, Any],
    *,
    synced_bilingual: dict[str, Any] | None = None,
) -> dict[str, dict[str, bool | None]]:
    """Structured field/provenance matrix across the four boundaries."""
    utt = payload["utterances"][0]
    cue = payload["display_cues"][0]
    row1 = handoff_data["1"]
    row2 = handoff_data["2"]
    dubbing_segment = segments[0]
    report_segment = report["segments"][0]
    synced_utt = (
        synced_bilingual["utterances"][0] if synced_bilingual is not None else None
    )
    synced_cue = (
        synced_bilingual["display_cues"][0]
        if synced_bilingual is not None
        else None
    )

    columns = {
        "l3_v2_utterance": utt,
        "l3_v2_display_cue": cue,
        "handoff_v1_row1": row1,
        "handoff_v1_row2": row2,
        "l1_dubbing_segment": dubbing_segment,
        "l1_report_segment": report_segment,
        "synced_bilingual_v2_utterance": synced_utt,
        "synced_bilingual_v2_cue": synced_cue,
    }

    key_fields = (
        "utterance_id",
        "cue_id",
        "word_span",
        "zh_char_span",
        "optimized_word_map",
        "raw_subtitle",
        "words",
        "vad_silence_after_ms",
        "is_sentence_end",
        "projection_status",
        "projection",
        "source_origin",
        "display_cue_ids",
        "timing_clock",
        "timing_state",
        "vad_boundary_policy",
    )
    matrix: dict[str, dict[str, bool | None]] = {}
    for field in key_fields:
        matrix[field] = {
            name: (None if obj is None else _has(obj, field))
            for name, obj in columns.items()
        }
    matrix["source_text(optimized)"] = {
        "l3_v2_utterance": _text_present(utt, "original_subtitle", "text"),
        "l3_v2_display_cue": _text_present(cue, "original_subtitle", "text"),
        "handoff_v1_row1": _text_present(row1, "original_subtitle", "text"),
        "handoff_v1_row2": _text_present(row2, "original_subtitle", "text"),
        "l1_dubbing_segment": _text_present(
            dubbing_segment, "source_text", "source_text"
        ),
        "l1_report_segment": _text_present(
            report_segment, "source_text", "source_text"
        ),
        "synced_bilingual_v2_utterance": (
            None
            if synced_utt is None
            else _text_present(synced_utt, "original_subtitle", "text")
        ),
        "synced_bilingual_v2_cue": (
            None
            if synced_cue is None
            else _text_present(synced_cue, "original_subtitle", "text")
        ),
    }
    matrix["target_text(translated)"] = {
        "l3_v2_utterance": _text_present(utt, "translated_subtitle", "text"),
        "l3_v2_display_cue": _text_present(cue, "translated_subtitle", "text"),
        "handoff_v1_row1": _text_present(row1, "translated_subtitle", "text"),
        "handoff_v1_row2": _text_present(row2, "translated_subtitle", "text"),
        "l1_dubbing_segment": _text_present(dubbing_segment, "text", "text"),
        "l1_report_segment": _text_present(report_segment, "text", "text"),
        "synced_bilingual_v2_utterance": (
            None
            if synced_utt is None
            else _text_present(synced_utt, "translated_subtitle", "text")
        ),
        "synced_bilingual_v2_cue": (
            None
            if synced_cue is None
            else _text_present(synced_cue, "translated_subtitle", "text")
        ),
    }
    matrix["l1_timing(phase=dubbed/group)"] = {
        "l3_v2_utterance": False,
        "l3_v2_display_cue": False,
        "handoff_v1_row1": False,
        "handoff_v1_row2": False,
        "l1_dubbing_segment": all(
            hasattr(dubbing_segment, key)
            for key in ("group_id", "dubbed_start_ms", "dubbed_end_ms", "boundary_source")
        ),
        "l1_report_segment": all(
            key in report_segment
            for key in ("group_id", "dubbed_start_ms", "dubbed_end_ms", "boundary_source")
        ),
        "synced_bilingual_v2_utterance": (
            None if synced_utt is None else False
        ),
        "synced_bilingual_v2_cue": (None if synced_cue is None else False),
    }
    return matrix


def _assert_base_field_matrix(
    matrix: dict[str, dict[str, bool | None]],
) -> None:
    base_columns = (
        "l3_v2_utterance",
        "l3_v2_display_cue",
        "handoff_v1_row1",
        "handoff_v1_row2",
        "l1_dubbing_segment",
        "l1_report_segment",
    )
    expected: dict[str, tuple[bool, ...]] = {
        "utterance_id": (True, True, True, True, True, True),
        "cue_id": (False, True, False, False, False, False),
        "word_span": (False, True, False, False, False, False),
        "zh_char_span": (False, True, False, False, False, False),
        "optimized_word_map": (True, False, True, True, True, True),
        "raw_subtitle": (True, False, True, True, True, True),
        "words": (True, False, False, False, False, False),
        "vad_silence_after_ms": (True, False, True, True, True, True),
        "is_sentence_end": (True, False, True, True, True, True),
        "projection_status": (True, False, True, True, True, True),
        "projection": (False, True, False, False, False, False),
        "source_origin": (False, True, False, False, False, False),
        "display_cue_ids": (True, False, True, True, True, True),
        "timing_clock": (False, False, True, True, True, True),
        "timing_state": (False, False, True, True, True, True),
        "vad_boundary_policy": (False, False, True, True, True, True),
        "source_text(optimized)": (True, True, True, True, True, True),
        "target_text(translated)": (True, True, True, True, True, True),
        "l1_timing(phase=dubbed/group)": (False, False, False, False, True, True),
    }
    for field, expected_values in expected.items():
        for column, expected_value in zip(base_columns, expected_values):
            assert matrix[field][column] is expected_value, (field, column)


@pytest.mark.parametrize("pause_aware", [False, True])
def test_joint_l3_default_optimize_to_l1_l2_global_qp_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pause_aware: bool
) -> None:
    payload, _v2_path, calls, handoff_path, handoff_data, segments = (
        _prepare_joint_inputs(tmp_path, monkeypatch)
    )

    # 1) Real L3 default-optimize output is schema v2 with 3 utterances / 4 cues.
    assert payload["schema_version"] == 2
    assert payload["timing_clock"] == "source_audio"
    assert payload["timing_state"] == "untrimmed_source_audio"
    assert [u["utterance_id"] for u in payload["utterances"]] == [
        "u_0001",
        "u_0002",
        "u_0003",
    ]
    assert [
        (u["start_time"], u["end_time"]) for u in payload["utterances"]
    ] == UTTERANCE_INTERVALS
    assert [c["cue_id"] for c in payload["display_cues"]] == [
        "c_0001",
        "c_0002",
        "c_0003",
        "c_0004",
    ]
    assert [
        (c["start_time"], c["end_time"]) for c in payload["display_cues"]
    ] == CUE_INTERVALS
    assert payload["utterances"][0]["display_cue_ids"] == ["c_0001", "c_0002"]
    assert payload["utterances"][0]["vad_silence_after_ms"] == 480
    assert payload["utterances"][1]["vad_silence_after_ms"] == 400
    assert payload["utterances"][2]["vad_silence_after_ms"] == 0
    assert payload["utterances"][0]["optimized_word_map"][3] == [3, 5]
    assert payload["utterances"][0]["optimized_word_map"][6] == [7, 8]
    assert (calls["optimizer"], calls["translator"], calls["projector"]) == (
        1,
        1,
        2,
    )

    # 2) Real process handoff exports the flat v1 utterance track, not 4 display cues,
    #    now enriched with optional utterance-level provenance keys on all rows.
    assert Path(handoff_path).name.endswith("_utterances_dub_input.json")
    assert list(handoff_data.keys()) == ["1", "2", "3"]
    assert "schema_version" not in handoff_data
    assert "utterances" not in handoff_data and "display_cues" not in handoff_data
    provenance_keys = {
        "utterance_id",
        "display_cue_ids",
        "raw_subtitle",
        "vad_silence_after_ms",
        "is_sentence_end",
        "projection_status",
        "optimized_word_map",
        "timing_clock",
        "timing_state",
        "vad_boundary_policy",
    }
    assert sorted(provenance_keys) == [
        "display_cue_ids",
        "is_sentence_end",
        "optimized_word_map",
        "projection_status",
        "raw_subtitle",
        "timing_clock",
        "timing_state",
        "utterance_id",
        "vad_boundary_policy",
        "vad_silence_after_ms",
    ]
    baseline_flat = ASRData(
        ASRData.utterances_from_json(payload), schema_version=1
    ).to_json()
    expected_provenances = [
        _expected_provenance(payload, index) for index in range(3)
    ]
    for index in range(3):
        key = str(index + 1)
        row = handoff_data[key]
        base_row = baseline_flat[key]
        assert sorted(row) == sorted(set(base_row) | provenance_keys)
        for legacy_key, legacy_value in base_row.items():
            assert row[legacy_key] == legacy_value
        assert {k: row[k] for k in provenance_keys} == expected_provenances[index]
    assert [
        set(handoff_data[str(i)]) for i in (1, 2, 3)
    ] == [set(baseline_flat[str(i)]) | provenance_keys for i in (1, 2, 3)]
    assert sorted(handoff_data["1"]) == [
        "display_cue_ids",
        "end_time",
        "is_sentence_end",
        "optimized_word_map",
        "original_subtitle",
        "projection_status",
        "raw_subtitle",
        "start_time",
        "timing_clock",
        "timing_state",
        "translated_subtitle",
        "utterance_id",
        "vad_boundary_policy",
        "vad_silence_after_ms",
    ]
    for key in ("2", "3"):
        assert sorted(handoff_data[key]) == sorted(handoff_data["1"])
    assert [
        (handoff_data[str(i)]["start_time"], handoff_data[str(i)]["end_time"])
        for i in (1, 2, 3)
    ] == UTTERANCE_INTERVALS
    assert handoff_data["1"]["original_subtitle"] == OPT_EN_1
    assert handoff_data["1"]["translated_subtitle"] == ZH_1
    assert handoff_data["1"]["raw_subtitle"] == RAW_EN_1
    assert handoff_data["2"]["original_subtitle"] == RAW_EN_2
    assert handoff_data["2"]["translated_subtitle"] == ZH_2
    assert handoff_data["2"]["raw_subtitle"] == RAW_EN_2
    assert handoff_data["3"]["original_subtitle"] == EN_3
    assert handoff_data["3"]["translated_subtitle"] == ZH_3
    assert handoff_data["3"]["raw_subtitle"] == EN_3
    assert [handoff_data[str(i)]["utterance_id"] for i in (1, 2, 3)] == [
        "u_0001",
        "u_0002",
        "u_0003",
    ]
    assert [handoff_data[str(i)]["display_cue_ids"] for i in (1, 2, 3)] == [
        ["c_0001", "c_0002"],
        ["c_0003"],
        ["c_0004"],
    ]
    assert [handoff_data[str(i)]["vad_silence_after_ms"] for i in (1, 2, 3)] == [
        480,
        400,
        0,
    ]
    assert [handoff_data[str(i)]["is_sentence_end"] for i in (1, 2, 3)] == [
        True,
        True,
        True,
    ]
    assert [handoff_data[str(i)]["projection_status"] for i in (1, 2, 3)] == [
        "aligned_slice",
        "fallback_wrap",
        "passthrough",
    ]
    assert [
        handoff_data[str(i)]["timing_clock"] for i in (1, 2, 3)
    ] == ["source_audio"] * 3
    assert [
        handoff_data[str(i)]["timing_state"] for i in (1, 2, 3)
    ] == ["untrimmed_source_audio"] * 3
    assert [
        handoff_data[str(i)]["vad_boundary_policy"] for i in (1, 2, 3)
    ] == [payload["vad_boundary_policy"]] * 3

    # 3) Existing core/dubbing parser consumes all 3 utterances with intact text/timing,
    #    and attaches provenance to DubbingSegment; legacy ASRData still reloads the file.
    assert len(segments) == 3
    assert [(s.index, s.start_ms, s.end_ms) for s in segments] == [
        (1, 0, 4840),
        (2, 5320, 10160),
        (3, 10560, 10880),
    ]
    assert [s.text for s in segments] == [ZH_1, ZH_2, ZH_3]
    assert [s.source_text for s in segments] == [OPT_EN_1, RAW_EN_2, EN_3]
    assert all(s.start_ms != 2200 and s.end_ms != 2200 for s in segments)
    for segment, expected in zip(segments, expected_provenances):
        assert segment.provenance == expected
    reloaded_from_json = ASRData.from_json(handoff_data)
    assert len(reloaded_from_json.segments) == 3
    assert [s.text for s in reloaded_from_json.segments] == [
        OPT_EN_1,
        RAW_EN_2,
        EN_3,
    ]
    assert [s.translated_text for s in reloaded_from_json.segments] == [
        ZH_1,
        ZH_2,
        ZH_3,
    ]
    assert [
        (s.start_time, s.end_time) for s in reloaded_from_json.segments
    ] == UTTERANCE_INTERVALS
    reloaded_from_file = ASRData.from_subtitle_file(handoff_path)
    assert len(reloaded_from_file.segments) == 3
    assert [s.text for s in reloaded_from_file.segments] == [
        OPT_EN_1,
        RAW_EN_2,
        EN_3,
    ]
    assert [s.translated_text for s in reloaded_from_file.segments] == [
        ZH_1,
        ZH_2,
        ZH_3,
    ]

    # 4) Run the real L1+L2 DubbingPipeline with global_qp and a fake TTS boundary.
    source_wav = _source_audio_path(tmp_path)
    synthesizer = _OfflineToneSynthesizer()
    tag = "pause_aware" if pause_aware else "default_off"
    out_wav = tmp_path / f"dub_{tag}.wav"
    result, report, config = _run_dubbing_pipeline(
        handoff_path,
        out_wav,
        tmp_path / f"work_{tag}",
        synthesizer,
        pause_aware=pause_aware,
        source_wav=source_wav,
        monkeypatch=monkeypatch,
    )

    assert result.audio_path == out_wav and out_wav.exists()
    assert result.subtitle_path == out_wav.with_suffix(".srt")
    assert out_wav.with_suffix(".dubbing.json").exists()
    assert report["scheduler"] == "global_qp"
    assert report["group_count"] == 3
    assert len(report["groups"]) == 3
    assert [g["segment_indices"] for g in report["groups"]] == [[1], [2], [3]]
    assert len(report["segments"]) == 3

    # L1 TTS received 3 utterance texts, never split display cues.
    assert len(synthesizer.requests) == 3
    assert sorted(r["text"] for r in synthesizer.requests) == sorted(
        [ZH_1, ZH_2, ZH_3]
    )
    assert all(r["speed"] is not None for r in synthesizer.requests)
    assert all(
        r["text"] not in {ZH_A, ZH_B} for r in synthesizer.requests
    )

    # global_qp Pass A / Pass B really ran and converged with no warnings.
    qp = report["global_qp_stats"]
    assert qp["enabled"] is True
    assert qp["soft_max_rate"] is None or qp["soft_max_rate"] >= 1.0
    assert qp["hard_max_rate"] == config.max_speed
    for pass_name in ("pass_a", "pass_b"):
        pass_stats = qp[pass_name]
        assert pass_stats["feasible"] is True
        assert pass_stats["converged"] is True
        assert pass_stats["termination_reason"] == "converged"
        assert pass_stats["solve_attempts"] == 1
        assert pass_stats["iterations"] > 0
        assert pass_stats["max_constraint_violation_ms"] <= 0.0
    assert qp["native_resynthesis"]["enabled"] is True
    assert qp["actual_uncached_http_requests"] == 3
    assert qp["second_pass_tts_requests"] == 0
    assert qp["total_tts_requests"] == 3
    assert report["warnings"] == []
    assert report["pilot_calibration_stats"]["enabled"] is False

    # L2 grouping/merging on this fixture: 3 groups, exact 1:1 with 3 utterances,
    # including ordered provenance IDs per group; provenance never enters tts_text.
    groups_by_id = {g["group_id"]: g for g in report["groups"]}
    assert groups_by_id[1]["tts_text"] == ZH_1
    assert groups_by_id[2]["tts_text"] == ZH_2
    assert groups_by_id[3]["tts_text"] == ZH_3
    assert [g["utterance_ids"] for g in report["groups"]] == [
        ["u_0001"],
        ["u_0002"],
        ["u_0003"],
    ]
    assert [g["display_cue_ids"] for g in report["groups"]] == [
        ["c_0001", "c_0002"],
        ["c_0003"],
        ["c_0004"],
    ]
    for group in report["groups"]:
        for marker in (
            "u_0001",
            "u_0002",
            "u_0003",
            "c_0001",
            "c_0002",
            "c_0003",
            "c_0004",
            "source_audio",
            "untrimmed_source_audio",
            "timing_clock",
            "projection_status",
            "optimized_word_map",
        ):
            assert marker not in group["tts_text"]
    assert [
        (g["source_start_ms"], g["source_end_ms"]) for g in report["groups"]
    ] == UTTERANCE_INTERVALS
    for group in report["groups"]:
        assert group["coverage_fill_rate"] == 1.0
        assert (
            group["initial_trimmed_duration_ms"] / group["fitted_duration_ms"]
            <= config.max_speed + 1e-9
        )
        assert group["fitted_duration_ms"] <= group["trimmed_duration_ms"]
    assert any(g["speed_method"] == "atempo" for g in report["groups"])
    assert [
        (g["actual_start_ms"], g["actual_end_ms"]) for g in report["groups"]
    ] == [(0, 4845), (5279, 10163), (10525, 10840)]
    assert [g["speed_method"] for g in report["groups"]] == [
        "atempo",
        "atempo",
        "atempo",
    ]
    assert all(
        left["actual_end_ms"] <= right["actual_start_ms"]
        for left, right in zip(report["groups"], report["groups"][1:])
    )

    # L2 display cues are rebuilt from target WordBoundary/segments: 6 cues, not L3's 4.
    assert report["display_cue_count"] == 6
    assert report["display_timing_sources"]["word_boundary"] == 5
    assert report["display_timing_sources"]["group_exact"] == 1

    # Report preserves optimized source, target text, L1 timing metadata, and
    # per-segment utterance-level provenance passed from the handoff/parser.
    for index, segment in enumerate(report["segments"], 1):
        assert (segment["index"], segment["group_id"]) == (index, index)
        assert (
            segment["start_ms"],
            segment["end_ms"],
        ) == UTTERANCE_INTERVALS[index - 1]
        assert segment["text"] == [ZH_1, ZH_2, ZH_3][index - 1]
        assert segment["source_text"] == [OPT_EN_1, RAW_EN_2, EN_3][index - 1]
        assert segment["boundary_source"] == "group_exact"
        assert segment["dubbed_end_ms"] > segment["dubbed_start_ms"] >= 0
        assert segment["provenance"] == expected_provenances[index - 1]
        assert result.segments[index - 1].provenance == expected_provenances[index - 1]
    assert report["segments"][0]["source_text"] == OPT_EN_1
    assert report["segments"][0]["source_text"] != RAW_EN_1
    assert result.segments[0].group_id == 1
    assert result.segments[0].source_text == OPT_EN_1
    assert result.segments[0].text == ZH_1

    # Pause-aware source VAD path (real ffmpeg decode + energy VAD) if enabled.
    if pause_aware:
        stats = report["pause_aware_stats"]
        assert stats["enabled"] is True
        assert stats["method"] == "energy_vad"
        assert stats["frame_ms"] == 32.0
        assert stats["source_media"] == str(source_wav)
        assert stats["segments_total"] == 3
        assert stats["segments_trimmed_start"] == 0
        assert stats["segments_trimmed_end"] == 0
        assert stats["adaptive_pause_gap_ms"] == 350
        assert stats["silence_barrier_breaks"] == 0
        assert stats["refine_stats"]["method"] == "energy_vad"
    else:
        assert "pause_aware_stats" not in report

    # Field preservation/loss matrix up to the L1 report.
    matrix = _field_presence_matrix(payload, handoff_data, segments, report)
    _assert_base_field_matrix(matrix)


def test_joint_sync_bilingual_retains_l3_v2_and_target_only_projects_l3_cues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload, v2_path, _calls, handoff_path, handoff_data, segments = (
        _prepare_joint_inputs(tmp_path, monkeypatch)
    )
    source_wav = _source_audio_path(tmp_path)
    synthesizer = _OfflineToneSynthesizer()
    out_wav = tmp_path / "dub_full.wav"
    _result, report, _config = _run_dubbing_pipeline(
        handoff_path,
        out_wav,
        tmp_path / "work_full",
        synthesizer,
        pause_aware=True,
        source_wav=source_wav,
        monkeypatch=monkeypatch,
    )
    report_path = out_wav.with_suffix(".dubbing.json")
    direct_srt = out_wav.with_suffix(".srt")
    assert direct_srt.exists()
    assert report["display_cue_count"] == 6

    # Bilingual layouts keep L3 v2 display cues on the source clock (only trailing
    # Chinese ，/。 is stripped from display cue text by legacy remove_punctuation).
    synced_bilingual: dict[str, dict[str, Any]] = {}
    for layout in ("target-above", "source-above", "source-only"):
        synced = process_cmd._sync_subtitle_to_dubbing_plan(
            str(v2_path),
            report_path,
            tmp_path / f"synced_{layout}.srt",
            {"synthesize": {"layout": layout}},
            Namespace(layout=layout),
        )
        synced_path = Path(synced)
        assert synced_path == tmp_path / f"synced_{layout}.json"
        assert synced_path.exists()
        synced_payload = json.loads(synced_path.read_text(encoding="utf-8"))
        synced_bilingual[layout] = synced_payload
        assert synced_payload["schema_version"] == 2
        assert synced_payload["timing_clock"] == "source_audio"
        assert synced_payload["timing_state"] == "untrimmed_source_audio"
        assert "display_timing_clock" not in synced_payload
        assert "display_timing_state" not in synced_payload
        assert synced_payload["time_unit"] == "ms"
        assert synced_payload["vad_boundary_policy"] == payload["vad_boundary_policy"]
        assert synced_payload["projection_config"] == payload["projection_config"]
        assert synced_payload["utterances"] == payload["utterances"]
        assert [
            (c["cue_id"], c["utterance_id"], c["start_time"], c["end_time"])
            for c in synced_payload["display_cues"]
        ] == [
            ("c_0001", "u_0001", 0, 2200),
            ("c_0002", "u_0001", 2200, 4840),
            ("c_0003", "u_0002", 5320, 10160),
            ("c_0004", "u_0003", 10560, 10880),
        ]
        assert [
            (c["word_span"], c["zh_char_span"]) for c in synced_payload["display_cues"]
        ] == [
            ([0, 10], [0, 22]),
            ([10, 22], [22, 46]),
            ([0, 22], [0, 48]),
            ([0, 1], [0, 3]),
        ]
        assert [
            (c["projection"], c["source_origin"])
            for c in synced_payload["display_cues"]
        ] == [
            ("aligned_slice", "llm_bilingual_projector"),
            ("aligned_slice", "llm_bilingual_projector"),
            ("fallback_wrap", "fallback_wrap"),
            ("passthrough", "utterance_passthrough"),
        ]
        assert [
            c["original_subtitle"] for c in synced_payload["display_cues"]
        ] == [c["original_subtitle"] for c in payload["display_cues"]]
        expected_translated = [
            re.sub(r"[，。]+$", "", c["translated_subtitle"])
            for c in payload["display_cues"]
        ]
        assert [
            c["translated_subtitle"] for c in synced_payload["display_cues"]
        ] == expected_translated
        assert expected_translated == [ZH_A[:-1], ZH_B[:-1], ZH_2[:-1], ZH_3]
        # Source-clock cue times remain; they are not projected to dubbed actual slots.
        assert synced_payload["display_cues"][2]["start_time"] != report["groups"][1][
            "actual_start_ms"
        ]
        assert synced_path != direct_srt

    all_bilingual_equal = all(
        synced_bilingual["target-above"] == synced_bilingual[layout]
        for layout in ("source-above", "source-only")
    )
    assert all_bilingual_equal

    # target-only layout keeps L3's semantic display cues and projects them onto
    # the dubbed schedule; it must not fall back to L2's rebuilt direct SRT.
    target_only_out = tmp_path / "synced_target_only.srt"
    synced_target_only = process_cmd._sync_subtitle_to_dubbing_plan(
        str(v2_path),
        report_path,
        target_only_out,
        {"synthesize": {"layout": "target-only"}},
        Namespace(layout="target-only"),
    )
    assert synced_target_only == str(target_only_out.with_suffix(".json"))
    assert synced_target_only != str(direct_srt)
    assert not target_only_out.exists()
    synced_target_only_path = Path(synced_target_only)
    assert synced_target_only_path.exists()
    target_payload = json.loads(synced_target_only_path.read_text(encoding="utf-8"))
    assert target_payload["schema_version"] == 2
    assert target_payload["timing_clock"] == "source_audio"
    assert target_payload["timing_state"] == "untrimmed_source_audio"
    assert target_payload["display_timing_clock"] == "dubbed_audio"
    assert target_payload["display_timing_state"] == "projected_to_dubbed_timeline"
    assert target_payload["time_unit"] == "ms"
    assert target_payload["vad_boundary_policy"] == payload["vad_boundary_policy"]
    assert target_payload["projection_config"] == payload["projection_config"]
    # Utterances remain on the source clock, untouched by dubbing projection.
    assert target_payload["utterances"] == payload["utterances"]
    # All four L3 display cues survive with their semantic identity/spans/projection.
    assert [
        (c["cue_id"], c["utterance_id"]) for c in target_payload["display_cues"]
    ] == [
        ("c_0001", "u_0001"),
        ("c_0002", "u_0001"),
        ("c_0003", "u_0002"),
        ("c_0004", "u_0003"),
    ]
    assert [
        (c["word_span"], c["zh_char_span"]) for c in target_payload["display_cues"]
    ] == [
        ([0, 10], [0, 22]),
        ([10, 22], [22, 46]),
        ([0, 22], [0, 48]),
        ([0, 1], [0, 3]),
    ]
    assert [
        (c["projection"], c["source_origin"])
        for c in target_payload["display_cues"]
    ] == [
        ("aligned_slice", "llm_bilingual_projector"),
        ("aligned_slice", "llm_bilingual_projector"),
        ("fallback_wrap", "fallback_wrap"),
        ("passthrough", "utterance_passthrough"),
    ]
    assert [
        c["original_subtitle"] for c in target_payload["display_cues"]
    ] == [c["original_subtitle"] for c in payload["display_cues"]]
    target_expected_translated = [
        re.sub(r"[，。]+$", "", c["translated_subtitle"])
        for c in payload["display_cues"]
    ]
    assert [
        c["translated_subtitle"] for c in target_payload["display_cues"]
    ] == target_expected_translated
    # Cue times are projected proportionally onto the dubbed slots; monotonic,
    # non-overlapping, and bounded by the pipeline's actual dubbed schedule.
    target_cue_times = [
        (c["start_time"], c["end_time"]) for c in target_payload["display_cues"]
    ]
    assert target_cue_times == [
        (0, 2202),
        (2202, 4845),
        (5279, 10163),
        (10525, 10840),
    ]
    assert target_cue_times[0][0] == report["segments"][0]["dubbed_start_ms"]
    assert target_cue_times[-1][1] == report["segments"][-1]["dubbed_end_ms"]
    assert all(end > start >= 0 for start, end in target_cue_times)
    assert all(
        left[1] <= right[0]
        for left, right in zip(target_cue_times, target_cue_times[1:])
    )
    # Exactly the two display-clock metadata keys are added relative to bilingual synced v2.
    bilingual_keys = set(synced_bilingual["target-above"])
    assert set(target_payload) == bilingual_keys | {
        "display_timing_clock",
        "display_timing_state",
    }
    # L2's direct SRT still exists (for legacy inputs) but is not used for v2 target-only.
    direct_text = direct_srt.read_text(encoding="utf-8")
    srt_blocks = [block for block in direct_text.strip().split("\n\n") if block.strip()]
    assert len(srt_blocks) == report["display_cue_count"] == 6
    assert len(payload["display_cues"]) == 4

    # Legacy monolingual SRT input (non-v2) still uses the post-WordBoundary
    # direct_srt path, including under a non-target-only layout (has_second False).
    monolingual_srt = tmp_path / "monolingual_target.srt"
    _write_srt(
        [
            (c["translated_subtitle"], c["start_time"], c["end_time"])
            for c in payload["display_cues"]
        ],
        monolingual_srt,
    )
    synced_monolingual = process_cmd._sync_subtitle_to_dubbing_plan(
        str(monolingual_srt),
        report_path,
        tmp_path / "synced_monolingual.srt",
        {"synthesize": {"layout": "target-above"}},
        Namespace(layout="target-above"),
    )
    assert synced_monolingual == str(direct_srt)

    # Same legacy monolingual SRT under target-only also keeps the direct SRT branch.
    synced_monolingual_target_only = process_cmd._sync_subtitle_to_dubbing_plan(
        str(monolingual_srt),
        report_path,
        tmp_path / "synced_monolingual_target_only.srt",
        {"synthesize": {"layout": "target-only"}},
        Namespace(layout="target-only"),
    )
    assert synced_monolingual_target_only == str(direct_srt)

    # Legacy schema v1 JSON target-only also keeps the direct SRT branch.
    legacy_v1_path = tmp_path / "legacy_v1.json"
    legacy_v1_path.write_text(
        json.dumps(
            {
                str(i + 1): {
                    "start_time": cue["start_time"],
                    "end_time": cue["end_time"],
                    "original_subtitle": cue["original_subtitle"],
                    "translated_subtitle": cue["translated_subtitle"],
                }
                for i, cue in enumerate(payload["display_cues"])
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    legacy_v1_out = tmp_path / "synced_legacy_v1.srt"
    assert (
        process_cmd._sync_subtitle_to_dubbing_plan(
            str(legacy_v1_path),
            report_path,
            legacy_v1_out,
            {"synthesize": {"layout": "target-only"}},
            Namespace(layout="target-only"),
        )
        == str(direct_srt)
    )
    assert not legacy_v1_out.with_suffix(".json").exists()

    # v2 with no translations under target-above still keeps L3's 4 v2 cues,
    # projects them to dubbed timing, and records display timing metadata;
    # the existing direct SRT is bypassed because the input is schema v2.
    no_translation_payload = copy.deepcopy(payload)
    for utterance in no_translation_payload["utterances"]:
        utterance["translated_subtitle"] = ""
    for cue in no_translation_payload["display_cues"]:
        cue["translated_subtitle"] = ""
    no_translation_v2_path = tmp_path / "v2_no_translation.json"
    no_translation_v2_path.write_text(
        json.dumps(no_translation_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    no_translation_v2_out = tmp_path / "synced_v2_no_translation.srt"
    synced_no_translation = process_cmd._sync_subtitle_to_dubbing_plan(
        str(no_translation_v2_path),
        report_path,
        no_translation_v2_out,
        {"synthesize": {"layout": "target-above"}},
        Namespace(layout="target-above"),
    )
    assert synced_no_translation == str(no_translation_v2_out.with_suffix(".json"))
    assert synced_no_translation != str(direct_srt)
    no_translation_synced = json.loads(
        Path(synced_no_translation).read_text(encoding="utf-8")
    )
    assert no_translation_synced["schema_version"] == 2
    assert no_translation_synced["timing_clock"] == "source_audio"
    assert no_translation_synced["timing_state"] == "untrimmed_source_audio"
    assert no_translation_synced["display_timing_clock"] == "dubbed_audio"
    assert (
        no_translation_synced["display_timing_state"]
        == "projected_to_dubbed_timeline"
    )
    assert no_translation_synced["utterances"] == no_translation_payload["utterances"]
    assert [
        c["cue_id"] for c in no_translation_synced["display_cues"]
    ] == ["c_0001", "c_0002", "c_0003", "c_0004"]
    assert [
        (c["start_time"], c["end_time"])
        for c in no_translation_synced["display_cues"]
    ] == target_cue_times
    assert [
        (
            c["word_span"],
            c["zh_char_span"],
            c["projection"],
            c["source_origin"],
            c["original_subtitle"],
            c["translated_subtitle"],
        )
        for c in no_translation_synced["display_cues"]
    ] == [
        (
            c["word_span"],
            c["zh_char_span"],
            c["projection"],
            c["source_origin"],
            c["original_subtitle"],
            "",
        )
        for c in payload["display_cues"]
    ]

    # Report-only fallback (no sibling direct SRT) for v2 target-only now keeps
    # L3's 4 cues and records display timing metadata alongside source-timed
    # utterances, so no unlabeled clock mismatch remains.
    report_only_dir = tmp_path / "report_only"
    report_only_dir.mkdir()
    report_only_copy = report_only_dir / "dub_only.dubbing.json"
    report_only_copy.write_bytes(report_path.read_bytes())
    assert not (report_only_dir / "dub_only.srt").exists()
    report_only_out = tmp_path / "synced_report_only.srt"
    synced_report_only = process_cmd._sync_subtitle_to_dubbing_plan(
        str(v2_path),
        report_only_copy,
        report_only_out,
        {"synthesize": {"layout": "target-only"}},
        Namespace(layout="target-only"),
    )
    assert synced_report_only == str(report_only_out.with_suffix(".json"))
    assert synced_report_only != str(direct_srt)
    report_only_payload = json.loads(
        Path(synced_report_only).read_text(encoding="utf-8")
    )
    assert report_only_payload["schema_version"] == 2
    assert report_only_payload["timing_clock"] == "source_audio"
    assert report_only_payload["timing_state"] == "untrimmed_source_audio"
    assert report_only_payload["display_timing_clock"] == "dubbed_audio"
    assert (
        report_only_payload["display_timing_state"]
        == "projected_to_dubbed_timeline"
    )
    assert report_only_payload["utterances"] == payload["utterances"]
    assert [
        c["cue_id"] for c in report_only_payload["display_cues"]
    ] == ["c_0001", "c_0002", "c_0003", "c_0004"]
    assert [
        (c["start_time"], c["end_time"])
        for c in report_only_payload["display_cues"]
    ] == target_cue_times
    assert [
        (
            c["word_span"],
            c["zh_char_span"],
            c["projection"],
            c["source_origin"],
            c["original_subtitle"],
            c["translated_subtitle"],
        )
        for c in report_only_payload["display_cues"]
    ] == [
        (
            c["word_span"],
            c["zh_char_span"],
            c["projection"],
            c["source_origin"],
            c["original_subtitle"],
            c["translated_subtitle"],
        )
        for c in target_payload["display_cues"]
    ]

    # L3 original file remains untouched by sync calls.
    assert json.loads(v2_path.read_text(encoding="utf-8")) == payload

    # Synced bilingual v2 keeps v2 structured fields; target-only direct SRT does not.
    matrix = _field_presence_matrix(
        payload,
        handoff_data,
        segments,
        report,
        synced_bilingual=synced_bilingual["target-above"],
    )
    _assert_base_field_matrix(matrix)
    expected_synced_columns = {
        "utterance_id": (True, True),
        "cue_id": (False, True),
        "word_span": (False, True),
        "zh_char_span": (False, True),
        "optimized_word_map": (True, False),
        "raw_subtitle": (True, False),
        "words": (True, False),
        "vad_silence_after_ms": (True, False),
        "is_sentence_end": (True, False),
        "projection_status": (True, False),
        "projection": (False, True),
        "source_origin": (False, True),
        "display_cue_ids": (True, False),
        "timing_clock": (False, False),
        "timing_state": (False, False),
        "vad_boundary_policy": (False, False),
        "source_text(optimized)": (True, True),
        "target_text(translated)": (True, True),
        "l1_timing(phase=dubbed/group)": (False, False),
    }
    for field, (utt_value, cue_value) in expected_synced_columns.items():
        assert matrix[field]["synced_bilingual_v2_utterance"] is utt_value, field
        assert matrix[field]["synced_bilingual_v2_cue"] is cue_value, field


def test_joint_merge_two_utterances_share_group_with_union_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real chain merge case: 2 short utterances -> 1 L2 group, union provenance."""
    _block_python_network(monkeypatch)
    payload = _merge_fixture_payload()
    v2_path = tmp_path / "merge_v2.json"
    v2_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    handoff_dir = tmp_path / "merge_handoff"
    handoff_dir.mkdir(parents=True, exist_ok=True)
    handoff_path = process_cmd._prepare_dubbing_subtitle_input(
        str(v2_path), handoff_dir
    )
    handoff_data = json.loads(Path(handoff_path).read_text(encoding="utf-8"))
    expected_provenances = [
        _expected_provenance(payload, index) for index in range(2)
    ]
    provenance_keys = set(expected_provenances[0])
    assert list(handoff_data.keys()) == ["1", "2"]
    for index in range(2):
        row = handoff_data[str(index + 1)]
        assert {k: row[k] for k in provenance_keys} == expected_provenances[index]
        assert row["raw_subtitle"] == payload["utterances"][index]["raw_subtitle"]
        assert row["utterance_id"] == payload["utterances"][index]["utterance_id"]
        assert (
            row["display_cue_ids"]
            == payload["utterances"][index]["display_cue_ids"]
        )

    segments = load_dubbing_segments(handoff_path, text_track="target")
    assert len(segments) == 2
    assert [(s.start_ms, s.end_ms) for s in segments] == [
        (0, 1100),
        (1200, 2300),
    ]
    for segment, expected in zip(segments, expected_provenances):
        assert segment.provenance == expected

    synthesizer = _OfflineToneSynthesizer()
    out_wav = tmp_path / "merge_dub.wav"
    result, report, _config = _run_dubbing_pipeline(
        handoff_path,
        out_wav,
        tmp_path / "merge_work",
        synthesizer,
        pause_aware=False,
        source_wav=tmp_path / "unused_source.wav",
        monkeypatch=monkeypatch,
    )
    assert report["scheduler"] == "global_qp"
    assert report["group_count"] == 1
    assert len(report["groups"]) == 1
    group = report["groups"][0]
    assert group["segment_indices"] == [1, 2]
    assert group["utterance_ids"] == ["u_m1", "u_m2"]
    assert group["display_cue_ids"] == ["c_m1", "c_shared", "c_m2"]
    assert group["tts_text"] == "而且先讨论前半句，以及后半句的区别。"
    for marker in (
        "u_m1",
        "u_m2",
        "c_m1",
        "c_shared",
        "c_m2",
        "source_audio",
        "untrimmed_source_audio",
        "timing_clock",
        "projection_status",
        "optimized_word_map",
    ):
        assert marker not in group["tts_text"]
    assert [s["group_id"] for s in report["segments"]] == [1, 1]
    for index, segment in enumerate(report["segments"]):
        assert segment["provenance"] == expected_provenances[index]
        assert result.segments[index].provenance == expected_provenances[index]
    assert len(synthesizer.requests) == 1
    assert synthesizer.requests[0]["text"] == group["tts_text"]
    qp = report["global_qp_stats"]
    for pass_name in ("pass_a", "pass_b"):
        assert qp[pass_name]["feasible"] is True
        assert qp[pass_name]["converged"] is True
        assert qp[pass_name]["termination_reason"] == "converged"
    assert report["warnings"] == []
    assert report["display_cue_count"] == 2

    # No L3 v2 display cue data leaked into central/internal fields; report keeps
    # utterance-level provenance per segment and deduplicated union IDs per group.
    matrix = _field_presence_matrix(payload, handoff_data, segments, report)
    _assert_base_field_matrix(matrix)
