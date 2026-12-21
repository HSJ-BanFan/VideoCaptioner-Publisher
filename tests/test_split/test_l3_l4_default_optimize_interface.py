"""Offline interface regressions for the default-optimize L3+L4 production path.

Only the network/model call layer (``_call_llm_api``) is replaced. The real CLI
parser, ``subtitle.run``, ``SubtitleOptimizer``, ``LLMTranslator``/``BaseTranslator``,
``project_utterances_to_display_cues``, JSON serialization, process handoff, and
``core/dubbing/subtitle_parser`` are exercised end to end.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import re
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from videocaptioner.cli import exit_codes as EXIT
from videocaptioner.cli.commands import process as process_cmd
from videocaptioner.cli.commands import synthesize as synthesize_cmd
from videocaptioner.cli.config import build_config
from videocaptioner.cli.main import _build_cli_overrides, build_parser, main
from videocaptioner.core.asr.asr_data import ASRData
from videocaptioner.core.dubbing.subtitle_parser import load_dubbing_segments
from videocaptioner.core.entities import SubtitleLayoutEnum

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

DEFAULT_OFF_RAW = "We open a sprite and fix dont pixle settings."
DEFAULT_OFF_OPT = "We open Aseprite and fix do not pixel settings."
DEFAULT_OFF_ZH = "我们打开Aseprite并修正像素设置。"

EXPECTED_RAW_1_WORDS = RAW_EN_1.split()
EXPECTED_RAW_2_WORDS = RAW_EN_2.split()


def _srt_ts(ms: int) -> str:
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, millis = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{millis:03d}"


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
    """Write a tiny word-level SRT + parakeet VAD sidecar + offline TOML config."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    u1_words = [(w, i * 220, (i + 1) * 220) for i, w in enumerate(EXPECTED_RAW_1_WORDS)]
    t = u1_words[-1][2] + 480
    u2_words = [
        (w, t + i * 220, t + (i + 1) * 220)
        for i, w in enumerate(EXPECTED_RAW_2_WORDS)
    ]
    t = u2_words[-1][2] + 400
    u3_words = [(EN_3, t, t + 320)]

    srt_path = tmp_path / "fixture.srt"
    _write_srt(u1_words + u2_words + u3_words, srt_path)

    sr = 16_000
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
                        [start * sr // 1000, end * sr // 1000] for start, end in speech_ms
                    ],
                }
            }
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


def _install_offline_model_layer(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace only the model/network call boundary; fail loudly on any unexpected call."""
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
        DEFAULT_OFF_OPT: DEFAULT_OFF_ZH,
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    calls = _install_offline_model_layer(monkeypatch)
    srt_path, cfg_path = _build_default_fixture(tmp_path)
    out_path = tmp_path / "default_optimize_v2.json"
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


def test_default_optimize_optin_cli_preserves_cross_stage_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload, _, calls = _run_default_optimize_cli(tmp_path, monkeypatch)

    # Real parser default + CLI opt-in => schema v2 with source-clock metadata.
    assert payload["schema_version"] == 2
    assert payload["timing_clock"] == "source_audio"
    assert payload["timing_state"] == "untrimmed_source_audio"
    assert payload["time_unit"] == "ms"
    assert payload["vad_boundary_policy"]["mode"] == "full_contiguous_silence"
    assert payload["vad_boundary_policy"]["source"] == "parakeet_report"
    assert payload["projection_config"]["render_style_name"] == "bilingual-clean"
    assert payload["projection_config"]["min_cue_duration_ms"] == 900

    # One real optimizer batch, one real LLM translator chunk, 2 projector probes
    # (aligned_slice candidate + conservative decline); short U3 stays passthrough.
    assert calls["optimizer"] == 1
    assert calls["translator"] == 1
    assert calls["projector"] == 2
    assert [set(item) for item in calls["projector_payloads"]] == [
        {"en", "zh", "duration_ms"},
        {"en", "zh", "duration_ms"},
    ]

    utterances = payload["utterances"]
    assert [u["utterance_id"] for u in utterances] == ["u_0001", "u_0002", "u_0003"]
    u1, u2, u3 = utterances

    # Source acoustic evidence + raw ASR text + optimizer corrections survive rebuild.
    assert u1["raw_subtitle"] == RAW_EN_1
    assert u1["original_subtitle"] == OPT_EN_1
    assert u1["translated_subtitle"] == ZH_1
    assert [w["text"] for w in u1["words"]] == EXPECTED_RAW_1_WORDS
    assert u1["words"][0] == {"text": "First", "start_time": 0, "end_time": 220}
    assert u1["words"][-1] == {
        "text": "screen.",
        "start_time": 4620,
        "end_time": 4840,
    }
    assert (u1["start_time"], u1["end_time"]) == (0, 4840)
    assert u1["is_sentence_end"] is True
    assert u1["vad_silence_after_ms"] == 480
    assert u1["projection_status"] == "aligned_slice"
    assert u1["display_cue_ids"] == ["c_0001", "c_0002"]

    # optimized_word_map covers all optimized tokens and records both mapping directions:
    # multi->one: "a" + "sprite" => "Aseprite"; one->many: "dont" => "do" + "not".
    opt_tokens = OPT_EN_1.split()
    opt_map = u1["optimized_word_map"]
    assert len(opt_tokens) == 22
    assert len(opt_map) == len(opt_tokens)
    idx_aseprite = opt_tokens.index("Aseprite")
    assert opt_map[idx_aseprite] == [3, 5]
    idx_do = opt_tokens.index("do")
    idx_not = opt_tokens.index("not")
    assert (idx_do, opt_map[idx_do]) == (6, [7, 8])
    assert (idx_not, opt_map[idx_not]) == (7, [7, 8])

    assert u2["raw_subtitle"] == RAW_EN_2
    assert u2["original_subtitle"] == RAW_EN_2
    assert u2["translated_subtitle"] == ZH_2
    assert (u2["start_time"], u2["end_time"]) == (5320, 10160)
    assert u2["vad_silence_after_ms"] == 400
    assert u2["projection_status"] == "fallback_wrap"
    assert u2["display_cue_ids"] == ["c_0003"]

    assert u3["raw_subtitle"] == EN_3
    assert u3["original_subtitle"] == EN_3
    assert u3["translated_subtitle"] == ZH_3
    assert (u3["start_time"], u3["end_time"]) == (10560, 10880)
    assert u3["vad_silence_after_ms"] == 0
    assert u3["projection_status"] == "passthrough"
    assert u3["display_cue_ids"] == ["c_0004"]

    # Two display cues under one utterance: word anchors + monotonic source timing.
    cues = payload["display_cues"]
    assert [(c["cue_id"], c["utterance_id"]) for c in cues] == [
        ("c_0001", "u_0001"),
        ("c_0002", "u_0001"),
        ("c_0003", "u_0002"),
        ("c_0004", "u_0003"),
    ]
    c1, c2 = cues[0], cues[1]
    assert c1["projection"] == c2["projection"] == "aligned_slice"
    assert c1["source_origin"] == c2["source_origin"] == "llm_bilingual_projector"
    assert c1["word_span"] == [0, 10]
    assert c2["word_span"] == [10, 22]
    assert c1["zh_char_span"] == [0, 22]
    assert c2["zh_char_span"] == [22, 46]
    assert [w["text"] for w in u1["words"][0:10]][-1] == "settings,"
    assert [w["text"] for w in u1["words"][10:22]][0] == "then"
    assert (c1["start_time"], c1["end_time"]) == (0, 2200)
    assert (c2["start_time"], c2["end_time"]) == (2200, 4840)
    assert c1["original_subtitle"] == EN_A
    assert c2["original_subtitle"] == EN_B
    assert c1["translated_subtitle"] == ZH_A
    assert c2["translated_subtitle"] == ZH_B

    # Final translation conservation (verbatim ZH, no rewrite/loss).
    assert c1["translated_subtitle"] + c2["translated_subtitle"] == u1["translated_subtitle"]
    assert cues[2]["translated_subtitle"] == u2["translated_subtitle"] == ZH_2
    assert cues[3]["translated_subtitle"] == u3["translated_subtitle"] == ZH_3
    assert u1["translated_subtitle"] == ZH_1

    # Conservative fallback_wrap: whole utterance, both tracks intact, exact bounds.
    assert cues[2]["projection"] == "fallback_wrap"
    assert cues[2]["source_origin"] == "fallback_wrap"
    assert cues[2]["original_subtitle"] == RAW_EN_2
    assert cues[2]["word_span"] == [0, 22]
    assert cues[2]["zh_char_span"] == [0, len(ZH_2)]
    assert (cues[2]["start_time"], cues[2]["end_time"]) == (5320, 10160)

    # Natural short utterance passthrough stays on source clock with exact text.
    assert cues[3]["projection"] == "passthrough"
    assert cues[3]["source_origin"] == "utterance_passthrough"
    assert cues[3]["original_subtitle"] == EN_3
    assert cues[3]["translated_subtitle"] == ZH_3
    assert cues[3]["word_span"] == [0, 1]
    assert cues[3]["zh_char_span"] == [0, len(ZH_3)]
    assert (cues[3]["start_time"], cues[3]["end_time"]) == (10560, 10880)

    # All display cues are monotonic, non-overlapping and inside utterance bounds.
    for prev, nxt in zip(cues, cues[1:]):
        assert prev["end_time"] <= nxt["start_time"]
    for cue in cues:
        parent = next(u for u in utterances if u["utterance_id"] == cue["utterance_id"])
        assert parent["start_time"] <= cue["start_time"] < cue["end_time"] <= parent["end_time"]


def test_process_handoff_exports_utterance_track_read_by_existing_dubbing_parser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload, v2_path, _ = _run_default_optimize_cli(tmp_path, monkeypatch)

    handoff_path = process_cmd._prepare_dubbing_subtitle_input(
        str(v2_path), tmp_path
    )
    assert handoff_path != str(v2_path)
    assert handoff_path.endswith("_utterances_dub_input.json")
    handoff = json.loads(Path(handoff_path).read_text(encoding="utf-8"))
    assert list(handoff.keys()) == ["1", "2", "3"]
    assert "schema_version" not in handoff

    # Legacy flat keys/values are unchanged; optional provenance is added per row.
    legacy_utterances = ASRData.utterances_from_json(payload)
    legacy_flat = ASRData(legacy_utterances, schema_version=1).to_json()
    for index in (1, 2, 3):
        row = handoff[str(index)]
        legacy_row = legacy_flat[str(index)]
        for key in (
            "start_time",
            "end_time",
            "original_subtitle",
            "translated_subtitle",
        ):
            assert row[key] == legacy_row[key]
    # Global v1 serialization itself must not gain provenance keys.
    assert "utterance_id" not in legacy_flat["1"]
    assert "raw_subtitle" not in legacy_flat["2"]
    assert "timing_clock" not in legacy_flat["1"]
    assert "optimized_word_map" not in legacy_flat["1"]

    # Flattened track is the semantic utterance track, not the 4 display cues.
    assert [handoff[str(i)]["start_time"] for i in (1, 2, 3)] == [0, 5320, 10560]
    assert [handoff[str(i)]["end_time"] for i in (1, 2, 3)] == [4840, 10160, 10880]
    assert handoff["1"]["original_subtitle"] == OPT_EN_1
    assert handoff["1"]["translated_subtitle"] == ZH_1

    expected_raw = [RAW_EN_1, RAW_EN_2, EN_3]
    for index, (item, expected_projection) in enumerate(
        zip(payload["utterances"], ("aligned_slice", "fallback_wrap", "passthrough")),
        1,
    ):
        row = handoff[str(index)]
        assert row["utterance_id"] == item["utterance_id"]
        assert row["display_cue_ids"] == item["display_cue_ids"]
        # raw_subtitle is always emitted for v2 provenance, even when raw == optimized.
        assert row["raw_subtitle"] == expected_raw[index - 1] == item["raw_subtitle"]
        assert row["vad_silence_after_ms"] == item["vad_silence_after_ms"]
        assert row["is_sentence_end"] is item["is_sentence_end"] is True
        assert row["projection_status"] == expected_projection
        assert row["optimized_word_map"] == item["optimized_word_map"]
        assert row["timing_clock"] == payload["timing_clock"] == "source_audio"
        assert row["timing_state"] == payload["timing_state"] == "untrimmed_source_audio"
        assert row["vad_boundary_policy"] == payload["vad_boundary_policy"]
    assert [handoff[str(i)]["utterance_id"] for i in (1, 2, 3)] == [
        "u_0001",
        "u_0002",
        "u_0003",
    ]
    assert handoff["1"]["display_cue_ids"] == ["c_0001", "c_0002"]
    assert handoff["2"]["display_cue_ids"] == ["c_0003"]
    assert handoff["3"]["display_cue_ids"] == ["c_0004"]
    assert [handoff[str(i)]["vad_silence_after_ms"] for i in (1, 2, 3)] == [
        480,
        400,
        0,
    ]
    assert handoff["1"]["optimized_word_map"][3] == [3, 5]
    assert handoff["1"]["optimized_word_map"][6] == [7, 8]

    # Existing core/dubbing/subtitle_parser.py must read it without changes.
    segments = load_dubbing_segments(handoff_path, text_track="target")
    assert len(segments) == len(payload["utterances"]) == 3
    assert [(s.index, s.start_ms, s.end_ms) for s in segments] == [
        (1, 0, 4840),
        (2, 5320, 10160),
        (3, 10560, 10880),
    ]
    assert [s.text for s in segments] == [ZH_1, ZH_2, ZH_3]
    assert [s.source_text for s in segments] == [OPT_EN_1, RAW_EN_2, EN_3]
    # Legacy ASRData v1 reload also ignores the extra provenance keys cleanly.
    legacy_reloaded = ASRData.from_subtitle_file(handoff_path)
    legacy_reloaded_direct = ASRData.from_json(handoff)
    assert legacy_reloaded.schema_version == 1
    assert len(legacy_reloaded.segments) == 3
    assert [
        (s.start_time, s.end_time, s.text, s.translated_text)
        for s in legacy_reloaded.segments
    ] == [
        (0, 4840, OPT_EN_1, ZH_1),
        (5320, 10160, RAW_EN_2, ZH_2),
        (10560, 10880, EN_3, ZH_3),
    ]
    assert [
        (s.start_time, s.end_time, s.text, s.translated_text)
        for s in legacy_reloaded_direct.segments
    ] == [
        (s.start_time, s.end_time, s.text, s.translated_text)
        for s in legacy_reloaded.segments
    ]
    # U1 has two display cues at 2200ms, but TTS receives one intact utterance 0..4840.
    assert segments[0].end_ms == 4840
    assert all(
        s.start_ms != 2200 and s.end_ms != 2200 for s in segments
    )


def test_prepare_dubbing_subtitle_input_handles_optional_or_missing_provenance(
    tmp_path: Path,
) -> None:
    v2_path = tmp_path / "minimal_v2.json"
    v2_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "utterances": [
                    {
                        "utterance_id": "u_0101",
                        "start_time": 0,
                        "end_time": 1200,
                        "original_subtitle": "Hello.",
                        "translated_subtitle": "你好。",
                        "raw_subtitle": "Hellu.",
                        "is_sentence_end": False,
                        "vad_silence_after_ms": None,
                        "projection_status": "passthrough",
                    },
                    {
                        "utterance_id": "u_0102",
                        "start_time": 1500,
                        "end_time": 2600,
                        "original_subtitle": "Same.",
                        "translated_subtitle": "相同。",
                        "raw_subtitle": "Same.",
                        "vad_silence_after_ms": 300,
                    },
                ],
                "display_cues": [
                    {
                        "cue_id": "c_0101",
                        "utterance_id": "u_0101",
                        "start_time": 0,
                        "end_time": 1200,
                        "original_subtitle": "Hello.",
                        "translated_subtitle": "你好。",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    handoff_path = process_cmd._prepare_dubbing_subtitle_input(
        str(v2_path), tmp_path / "handoff_optional"
    )
    handoff = json.loads(Path(handoff_path).read_text(encoding="utf-8"))
    assert list(handoff.keys()) == ["1", "2"]
    row1 = handoff["1"]
    assert row1["start_time"] == 0 and row1["end_time"] == 1200
    assert row1["original_subtitle"] == "Hello."
    assert row1["translated_subtitle"] == "你好。"
    assert row1["raw_subtitle"] == "Hellu."
    assert row1["utterance_id"] == "u_0101"
    assert row1["is_sentence_end"] is False
    assert row1["projection_status"] == "passthrough"
    # v2 null VAD is carried as null (L1 ignores it); missing optional keys are omitted.
    assert "vad_silence_after_ms" in row1 and row1["vad_silence_after_ms"] is None
    assert "display_cue_ids" not in row1
    assert "optimized_word_map" not in row1
    assert "timing_clock" not in row1
    assert "timing_state" not in row1
    assert "vad_boundary_policy" not in row1

    row2 = handoff["2"]
    assert row2["raw_subtitle"] == "Same."
    assert row2["vad_silence_after_ms"] == 300
    assert "is_sentence_end" not in row2
    assert "display_cue_ids" not in row2
    assert "optimized_word_map" not in row2

    # Legacy readers still parse optional-provenance handoff cleanly.
    segments = load_dubbing_segments(handoff_path, text_track="target")
    assert [(s.index, s.start_ms, s.end_ms) for s in segments] == [
        (1, 0, 1200),
        (2, 1500, 2600),
    ]
    legacy_reloaded = ASRData.from_subtitle_file(handoff_path)
    assert len(legacy_reloaded.segments) == 2
    assert [s.translated_text for s in legacy_reloaded.segments] == ["你好。", "相同。"]

    # SRT/ASS/v1 inputs pass through untouched and create no handoff artifact.
    passthrough_dir = tmp_path / "passthrough"
    passthrough_dir.mkdir()
    srt_path = passthrough_dir / "input.srt"
    ass_path = passthrough_dir / "input.ass"
    v1_path = passthrough_dir / "legacy_v1.json"
    srt_path.write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n", encoding="utf-8")
    ass_path.write_text("[Script Info]\n", encoding="utf-8")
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
    before = sorted(p.name for p in passthrough_dir.iterdir())
    for original in (srt_path, ass_path, v1_path):
        assert process_cmd._prepare_dubbing_subtitle_input(
            str(original), passthrough_dir
        ) == str(original)
    assert sorted(p.name for p in passthrough_dir.iterdir()) == before


def test_process_dub_wiring_routes_v2_output_through_utterance_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload, _, _ = _run_default_optimize_cli(tmp_path / "pipeline", monkeypatch)
    work = tmp_path / "process"
    work.mkdir()
    video = work / "clip.mp4"
    video.write_bytes(b"fake-video")

    seen: dict[str, Any] = {}

    def fake_transcribe(args: Namespace, config: dict) -> int:
        Path(args.output).write_text(
            "1\n00:00:00,000 --> 00:00:01,000\nHello.\n", encoding="utf-8"
        )
        return EXIT.SUCCESS

    def fake_subtitle(args: Namespace, config: dict) -> int:
        seen["subtitle_decouple"] = args.decouple_utterance_display
        seen["subtitle_display_split"] = args.display_split
        Path(args.output).write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        return EXIT.SUCCESS

    def fake_dub(args: Namespace, config: dict) -> int:
        seen["dub_subtitle"] = args.subtitle
        seen["dub_text_track"] = args.text_track
        return EXIT.SUCCESS

    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda *a, **k: True)
    monkeypatch.setattr("videocaptioner.cli.validators.validate_dubbing", lambda *a, **k: True)
    monkeypatch.setattr("videocaptioner.cli.commands.transcribe.run", fake_transcribe)
    monkeypatch.setattr("videocaptioner.cli.commands.subtitle.run", fake_subtitle)
    monkeypatch.setattr("videocaptioner.cli.commands.dub.run", fake_dub)

    args = build_parser().parse_args(
        [
            "process",
            str(video),
            "--dub",
            "--no-synthesize",
            "--decouple-utterance-display",
            "--translator",
            "llm",
            "--target-language",
            "zh-Hans",
            "--quiet",
        ]
    )
    config = build_config(_build_cli_overrides(args), tmp_path / "missing.toml")
    assert process_cmd.run(args, config) == EXIT.SUCCESS
    assert seen["subtitle_decouple"] is True
    assert seen["subtitle_display_split"] is False
    assert seen["dub_text_track"] == "target"
    assert seen["dub_subtitle"] != str(work / "clip_processed.json")
    assert Path(seen["dub_subtitle"]).name.endswith("_utterances_dub_input.json")
    assert Path(seen["dub_subtitle"]).exists()
    wired_handoff = json.loads(Path(seen["dub_subtitle"]).read_text(encoding="utf-8"))
    assert wired_handoff["1"]["utterance_id"] == "u_0001"
    assert wired_handoff["1"]["display_cue_ids"] == ["c_0001", "c_0002"]

    segments = load_dubbing_segments(seen["dub_subtitle"], text_track="target")
    assert len(segments) == 3
    assert segments[0].start_ms == 0 and segments[0].end_ms == 4840
    assert segments[0].text == ZH_1 and segments[0].source_text == OPT_EN_1


def test_v2_json_reload_roundtrip_and_synthesize_consumes_display_cues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload, v2_path, _ = _run_default_optimize_cli(tmp_path, monkeypatch)

    reloaded = ASRData.from_subtitle_file(str(v2_path))
    assert reloaded.schema_version == 2
    assert len(reloaded.segments) == 4
    assert reloaded.utterances is not None and len(reloaded.utterances) == 3
    assert reloaded.metadata["timing_clock"] == "source_audio"
    assert reloaded.metadata["timing_state"] == "untrimmed_source_audio"
    assert reloaded.metadata["vad_boundary_policy"] == payload["vad_boundary_policy"]
    assert reloaded.metadata["projection_config"] == payload["projection_config"]

    cue1, cue2 = reloaded.segments[0], reloaded.segments[1]
    assert (cue1.cue_id, cue1.utterance_id, cue2.utterance_id) == (
        "c_0001",
        "u_0001",
        "u_0001",
    )
    assert (cue1.start_time, cue1.end_time) == (0, 2200)
    assert (cue2.start_time, cue2.end_time) == (2200, 4840)
    assert cue1.word_span == (0, 10) and cue2.word_span == (10, 22)
    assert cue1.zh_char_span == (0, 22) and cue2.zh_char_span == (22, 46)
    assert cue1.projection == "aligned_slice"
    assert cue1.source_origin == "llm_bilingual_projector"
    assert cue1.words is not None
    assert [w.text for w in cue1.words] == EXPECTED_RAW_1_WORDS[:10]
    assert cue2.words is not None
    assert [w.text for w in cue2.words] == EXPECTED_RAW_1_WORDS[10:]

    u1 = reloaded.utterances[0]
    assert u1.utterance_id == "u_0001"
    assert u1.raw_text == RAW_EN_1
    assert u1.vad_silence_after_ms == 480
    assert u1.optimized_word_map is not None and len(u1.optimized_word_map) == 22
    assert u1.optimized_word_map[3] == (3, 5)
    assert u1.optimized_word_map[6] == (7, 8)
    assert u1.optimized_word_map[7] == (7, 8)
    assert [w.text for w in (u1.words or [])] == EXPECTED_RAW_1_WORDS

    # Save/reload roundtrip preserves every v2 interface field.
    roundtrip_path = tmp_path / "roundtrip.json"
    reloaded.save(str(roundtrip_path))
    roundtrip = json.loads(roundtrip_path.read_text(encoding="utf-8"))
    assert roundtrip["schema_version"] == 2
    assert roundtrip["utterances"] == payload["utterances"]
    assert roundtrip["display_cues"] == payload["display_cues"]
    assert roundtrip["vad_boundary_policy"] == payload["vad_boundary_policy"]
    assert roundtrip["projection_config"] == payload["projection_config"]

    # Render contract: ASS contains bilingual display cues only, never utterance duplicates.
    ass_text = reloaded.to_ass(layout=SubtitleLayoutEnum.ORIGINAL_ON_TOP)
    dialogue_lines = [ln for ln in ass_text.splitlines() if ln.startswith("Dialogue:")]
    assert len(dialogue_lines) == 8
    assert any("0:00:00.00,0:00:02.20" in ln and ZH_A in ln for ln in dialogue_lines)
    assert any("0:00:02.20,0:00:04.84" in ln and ZH_B in ln for ln in dialogue_lines)

    video = tmp_path / "video.mp4"
    video.write_bytes(b"fake-video")
    monkeypatch.setattr(synthesize_cmd, "validate_synthesize", lambda config: True)
    monkeypatch.setattr("videocaptioner.cli.validators.validate_video_input", lambda p: None)

    captured: dict[str, Any] = {}

    def fake_render(**kwargs: Any) -> None:
        captured["kwargs"] = kwargs

    monkeypatch.setattr(
        "videocaptioner.core.subtitle.ass_renderer.render_ass_video", fake_render
    )
    hard_args = Namespace(
        video=str(video),
        subtitle=str(v2_path),
        output=str(tmp_path / "hard_out.mp4"),
        quiet=True,
        verbose=False,
        style=None,
        style_override=None,
        render_mode=None,
        no_hwaccel=True,
        subtitle_mode=None,
        quality=None,
    )
    hard_cfg = {
        "synthesize": {
            "subtitle_mode": "hard",
            "quality": "high",
            "render_mode": "ass",
            "style": "bilingual-clean",
            "layout": "target-above",
        }
    }
    assert synthesize_cmd.run(hard_args, hard_cfg) == EXIT.SUCCESS
    rendered = captured["kwargs"]["asr_data"]
    assert rendered.schema_version == 2 and len(rendered.segments) == 4
    assert rendered.utterances is not None and len(rendered.utterances) == 3
    assert [
        (s.cue_id, s.utterance_id, s.start_time, s.end_time)
        for s in rendered.segments
    ] == [
        ("c_0001", "u_0001", 0, 2200),
        ("c_0002", "u_0001", 2200, 4840),
        ("c_0003", "u_0002", 5320, 10160),
        ("c_0004", "u_0003", 10560, 10880),
    ]
    assert [s.translated_text for s in rendered.segments] == [
        ZH_A,
        ZH_B,
        ZH_2,
        ZH_3,
    ]
    assert rendered.segments[0].word_span == (0, 10)

    # Soft subtitle path reloads v2 JSON and writes display cues to the temp SRT.
    soft_captured: dict[str, Any] = {}

    def fake_add_subtitles(**kwargs: Any) -> None:
        soft_captured.update(kwargs)
        soft_captured["srt_text"] = Path(kwargs["subtitle_file"]).read_text(
            encoding="utf-8"
        )

    monkeypatch.setattr(
        "videocaptioner.core.utils.video_utils.add_subtitles", fake_add_subtitles
    )
    soft_args = Namespace(
        video=str(video),
        subtitle=str(v2_path),
        output=str(tmp_path / "soft_out.mp4"),
        quiet=True,
        verbose=False,
        style=None,
        style_override=None,
        render_mode=None,
        no_hwaccel=True,
        subtitle_mode=None,
        quality=None,
    )
    soft_cfg = {
        "synthesize": {
            "subtitle_mode": "soft",
            "quality": "high",
            "render_mode": "ass",
            "style": "bilingual-clean",
            "layout": "target-above",
        }
    }
    assert synthesize_cmd.run(soft_args, soft_cfg) == EXIT.SUCCESS
    srt_text = soft_captured["srt_text"]
    assert srt_text.count(" --> ") == 4
    assert "00:00:00,000 --> 00:00:02,200" in srt_text
    assert "00:00:02,200 --> 00:00:04,840" in srt_text
    assert ZH_A in srt_text and EN_A in srt_text
    assert ZH_B in srt_text and EN_B in srt_text


def test_v2_reload_process_sync_preserves_source_clock_and_utterance_track(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload, v2_path, _ = _run_default_optimize_cli(tmp_path, monkeypatch)
    report = tmp_path / "dub.dubbing.json"
    report.write_text(
        json.dumps(
            {
                "display_cue_count": 3,
                "segments": [
                    {
                        "start_ms": 0,
                        "end_ms": 4840,
                        "dubbed_start_ms": 0,
                        "dubbed_end_ms": 3000,
                    },
                    {
                        "start_ms": 5320,
                        "end_ms": 10160,
                        "dubbed_start_ms": 5320,
                        "dubbed_end_ms": 8000,
                    },
                    {
                        "start_ms": 10560,
                        "end_ms": 10880,
                        "dubbed_start_ms": 10560,
                        "dubbed_end_ms": 10880,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    synced = process_cmd._sync_subtitle_to_dubbing_plan(
        str(v2_path),
        report,
        tmp_path / "synced.srt",
        {"synthesize": {"layout": "target-above"}},
        Namespace(layout="target-above"),
    )
    assert synced.endswith(".json")
    synced_payload = json.loads(Path(synced).read_text(encoding="utf-8"))
    assert synced_payload["schema_version"] == 2
    # Bilingual display keeps source timing even though TTS finished U1 at 3000ms.
    assert [
        (c["cue_id"], c["start_time"], c["end_time"])
        for c in synced_payload["display_cues"]
    ] == [
        ("c_0001", 0, 2200),
        ("c_0002", 2200, 4840),
        ("c_0003", 5320, 10160),
        ("c_0004", 10560, 10880),
    ]
    assert [
        (u["utterance_id"], u["start_time"], u["end_time"])
        for u in synced_payload["utterances"]
    ] == [
        ("u_0001", 0, 4840),
        ("u_0002", 5320, 10160),
        ("u_0003", 10560, 10880),
    ]
    assert synced_payload["utterances"][0]["raw_subtitle"] == RAW_EN_1
    assert synced_payload["utterances"][0]["optimized_word_map"] == payload["utterances"][0]["optimized_word_map"]
    assert synced_payload["utterances"][0]["vad_silence_after_ms"] == 480
    assert synced_payload["utterances"][0]["translated_subtitle"] == ZH_1


def test_cli_default_off_with_default_optimize_emits_legacy_v1_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_offline_model_layer(monkeypatch)
    srt_path = tmp_path / "legacy_in.srt"
    _write_srt(
        [
            (DEFAULT_OFF_RAW, 0, 2400),
            (EN_3, 2800, 3200),
        ],
        srt_path,
    )
    cfg_path = tmp_path / "offline.toml"
    _write_offline_config(cfg_path)
    out_path = tmp_path / "legacy_out.json"

    # No --decouple-utterance-display and no --optimize/--no-optimize: default optimize on.
    rc = main(
        [
            "subtitle",
            str(srt_path),
            "--config",
            str(cfg_path),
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
    assert list(payload.keys()) == ["1", "2"]
    assert "schema_version" not in payload
    assert "utterances" not in payload
    assert "display_cues" not in payload
    assert payload["1"]["original_subtitle"] == DEFAULT_OFF_OPT
    assert payload["1"]["translated_subtitle"] == DEFAULT_OFF_ZH
    assert payload["2"]["original_subtitle"] == EN_3
    assert payload["2"]["translated_subtitle"] == ZH_3
    assert calls["optimizer"] == 1
    assert calls["translator"] == 1
    assert calls["projector"] == 0


def test_v2_target_only_sync_preserves_l3_cues_and_projected_timing_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload, v2_path, _ = _run_default_optimize_cli(tmp_path / "l3", monkeypatch)
    assert (
        hashlib.sha256(v2_path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
        == "d7a289a13a456fdbbe5e09255496a4031073769e9836f6328cc29f1b85dff25d"
    )
    assert "display_timing_clock" not in payload
    assert "display_timing_state" not in payload
    assert payload["timing_clock"] == "source_audio"
    assert payload["timing_state"] == "untrimmed_source_audio"
    assert len(payload["utterances"]) == 3
    assert len(payload["display_cues"]) == 4

    report = tmp_path / "dub.dubbing.json"
    report.write_text(
        json.dumps(
            {
                "display_cue_count": 6,
                "segments": [
                    {
                        "index": 1,
                        "group_id": 1,
                        "start_ms": 0,
                        "end_ms": 4840,
                        "dubbed_start_ms": 0,
                        "dubbed_end_ms": 4845,
                    },
                    {
                        "index": 2,
                        "group_id": 2,
                        "start_ms": 5320,
                        "end_ms": 10160,
                        "dubbed_start_ms": 5279,
                        "dubbed_end_ms": 10163,
                    },
                    {
                        "index": 3,
                        "group_id": 3,
                        "start_ms": 10560,
                        "end_ms": 10880,
                        "dubbed_start_ms": 10525,
                        "dubbed_end_ms": 10840,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    direct_srt = tmp_path / "dub.srt"
    direct_srt.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nL2 direct cue\n", encoding="utf-8"
    )

    synced_out = tmp_path / "synced_target.srt"
    synced = process_cmd._sync_subtitle_to_dubbing_plan(
        str(v2_path),
        report,
        synced_out,
        {"synthesize": {"layout": "target-only"}},
        Namespace(layout="target-only"),
    )
    assert synced == str(synced_out.with_suffix(".json"))
    assert synced != str(direct_srt)
    synced_payload = json.loads(Path(synced).read_text(encoding="utf-8"))

    assert synced_payload["schema_version"] == 2
    assert synced_payload["timing_clock"] == "source_audio"
    assert synced_payload["timing_state"] == "untrimmed_source_audio"
    assert synced_payload["display_timing_clock"] == "dubbed_audio"
    assert (
        synced_payload["display_timing_state"]
        == "projected_to_dubbed_timeline"
    )
    assert synced_payload["time_unit"] == "ms"
    assert synced_payload["vad_boundary_policy"] == payload["vad_boundary_policy"]
    assert synced_payload["projection_config"] == payload["projection_config"]
    assert synced_payload["utterances"] == payload["utterances"]

    cues = synced_payload["display_cues"]
    source_cues = payload["display_cues"]
    assert len(cues) == 4
    assert [c["cue_id"] for c in cues] == [c["cue_id"] for c in source_cues]
    assert [c["utterance_id"] for c in cues] == [
        c["utterance_id"] for c in source_cues
    ]
    assert [c["word_span"] for c in cues] == [
        c["word_span"] for c in source_cues
    ]
    assert [c["zh_char_span"] for c in cues] == [
        c["zh_char_span"] for c in source_cues
    ]
    assert [c["projection"] for c in cues] == [
        c["projection"] for c in source_cues
    ]
    assert [c["source_origin"] for c in cues] == [
        c["source_origin"] for c in source_cues
    ]
    # Existing remove_punctuation still strips trailing Chinese ，/。 from
    # display-cue translated text; original slices stay verbatim.
    assert [c["original_subtitle"] for c in cues] == [
        c["original_subtitle"] for c in source_cues
    ]
    expected_zh = [
        re.sub(r"[，。]+$", "", c["translated_subtitle"]) for c in source_cues
    ]
    assert [c["translated_subtitle"] for c in cues] == expected_zh
    assert [(c["start_time"], c["end_time"]) for c in cues] == [
        (0, 2202),
        (2202, 4845),
        (5279, 10163),
        (10525, 10840),
    ]
    report_segments = json.loads(report.read_text(encoding="utf-8"))["segments"]
    dubbed_min = min(s["dubbed_start_ms"] for s in report_segments)
    dubbed_max = max(s["dubbed_end_ms"] for s in report_segments)
    for cue in cues:
        assert dubbed_min <= cue["start_time"] < cue["end_time"] <= dubbed_max
    for prev, nxt in zip(cues, cues[1:]):
        assert prev["end_time"] <= nxt["start_time"]

    # ASRData roundtrip keeps optional display-timing metadata and all v2 fields.
    reloaded = ASRData.from_subtitle_file(synced)
    assert reloaded.metadata["display_timing_clock"] == "dubbed_audio"
    assert (
        reloaded.metadata["display_timing_state"]
        == "projected_to_dubbed_timeline"
    )
    roundtrip_path = tmp_path / "synced_target_roundtrip.json"
    reloaded.save(str(roundtrip_path))
    roundtrip_payload = json.loads(roundtrip_path.read_text(encoding="utf-8"))
    assert roundtrip_payload == synced_payload

    # Bilingual sync still keeps source-clock L3 cues and emits no display
    # timing metadata.
    bi_out = tmp_path / "synced_bi.srt"
    bi_synced = process_cmd._sync_subtitle_to_dubbing_plan(
        str(v2_path),
        report,
        bi_out,
        {"synthesize": {"layout": "target-above"}},
        Namespace(layout="target-above"),
    )
    bi_payload = json.loads(Path(bi_synced).read_text(encoding="utf-8"))
    assert bi_payload["utterances"] == payload["utterances"]
    assert "display_timing_clock" not in bi_payload
    assert "display_timing_state" not in bi_payload
    assert [(c["start_time"], c["end_time"]) for c in bi_payload["display_cues"]] == [
        (0, 2200),
        (2200, 4840),
        (5320, 10160),
        (10560, 10880),
    ]

    # Non-preserve-source-timing v2 without translations also keeps v2 cues,
    # projects them to dubbed timing and records the display-timing metadata.
    mono_payload = copy.deepcopy(payload)
    for utterance in mono_payload["utterances"]:
        utterance["translated_subtitle"] = ""
    for cue in mono_payload["display_cues"]:
        cue["translated_subtitle"] = ""
    mono_v2_path = tmp_path / "v2_monolingual.json"
    mono_v2_path.write_text(
        json.dumps(mono_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    mono_synced = process_cmd._sync_subtitle_to_dubbing_plan(
        str(mono_v2_path),
        report,
        tmp_path / "synced_v2_mono.srt",
        {"synthesize": {"layout": "target-above"}},
        Namespace(layout="target-above"),
    )
    assert Path(mono_synced) == tmp_path / "synced_v2_mono.json"
    assert mono_synced != str(direct_srt)
    mono_synced_payload = json.loads(Path(mono_synced).read_text(encoding="utf-8"))
    assert mono_synced_payload["schema_version"] == 2
    assert mono_synced_payload["display_timing_clock"] == "dubbed_audio"
    assert (
        mono_synced_payload["display_timing_state"]
        == "projected_to_dubbed_timeline"
    )
    assert mono_synced_payload["utterances"] == mono_payload["utterances"]
    assert [
        (c["cue_id"], c["start_time"], c["end_time"])
        for c in mono_synced_payload["display_cues"]
    ] == [
        ("c_0001", 0, 2202),
        ("c_0002", 2202, 4845),
        ("c_0003", 5279, 10163),
        ("c_0004", 10525, 10840),
    ]

    # Legacy v1 JSON and SRT monolingual target output keep the direct-SRT branch.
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
            report,
            legacy_v1_out,
            {"synthesize": {"layout": "target-only"}},
            Namespace(layout="target-only"),
        )
        == str(direct_srt)
    )
    assert not legacy_v1_out.with_suffix(".json").exists()

    srt_input = tmp_path / "mono_input.srt"
    srt_input.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\n只有中文字幕\n", encoding="utf-8"
    )
    srt_out = tmp_path / "synced_srt.srt"
    assert (
        process_cmd._sync_subtitle_to_dubbing_plan(
            str(srt_input),
            report,
            srt_out,
            {"synthesize": {"layout": "target-only"}},
            Namespace(layout="target-only"),
        )
        == str(direct_srt)
    )
