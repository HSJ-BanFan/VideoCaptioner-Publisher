"""Bilingual display follows source speech, independently of dubbed delivery."""

import json
from argparse import Namespace
from pathlib import Path

import pytest

from videocaptioner.cli.commands.process import _sync_subtitle_to_dubbing_plan
from videocaptioner.core.asr.asr_data import ASRData


def _source(path: Path) -> None:
    path.write_text(json.dumps({
        "1": {"start_time": 1000, "end_time": 5000,
              "original_subtitle": "The original speaker is still talking.",
              "translated_subtitle": "原声还在继续。"},
        "2": {"start_time": 5200, "end_time": 8000,
              "original_subtitle": "This is the next source phrase.",
              "translated_subtitle": "这是下一句。"},
    }, ensure_ascii=False), encoding="utf-8")


@pytest.mark.parametrize("layout", ["target-above", "source-above", "source-only"])
@pytest.mark.parametrize("dub_end", [3000, 6000])
def test_bilingual_display_keeps_source_window(tmp_path, layout, dub_end):
    source = tmp_path / "input.json"
    _source(source)
    report = tmp_path / "dub.dubbing.json"
    report.write_text(json.dumps({"segments": [
        {"start_ms": 1000, "end_ms": 5000,
         "dubbed_start_ms": 1100, "dubbed_end_ms": dub_end},
        {"start_ms": 5200, "end_ms": 8000,
         "dubbed_start_ms": 6000, "dubbed_end_ms": 7500},
    ]}), encoding="utf-8")
    out = _sync_subtitle_to_dubbing_plan(
        str(source), report, tmp_path / "synced.srt", {}, Namespace(layout=layout)
    )
    data = ASRData.from_subtitle_file(out)
    assert [(s.start_time, s.end_time) for s in data.segments] == [(1000, 5000), (5200, 8000)]
    assert [s.text for s in data.segments] == [
        "The original speaker is still talking.", "This is the next source phrase."
    ]
    assert [s.translated_text for s in data.segments] == ["原声还在继续", "这是下一句"]
    # Shorter TTS must not clear the subtitle in the remainder of source speech.
    assert data.segments[0].start_time <= 4000 < data.segments[0].end_time


@pytest.mark.parametrize("layout", ["target-above", "source-above"])
def test_bilingual_merged_dub_groups_do_not_project_source_times(tmp_path, layout):
    source = tmp_path / "input.json"
    _source(source)
    report = tmp_path / "dub.dubbing.json"
    report.write_text(json.dumps({"display_cue_count": 1, "segments": [
        {"start_ms": 1000, "end_ms": 8000,
         "dubbed_start_ms": 1100, "dubbed_end_ms": 6000}
    ]}), encoding="utf-8")
    report.with_suffix("").with_suffix(".srt").write_text(
        "1\n00:00:01,100 --> 00:00:06,000\n中文配音显示片段\n", encoding="utf-8"
    )
    out = _sync_subtitle_to_dubbing_plan(
        str(source), report, tmp_path / "synced.srt", {}, Namespace(layout=layout)
    )
    assert Path(out).suffix == ".json"
    data = ASRData.from_subtitle_file(out)
    assert [(s.start_time, s.end_time) for s in data.segments] == [(1000, 5000), (5200, 8000)]


def test_target_only_without_wordboundary_srt_keeps_dubbed_timing(tmp_path):
    source = tmp_path / "input.json"
    _source(source)
    report = tmp_path / "dub.dubbing.json"
    report.write_text(json.dumps({"segments": [
        {"dubbed_start_ms": 1100, "dubbed_end_ms": 3000},
        {"dubbed_start_ms": 5300, "dubbed_end_ms": 7500},
    ]}), encoding="utf-8")
    out = _sync_subtitle_to_dubbing_plan(
        str(source), report, tmp_path / "synced.srt", {}, Namespace(layout="target-only")
    )
    data = ASRData.from_subtitle_file(out)
    assert [(s.start_time, s.end_time) for s in data.segments] == [(1100, 3000), (5300, 7500)]


def test_source_only_monolingual_does_not_use_dub_wordboundary_srt(tmp_path):
    source = tmp_path / "input.srt"
    source.write_text(
        "1\n00:00:01,000 --> 00:00:05,000\nOriginal speech continues\n", encoding="utf-8"
    )
    report = tmp_path / "dub.dubbing.json"
    report.write_text(json.dumps({"display_cue_count": 1, "segments": [
        {"dubbed_start_ms": 1100, "dubbed_end_ms": 3000}
    ]}), encoding="utf-8")
    direct_srt = report.with_suffix("").with_suffix(".srt")
    direct_srt.write_text(
        "1\n00:00:01,100 --> 00:00:03,000\nDubbed display text\n", encoding="utf-8"
    )
    out = _sync_subtitle_to_dubbing_plan(
        str(source), report, tmp_path / "synced.srt", {}, Namespace(layout="source-only")
    )
    assert out != str(direct_srt)
    data = ASRData.from_subtitle_file(out)
    assert [(s.start_time, s.end_time, s.text) for s in data.segments] == [
        (1000, 5000, "Original speech continues")
    ]


def test_physical_bilingual_srt_keeps_source_times_and_line_order(tmp_path):
    source = tmp_path / "input.srt"
    source.write_text(
        "1\n00:00:01,000 --> 00:00:05,000\n中文先显示\nOriginal speech continues\n",
        encoding="utf-8",
    )
    report = tmp_path / "dub.dubbing.json"
    report.write_text(json.dumps({"segments": [
        {"dubbed_start_ms": 1100, "dubbed_end_ms": 3000}
    ]}), encoding="utf-8")
    out = _sync_subtitle_to_dubbing_plan(
        str(source), report, tmp_path / "synced.srt", {}, Namespace(layout="target-above")
    )
    data = ASRData.from_subtitle_file(out)
    assert [(s.start_time, s.end_time) for s in data.segments] == [(1000, 5000)]
    assert Path(out).read_text(encoding="utf-8").splitlines()[2:4] == [
        "中文先显示", "Original speech continues"
    ]


def test_bilingual_timing_respects_config_layout(tmp_path):
    source = tmp_path / "input.json"
    _source(source)
    report = tmp_path / "dub.dubbing.json"
    report.write_text(json.dumps({"segments": [
        {"dubbed_start_ms": 1100, "dubbed_end_ms": 3000},
        {"dubbed_start_ms": 5300, "dubbed_end_ms": 7500},
    ]}), encoding="utf-8")
    out = _sync_subtitle_to_dubbing_plan(
        str(source), report, tmp_path / "synced.srt",
        {"synthesize": {"layout": "source-above"}}, Namespace(layout=None)
    )
    data = ASRData.from_subtitle_file(out)
    assert [(s.start_time, s.end_time) for s in data.segments] == [(1000, 5000), (5200, 8000)]
