"""Offline contracts for opt-in recipes and the bilingual rendering boundary."""

import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

from videocaptioner.cli.commands import process, synthesize
from videocaptioner.cli.config import DEFAULTS, build_config, get
from videocaptioner.cli.main import _build_cli_overrides, build_parser, main
from videocaptioner.core.asr.asr_data import ASRData
from videocaptioner.core.production.modes import (
    PRODUCTION_MODE_ALIASES,
    PRODUCTION_MODES,
    get_production_mode,
)


@pytest.mark.parametrize("name", list(PRODUCTION_MODES) + list(PRODUCTION_MODE_ALIASES))
def test_mode_defaults_and_aliases(name, tmp_path):
    args = build_parser().parse_args(["process", "demo.mp4", "--mode", name])
    config = build_config(_build_cli_overrides(args), tmp_path / "missing.toml")
    mode = get_production_mode(name)
    assert get(config, "production.dub") == mode.dub
    assert get(config, "synthesize.style") == "bilingual-clean"
    assert get(config, "synthesize.layout") == mode.layout
    assert get(config, "dubbing.audio_mode") == mode.audio_mode
    assert get(config, "dubbing.audio_mix_preset") == mode.audio_mix_preset
    assert get(config, "subtitle.translate") is True


def test_omitted_flags_preserve_config_and_no_mode_defaults(tmp_path, monkeypatch):
    monkeypatch.delenv("VIDEOCAPTIONER_PRODUCTION_MODE", raising=False)
    path = tmp_path / "config.toml"
    path.write_text('[synthesize]\nstyle="bilingual-bar"\nlayout="source-only"\n[dubbing]\naudio_mix_preset="balanced"\n', encoding="utf-8")
    args = build_parser().parse_args(["process", "demo.mp4"])
    overrides = _build_cli_overrides(args)
    assert "synthesize" not in overrides
    config = build_config(overrides, path)
    assert get(config, "synthesize.style") == "bilingual-bar"
    assert get(config, "synthesize.layout") == "source-only"
    assert get(config, "dubbing.audio_mix_preset") == "balanced"
    assert get(config, "production.dub") is False
    assert get(config, "synthesize.subtitle_mode") == DEFAULTS["synthesize"]["subtitle_mode"]


def test_mode_file_env_cli_layer_priority(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text('[production]\nmode="dub-wilderness"\n[synthesize]\nstyle="bilingual-bar"\n', encoding="utf-8")
    monkeypatch.delenv("VIDEOCAPTIONER_PRODUCTION_MODE", raising=False)
    assert get(build_config(config_path=path), "synthesize.style") == "bilingual-bar"
    monkeypatch.setenv("VIDEOCAPTIONER_PRODUCTION_MODE", "subtitle-bilingual")
    assert get(build_config(config_path=path), "production.dub") is False
    flags = ["--mode", "voiceover-bilingual", "--style", "bilingual-bar", "--audio-mode", "replace",
             "--audio-mix-preset", "subtle", "--layout", "source-only", "--subtitle-mode", "soft",
             "--dub-preset", "edge-cn-male", "--no-synthesize", "--no-translate"]
    args = build_parser().parse_args(["process", "demo.mp4", *flags])
    config = build_config(_build_cli_overrides(args), path)
    assert get(config, "production.dub") is True
    assert get(config, "synthesize.style") == "bilingual-bar"
    assert get(config, "synthesize.layout") == "source-only"
    assert get(config, "synthesize.subtitle_mode") == "soft"
    assert get(config, "dubbing.audio_mode") == "replace"
    assert get(config, "dubbing.mix_original_audio") is False
    assert get(config, "dubbing.audio_mix_preset") == "subtle"
    assert get(config, "dubbing.preset") == "edge-cn-male"
    assert get(config, "subtitle.translate") is False
    assert args.no_synthesize


def test_invalid_config_mode_fails(tmp_path):
    with pytest.raises(ValueError, match="Unknown production mode"):
        build_config({"production": {"mode": "typo"}}, tmp_path / "missing.toml")


def test_parser_and_registry_cold_start():
    code = "from videocaptioner.cli.main import build_parser; import sys; build_parser(); assert not any(n.startswith(('PyQt', 'videocaptioner.core.asr', 'videocaptioner.core.speech')) for n in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)


def _bilingual(path, count=1):
    payload = {str(i + 1): {"start_time": i * 1000, "end_time": (i + 1) * 1000,
                          "original_subtitle": f"English source {i}", "translated_subtitle": f"中文译文{i}"}
               for i in range(count)}
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


@pytest.mark.parametrize("layout", ["target-above", "source-above"])
def test_sync_unequal_count_preserves_bilingual_tracks(tmp_path, layout):
    source = tmp_path / "input.json"
    _bilingual(source, 2)
    report = tmp_path / "dub.dubbing.json"
    report.write_text(json.dumps({"segments": [{"start_ms": 0, "end_ms": 2000,
                                               "dubbed_start_ms": 100, "dubbed_end_ms": 2500}]}), encoding="utf-8")
    report.with_suffix("").with_suffix(".srt").write_text("1\n00:00:00,100 --> 00:00:02,500\n只有中文\n", encoding="utf-8")
    synced = process._sync_subtitle_to_dubbing_plan(str(source), report, tmp_path / "synced.srt", {}, Namespace(layout=layout))
    data = ASRData.from_subtitle_file(synced)
    assert Path(synced).suffix == ".json"
    assert [s.text for s in data.segments] == ["English source 0", "English source 1"]
    assert [s.translated_text for s in data.segments] == ["中文译文0", "中文译文1"]
    assert [(s.start_time, s.end_time) for s in data.segments] == [(100, 1300), (1300, 2500)]


@pytest.mark.parametrize("layout,primary,secondary", [
    ("target-above", "中文译文0", "English source 0"),
    ("source-above", "English source 0", "中文译文0"),
    ("target-only", "中文译文0", None), ("source-only", "English source 0", None),
])
def test_synthesize_json_layouts(tmp_path, monkeypatch, layout, primary, secondary):
    video = tmp_path / "video.mp4"
    video.touch()
    source = tmp_path / "input.json"
    _bilingual(source)
    seen = {}

    def render(**kwargs):
        seen["ass"] = kwargs["asr_data"].to_ass(style_str=kwargs["style_str"], layout=kwargs["layout"])

    monkeypatch.setattr("videocaptioner.cli.commands.synthesize.validate_synthesize", lambda config: True)
    monkeypatch.setattr("videocaptioner.core.subtitle.ass_renderer.render_ass_video", render)
    args = build_parser().parse_args(["synthesize", str(video), "-s", str(source), "--subtitle-mode", "hard",
                                      "--style", "bilingual-clean", "--layout", layout, "-q"])
    assert synthesize.run(args, {}) == 0
    assert f"Default,,0,0,0,,{primary}" in seen["ass"]
    if secondary:
        assert f"Secondary,,0,0,0,,{secondary}" in seen["ass"]
    else:
        assert len([line for line in seen["ass"].splitlines() if line.startswith("Dialogue:")]) == 1


@pytest.mark.parametrize("no_synthesize,dub_only", [(False, False), (True, False), (False, True)])
def test_process_mode_style_and_json_forwarding(tmp_path, monkeypatch, no_synthesize, dub_only):
    video = tmp_path / "video.mp4"
    video.touch()
    seen = {}

    def transcribe(args, config):
        Path(args.output).write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
        return 0

    def subtitle(args, config):
        _bilingual(Path(args.output))
        return 0

    def dub(args, config):
        seen["dub"] = args
        Path(args.audio_output).with_suffix(".dubbing.json").write_text(json.dumps({"segments": [{"dubbed_start_ms": 20, "dubbed_end_ms": 900}]}), encoding="utf-8")
        Path(args.audio_output).with_suffix(".srt").write_text("Chinese-only lossy output", encoding="utf-8")
        return 0

    def synth(args, config):
        seen["synth"] = args
        seen["data"] = ASRData.from_subtitle_file(args.subtitle)
        return 0

    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda *a, **k: True)
    monkeypatch.setattr("videocaptioner.cli.validators.validate_dubbing", lambda *a, **k: True)
    monkeypatch.setattr("videocaptioner.cli.commands.transcribe.run", transcribe)
    monkeypatch.setattr("videocaptioner.cli.commands.subtitle.run", subtitle)
    monkeypatch.setattr("videocaptioner.cli.commands.dub.run", dub)
    monkeypatch.setattr("videocaptioner.cli.commands.synthesize.run", synth)
    flags = ["--no-synthesize"] if no_synthesize else ["--dub-only"] if dub_only else []
    args = build_parser().parse_args(["process", str(video), "--mode", "voiceover-bilingual", "--style", "bilingual-bar", "-q", *flags])
    assert process.run(args, build_config(_build_cli_overrides(args), tmp_path / "missing.toml")) == 0
    assert seen["dub"].text_track == "target"
    assert seen["dub"].audio_mix_preset == "wilderness"
    if no_synthesize or dub_only:
        assert "synth" not in seen
    else:
        assert seen["synth"].style == "bilingual-bar"
        assert seen["data"].segments[0].text == "English source 0"
        assert seen["data"].segments[0].translated_text == "中文译文0"


@pytest.mark.parametrize("explicit_dub", [False, True])
def test_subtitle_mode_original_audio_and_explicit_dub_override(tmp_path, monkeypatch, explicit_dub):
    video = tmp_path / "video.mp4"
    video.touch()
    seen = {}

    def transcribe(args, config):
        Path(args.output).write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
        return 0

    def subtitle(args, config):
        _bilingual(Path(args.output))
        return 0

    def dub(args, config):
        seen["dub"] = True
        return 0

    def synth(args, config):
        seen["video"] = args.video
        seen["style"] = get(config, "synthesize.style")
        seen["data"] = ASRData.from_subtitle_file(args.subtitle)
        return 0

    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda *a, **k: True)
    monkeypatch.setattr("videocaptioner.cli.validators.validate_dubbing", lambda *a, **k: True)
    monkeypatch.setattr("videocaptioner.cli.commands.transcribe.run", transcribe)
    monkeypatch.setattr("videocaptioner.cli.commands.subtitle.run", subtitle)
    monkeypatch.setattr("videocaptioner.cli.commands.dub.run", dub)
    monkeypatch.setattr("videocaptioner.cli.commands.synthesize.run", synth)
    flags = ["--dub"] if explicit_dub else []
    args = build_parser().parse_args(["process", str(video), "--mode", "subtitle-bilingual", "-q", *flags])
    assert process.run(args, build_config(_build_cli_overrides(args), tmp_path / "missing.toml")) == 0
    assert bool(seen.get("dub")) == explicit_dub
    assert seen["video"] == (str(video.with_stem("video_dubbed")) if explicit_dub else str(video))
    assert seen["style"] == "bilingual-clean"
    assert seen["data"].segments[0].text == "English source 0"
    assert seen["data"].segments[0].translated_text == "中文译文0"


@pytest.mark.parametrize("command", [["style", "list"], ["style", "show", "bilingual-clean"], ["style", "show", "bilingual-bar"]])
def test_styles_cli(command, capsys):
    assert main(command) == 0
    assert "bilingual-" in capsys.readouterr().out


@pytest.mark.parametrize("preset,mode", [("wilderness", "duck"), ("balanced", "duck"),
                                       ("subtle", "duck"), ("clean-tech", "duck"),
                                       ("clean", "replace"), ("dub-only", "replace")])
@pytest.mark.parametrize("explicit_replace", [False, True])
def test_preset_selection_routes_at_cli_layer(tmp_path, preset, mode, explicit_replace):
    flags = ["--audio-mode", "replace"] if explicit_replace else []
    args = build_parser().parse_args(["dub", "sub.srt", "--audio-mix-preset", preset, *flags])
    config = build_config(_build_cli_overrides(args), tmp_path / "missing.toml")
    expected = "replace" if explicit_replace else mode
    assert get(config, "dubbing.audio_mode") == expected
    assert get(config, "dubbing.mix_original_audio") == (expected == "duck")


def test_preset_file_env_and_explicit_higher_routing(tmp_path, monkeypatch):
    config_path = tmp_path / "config.toml"
    config_path.write_text('[dubbing]\naudio_mix_preset="balanced"\naudio_mode="replace"\n', encoding="utf-8")
    assert get(build_config(config_path=config_path), "dubbing.audio_mode") == "replace"
    monkeypatch.setenv("VIDEOCAPTIONER_AUDIO_MIX_PRESET", "clean-tech")
    assert get(build_config(config_path=config_path), "dubbing.audio_mode") == "duck"
    args = build_parser().parse_args(["dub", "sub.srt", "--audio-mode", "replace"])
    assert get(build_config(_build_cli_overrides(args), config_path), "dubbing.audio_mode") == "replace"


def test_config_replace_overrides_mode_mix_flag(tmp_path):
    config_path = tmp_path / "config.toml"
    config_path.write_text('[production]\nmode="voiceover-bilingual"\n[dubbing]\naudio_mode="replace"\n', encoding="utf-8")
    config = build_config(config_path=config_path)
    assert get(config, "dubbing.audio_mode") == "replace"
    assert get(config, "dubbing.mix_original_audio") is False


@pytest.mark.parametrize("select_cli_mode", [False, True])
def test_process_executes_resolved_config_once(tmp_path, monkeypatch, select_cli_mode):
    from copy import deepcopy

    video = tmp_path / "video.mp4"
    video.touch()
    config_path = tmp_path / "config.toml"
    config_path.write_text('[production]\nmode="voiceover-bilingual"\n[synthesize]\nstyle="bilingual-bar"\n[dubbing]\naudio_mix_preset="subtle"\n', encoding="utf-8")
    monkeypatch.setenv("VIDEOCAPTIONER_AUDIO_MIX_PRESET", "balanced")
    flags = ["--mode", "voiceover-bilingual", "--style", "bilingual-bar", "--audio-mix-preset", "clean-tech"] if select_cli_mode else []
    args = build_parser().parse_args(["process", str(video), "--config", str(config_path), "--no-synthesize", "-q", *flags])
    config = build_config(_build_cli_overrides(args), config_path)
    before = deepcopy(config)
    seen = {}

    def transcribe(args, config):
        Path(args.output).write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
        return 0

    def subtitle(args, config):
        _bilingual(Path(args.output))
        return 0

    def dub(args, config):
        seen["config"] = config
        return 0

    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda *a, **k: True)
    monkeypatch.setattr("videocaptioner.cli.validators.validate_dubbing", lambda *a, **k: True)
    monkeypatch.setattr("videocaptioner.cli.commands.transcribe.run", transcribe)
    monkeypatch.setattr("videocaptioner.cli.commands.subtitle.run", subtitle)
    monkeypatch.setattr("videocaptioner.cli.commands.dub.run", dub)
    assert process.run(args, config) == 0
    assert seen["config"] is config
    assert config == before
    assert get(config, "dubbing.audio_mix_preset") == ("clean-tech" if select_cli_mode else "balanced")
    assert get(config, "synthesize.style") == "bilingual-bar"


@pytest.mark.parametrize("explicit_style", [False, True])
def test_process_soft_subtitles_only_warn_for_explicit_style(tmp_path, monkeypatch, explicit_style):
    video = tmp_path / "video.mp4"
    video.touch()
    warnings = []

    def transcribe(args, config):
        Path(args.output).write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
        return 0

    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda *a, **k: True)
    monkeypatch.setattr("videocaptioner.cli.commands.synthesize.validate_synthesize", lambda config: True)
    monkeypatch.setattr("videocaptioner.cli.commands.transcribe.run", transcribe)
    monkeypatch.setattr("videocaptioner.core.utils.video_utils.add_subtitles", lambda **kwargs: None)
    monkeypatch.setattr("videocaptioner.cli.output.warn", warnings.append)
    flags = ["--style", "bilingual-clean"] if explicit_style else []
    args = build_parser().parse_args(["process", str(video), "--no-optimize", "-q", *flags])
    config = build_config(_build_cli_overrides(args), tmp_path / "missing.toml")
    assert process.run(args, config) == 0
    assert bool([message for message in warnings if "Style options are ignored" in message]) == explicit_style


@pytest.mark.parametrize("report_count", [1, 2])
def test_sync_physical_chinese_first_srt_preserves_line_order(tmp_path, report_count):
    source = tmp_path / "physical.srt"
    source.write_text("1\n00:00:00,000 --> 00:00:01,000\n最近我发了不少内容\nI've been posting a lot recently\n", encoding="utf-8")
    report = tmp_path / "dub.dubbing.json"
    report.write_text(json.dumps({"segments": [{"start_ms": i * 500, "end_ms": (i + 1) * 500,
                                               "dubbed_start_ms": 100 + i * 500, "dubbed_end_ms": 600 + i * 500}
                                              for i in range(report_count)]}), encoding="utf-8")
    synced = process._sync_subtitle_to_dubbing_plan(str(source), report, tmp_path / "synced.srt", {}, Namespace(layout="target-above"))
    assert Path(synced).suffix == ".srt"
    lines = Path(synced).read_text(encoding="utf-8").splitlines()
    assert lines[2:4] == ["最近我发了不少内容", "I've been posting a lot recently"]


@pytest.mark.parametrize("layout,primary,secondary", [
    ("target-above", "最近我发了不少内容", "I've been posting a lot recently"),
    ("source-above", "I've been posting a lot recently", "最近我发了不少内容"),
])
def test_standalone_synthesize_english_first_srt_honors_layout(tmp_path, monkeypatch, layout, primary, secondary):
    source = tmp_path / "en_first.srt"
    source.write_text("1\n00:00:00,000 --> 00:00:01,000\nI've been posting a lot recently\n最近我发了不少内容\n", encoding="utf-8")
    video = tmp_path / "video.mp4"
    video.touch()
    seen = {}

    def render(**kwargs):
        seen["ass"] = kwargs["asr_data"].to_ass(style_str=kwargs["style_str"], layout=kwargs["layout"])

    monkeypatch.setattr("videocaptioner.cli.commands.synthesize.validate_synthesize", lambda config: True)
    monkeypatch.setattr("videocaptioner.core.subtitle.ass_renderer.render_ass_video", render)
    args = build_parser().parse_args(["synthesize", str(video), "-s", str(source), "--subtitle-mode", "hard", "--layout", layout, "-q"])
    assert synthesize.run(args, {}) == 0
    assert f"Default,,0,0,0,,{primary}" in seen["ass"]
    assert f"Secondary,,0,0,0,,{secondary}" in seen["ass"]


@pytest.mark.parametrize("report_count", [1, 2])
@pytest.mark.parametrize("layout", ["target-above", "source-above"])
def test_process_sync_physical_srt_scopes_line_order_to_handoff(tmp_path, monkeypatch, report_count, layout):
    video = tmp_path / "video.mp4"
    video.touch()
    seen = {}
    real_synthesize = synthesize.run

    def transcribe(args, config):
        Path(args.output).write_text("1\n00:00:00,000 --> 00:00:01,000\n最近我发了不少内容\nI've been posting a lot recently\n", encoding="utf-8")
        return 0

    def dub(args, config):
        Path(args.output).touch()
        report = Path(args.audio_output).with_suffix(".dubbing.json")
        report.write_text(json.dumps({"segments": [{"start_ms": i * 500, "end_ms": (i + 1) * 500,
                                                   "dubbed_start_ms": 100 + i * 500, "dubbed_end_ms": 600 + i * 500}
                                                  for i in range(report_count)]}), encoding="utf-8")
        return 0

    def synth(args, config):
        seen["layout"] = args.layout
        seen["subtitle"] = args.subtitle
        return real_synthesize(args, config)

    def render(**kwargs):
        seen["ass"] = kwargs["asr_data"].to_ass(style_str=kwargs["style_str"], layout=kwargs["layout"])

    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda *a, **k: True)
    monkeypatch.setattr("videocaptioner.cli.validators.validate_dubbing", lambda *a, **k: True)
    monkeypatch.setattr("videocaptioner.cli.commands.synthesize.validate_synthesize", lambda config: True)
    monkeypatch.setattr("videocaptioner.cli.commands.transcribe.run", transcribe)
    monkeypatch.setattr("videocaptioner.cli.commands.dub.run", dub)
    monkeypatch.setattr("videocaptioner.cli.commands.synthesize.run", synth)
    monkeypatch.setattr("videocaptioner.core.subtitle.ass_renderer.render_ass_video", render)
    args = build_parser().parse_args(["process", str(video), "--dub", "--no-optimize", "--no-translate",
                                     "--subtitle-mode", "hard", "--layout", layout, "-q"])
    config = build_config(_build_cli_overrides(args), tmp_path / "missing.toml")
    assert process.run(args, config) == 0
    assert seen["layout"] == "source-above"
    assert seen["subtitle"].endswith("_dub_synced.srt")
    assert "Default,,0,0,0,,最近我发了不少内容" in seen["ass"]
    assert "Secondary,,0,0,0,,I've been posting a lot recently" in seen["ass"]
    assert get(config, "synthesize.layout") == layout
