"""Real offline FFmpeg edge cases and pure filtergraph contracts."""

import json
import shutil
import subprocess

import pytest

from videocaptioner.core.dubbing.audio import (
    build_audio_mix_filtergraph,
    mux_audio_with_video,
    mux_dubbed_audio,
)
from videocaptioner.core.dubbing.models import AUDIO_MIX_PRESETS, get_audio_mix_preset


@pytest.mark.parametrize("name", list(AUDIO_MIX_PRESETS) + ["discovery", "dub-only"])
def test_filtergraph_preset_contract(name):
    cfg = get_audio_mix_preset(name)
    graph = build_audio_mix_filtergraph("duck-original", cfg, duration_s=4.0)
    assert "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS" in graph
    assert "apad,atrim=duration=4.000000" in graph
    if name == "clean-tech":
        assert "alimiter=limit=0.95" in graph
        assert "loudnorm" not in graph
        assert "equalizer" not in graph
        assert "amix=inputs=2:duration=first:dropout_transition=0:normalize=0" in graph
        assert "volume=0.45[orig]" in graph
        assert "volume=1.38,asplit" in graph
        assert "threshold=0.015:ratio=8.0:attack=20.0:release=380.0:knee=4.0" in graph
    else:
        assert "loudnorm=I=-16.0:TP=-1.5:LRA=11" in graph
    if cfg.orig_weight:
        if cfg.orig_vocal_cut_db < 0:
            assert f"equalizer=f=1800:t=q:w=1.2:g={cfg.orig_vocal_cut_db}" in graph
        assert f"ratio={cfg.duck_ratio}" in graph
        assert f"release={cfg.duck_release_ms}" in graph
        assert "amix=inputs=2:duration=first" in graph
        assert "normalize=0" in graph
        assert "asplit=2[dub_main][dub_det]" in graph
    else:
        assert "[0:a" not in graph
        assert "sidechaincompress" not in graph


def test_duck_is_explicit_and_invalid_preset_fails(tmp_path, monkeypatch):
    seen = {}

    def mux(*args, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr("videocaptioner.core.dubbing.audio.mux_audio_with_video", mux)
    mux_dubbed_audio("source", "dub", str(tmp_path / "out.mp4"), audio_mode="duck")
    assert seen["audio_mode"] == "duck"
    assert seen["audio_mix_preset"] == "wilderness"
    with pytest.raises(ValueError, match="Unknown audio mix preset"):
        get_audio_mix_preset("typo")


def test_explicit_mix_mode_retains_legacy_mix(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr("videocaptioner.core.dubbing.audio._video_has_audio", lambda path: True)
    monkeypatch.setattr("videocaptioner.core.dubbing.audio.subprocess.run", lambda cmd, **kw: seen.append(cmd))
    mux_dubbed_audio("source", "dub", str(tmp_path / "out.mp4"), audio_mode="mix")
    assert "-filter_complex" in seen[0]
    assert "amix=inputs=2:duration=longest" in seen[0][seen[0].index("-filter_complex") + 1]


def _run(cmd, *, timeout: float = 30.0):
    return subprocess.run(
        cmd, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout
    )


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg is required for real-media mixer checks")
    folder = tmp_path_factory.mktemp("audio_mix")
    base = ["ffmpeg", "-y", "-nostdin", "-v", "error"]
    for kind, source in [("missing", None), ("silent", "anullsrc=r=48000:cl=stereo"),
                         ("audible", "sine=frequency=1800:sample_rate=44100")]:
        cmd = base + ["-f", "lavfi", "-i", "color=c=blue:s=128x72:r=10:d=1"]
        if source:
            cmd += ["-f", "lavfi", "-i", source, "-c:a", "aac"]
        _run(cmd + ["-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(folder / f"{kind}.mp4")])
    for name, duration in [("short", "0.4"), ("long", "1.6")]:
        _run(base + ["-f", "lavfi", "-i", "sine=frequency=400:sample_rate=32000", "-t", duration,
                     str(folder / f"{name}.wav")])
    return folder


@pytest.mark.parametrize("preset", list(AUDIO_MIX_PRESETS))
@pytest.mark.parametrize("kind,dub,duration", [("missing", "short", 1.0), ("silent", "short", 1.0),
                                              ("audible", "short", 1.0), ("audible", "long", 1.6)])
def test_real_mux_edges(media, tmp_path, monkeypatch, preset, kind, dub, duration):
    real_run = subprocess.run

    def bounded_run(cmd, *args, **kwargs):
        kwargs.setdefault("timeout", 30.0)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr("videocaptioner.core.dubbing.audio.subprocess.run", bounded_run)
    out = tmp_path / "out.mp4"
    mux_audio_with_video(str(media / f"{kind}.mp4"), str(media / f"{dub}.wav"), str(out),
                         audio_mode="duck", audio_mix_preset=preset)
    result = _run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration,sample_rate,channels",
                   "-of", "json", str(out)])
    streams = json.loads(result.stdout)["streams"]
    assert {s["codec_type"] for s in streams} == {"video", "audio"}
    for stream in streams:
        assert float(stream["duration"]) == pytest.approx(duration, abs=0.12)
        if stream["codec_type"] == "audio":
            assert stream["sample_rate"] == "48000"
            assert stream["channels"] == 2
    _run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(out), "-f", "null", "-"])


@pytest.mark.parametrize("preset", list(AUDIO_MIX_PRESETS) + ["dub-only"])
@pytest.mark.parametrize("explicit_replace", [False, True])
def test_dub_cli_executes_preset_routing_and_gains(tmp_path, monkeypatch, preset, explicit_replace):
    from pathlib import Path
    from types import SimpleNamespace

    from videocaptioner.cli.main import main

    source = tmp_path / "sub.srt"
    source.write_text("1\n00:00:00,000 --> 00:00:01,000\n测试字幕\n", encoding="utf-8")
    video = tmp_path / "video.mp4"
    video.touch()
    config_path = tmp_path / "config.toml"
    config_path.write_text("", encoding="utf-8")
    seen = {}

    class Pipeline:
        def __init__(self, config):
            self.config = config

        def run(self, subtitle_path, audio_output, *, video_path, output_video_path, **kwargs):
            mux_dubbed_audio(video_path, audio_output, output_video_path,
                             audio_mode=self.config.audio_mode, audio_mix_preset=self.config.audio_mix_preset,
                             original_audio_volume=self.config.audio_mix_original_volume,
                             dubbed_audio_volume=self.config.audio_mix_dubbed_volume)
            return SimpleNamespace(video_path=Path(output_video_path), audio_path=Path(audio_output), warnings=[])

    def capture(cmd, **kwargs):
        seen["graph"] = cmd[cmd.index("-filter_complex") + 1]

    monkeypatch.setattr("videocaptioner.cli.commands.dub.DubbingPipeline", Pipeline)
    monkeypatch.setattr("videocaptioner.cli.commands.dub.validate_dubbing", lambda *a, **k: True)
    monkeypatch.setattr("videocaptioner.core.dubbing.audio._media_duration_s", lambda *a: 1.0)
    monkeypatch.setattr("videocaptioner.core.dubbing.audio._video_has_audio", lambda *a: True)
    monkeypatch.setattr("videocaptioner.core.dubbing.audio.subprocess.run", capture)
    flags = ["--audio-mode", "replace"] if explicit_replace else []
    assert main(["dub", str(source), "--video", str(video), "--config", str(config_path),
                 "--audio-mix-preset", preset, "-q", *flags]) == 0
    keep_original = preset not in {"clean", "dub-only"} and not explicit_replace
    assert ("[0:a:0]" in seen["graph"]) == keep_original
    assert ("sidechaincompress" in seen["graph"]) == keep_original
    cfg = get_audio_mix_preset(preset)
    assert f"volume={cfg.dub_weight}" in seen["graph"]
    if keep_original:
        assert f"volume={cfg.orig_weight}[orig]" in seen["graph"]


@pytest.mark.parametrize("original,dubbed", [(0.3, 1.7), (0.0, 0.8)])
def test_cli_explicit_volumes_override_preset_filtergraph(tmp_path, monkeypatch, original, dubbed):
    from videocaptioner.cli.commands.dub import _build_dubbing_config
    from videocaptioner.cli.config import build_config
    from videocaptioner.cli.main import _build_cli_overrides, build_parser

    args = build_parser().parse_args(["dub", "sub.srt", "--audio-mix-preset", "clean-tech",
                                     "--original-volume", str(original), "--dubbed-volume", str(dubbed)])
    cfg = _build_dubbing_config(build_config(_build_cli_overrides(args), tmp_path / "missing.toml"), {})
    seen = {}

    def capture(cmd, **kwargs):
        seen["graph"] = cmd[cmd.index("-filter_complex") + 1]

    monkeypatch.setattr("videocaptioner.core.dubbing.audio._media_duration_s", lambda *a: 1.0)
    monkeypatch.setattr("videocaptioner.core.dubbing.audio._video_has_audio", lambda *a: True)
    monkeypatch.setattr("videocaptioner.core.dubbing.audio.subprocess.run", capture)
    mux_dubbed_audio("video", "dub", str(tmp_path / "out.mp4"), audio_mode=cfg.audio_mode,
                     audio_mix_preset=cfg.audio_mix_preset, original_audio_volume=cfg.audio_mix_original_volume,
                     dubbed_audio_volume=cfg.audio_mix_dubbed_volume)
    assert f"volume={dubbed}" in seen["graph"]
    if original:
        assert f"volume={original}[orig]" in seen["graph"]
    else:
        assert "[0:a:0]" not in seen["graph"]


@pytest.mark.parametrize("selection", [["--audio-mix-preset", "wilderness"], ["--mode", "voiceover-bilingual"]])
@pytest.mark.parametrize("explicit_gain", [False, True])
def test_higher_recipe_resets_inherited_gains_before_explicit_overrides(tmp_path, monkeypatch, selection, explicit_gain):
    from videocaptioner.cli.commands.dub import _build_dubbing_config
    from videocaptioner.cli.config import build_config, get
    from videocaptioner.cli.main import _build_cli_overrides, build_parser

    config_path = tmp_path / "config.toml"
    config_path.write_text('[dubbing]\noriginal_audio_volume=0.5\ndubbed_audio_volume=1.9\n', encoding="utf-8")
    flags = ["--original-volume", "0.30"] if explicit_gain else []
    command = "process" if selection[0] == "--mode" else "dub"
    args = build_parser().parse_args([command, "input", *selection, *(flags if command == "dub" else [])])
    overrides = _build_cli_overrides(args)
    if explicit_gain and command == "process":
        # A library caller may supply an explicit gain in the mode's own layer.
        overrides.setdefault("dubbing", {})["original_audio_volume"] = 0.3
    config = build_config(overrides, config_path)
    assert get(config, "dubbing.audio_mix_gains") == ({"orig_weight": 0.3} if explicit_gain else {})
    cfg = _build_dubbing_config(config, {})
    seen = {}

    def capture(cmd, **kwargs):
        seen["graph"] = cmd[cmd.index("-filter_complex") + 1]

    monkeypatch.setattr("videocaptioner.core.dubbing.audio._media_duration_s", lambda *a: 1.0)
    monkeypatch.setattr("videocaptioner.core.dubbing.audio._video_has_audio", lambda *a: True)
    monkeypatch.setattr("videocaptioner.core.dubbing.audio.subprocess.run", capture)
    mux_dubbed_audio("video", "dub", str(tmp_path / "out.mp4"), audio_mode=cfg.audio_mode,
                     audio_mix_preset=cfg.audio_mix_preset, original_audio_volume=cfg.audio_mix_original_volume,
                     dubbed_audio_volume=cfg.audio_mix_dubbed_volume)
    assert f"volume={0.3 if explicit_gain else 0.14}[orig]" in seen["graph"]
    assert "volume=1.0,asplit" in seen["graph"]


def test_higher_cli_gain_wins_after_environment_preset_reset(tmp_path, monkeypatch):
    from videocaptioner.cli.config import build_config, get
    from videocaptioner.cli.main import _build_cli_overrides, build_parser

    config_path = tmp_path / "config.toml"
    config_path.write_text('[dubbing]\noriginal_audio_volume=0.5\ndubbed_audio_volume=1.9\n', encoding="utf-8")
    monkeypatch.setenv("VIDEOCAPTIONER_AUDIO_MIX_PRESET", "wilderness")
    args = build_parser().parse_args(["dub", "input", "--original-volume", "0.30"])
    config = build_config(_build_cli_overrides(args), config_path)
    assert get(config, "dubbing.audio_mix_gains") == {"orig_weight": 0.3}
    assert get(config, "dubbing.audio_mix_preset") == "wilderness"


def test_clean_preset_stays_pure_dub_with_explicit_original_gain(tmp_path, monkeypatch):
    seen = {}

    def capture(cmd, **kwargs):
        seen["graph"] = cmd[cmd.index("-filter_complex") + 1]

    monkeypatch.setattr("videocaptioner.core.dubbing.audio._media_duration_s", lambda *a: 1.0)
    monkeypatch.setattr("videocaptioner.core.dubbing.audio.subprocess.run", capture)
    mux_audio_with_video("video", "dub", str(tmp_path / "out.mp4"), audio_mix_preset="clean",
                         audio_mode="duck", original_audio_volume=0.4)
    assert "[0:a:0]" not in seen["graph"]


@pytest.mark.parametrize("video", [True, False])
def test_dubbing_pipeline_applies_preset_gains_once(tmp_path, monkeypatch, video):
    from pathlib import Path

    from pydub import AudioSegment

    from videocaptioner.cli.commands.dub import _build_dubbing_config
    from videocaptioner.cli.config import build_config
    from videocaptioner.cli.main import _build_cli_overrides, build_parser
    from videocaptioner.core.dubbing.pipeline import DubbingPipeline
    from videocaptioner.core.speech import SynthesisResult

    seen = {}

    class Synthesizer:
        def synthesize(self, request):
            Path(request.output_path).parent.mkdir(parents=True, exist_ok=True)
            AudioSegment.silent(duration=350).export(request.output_path, format="wav")
            return SynthesisResult(request.output_path, "fake", "wav", {})

    def timeline(*args, volume):
        seen["timeline_volume"] = volume

    def mux(*args, **kwargs):
        seen["mux"] = kwargs

    monkeypatch.setattr("videocaptioner.core.dubbing.pipeline.create_speech_synthesizer", lambda config: Synthesizer())
    monkeypatch.setattr("videocaptioner.core.dubbing.pipeline.create_timeline_audio", timeline)
    monkeypatch.setattr("videocaptioner.core.dubbing.pipeline.mux_dubbed_audio", mux)
    args = build_parser().parse_args(["dub", "sub.srt", "--audio-mix-preset", "clean-tech", "--dubbed-volume", "1.7",
                                     "--original-volume", "0.3"])
    cfg = _build_dubbing_config(build_config(_build_cli_overrides(args), tmp_path / "missing.toml"), {})
    source = tmp_path / "sub.srt"
    source.write_text("1\n00:00:00,000 --> 00:00:01,000\n测试字幕\n", encoding="utf-8")
    DubbingPipeline(cfg).run(str(source), str(tmp_path / "dub.wav"),
                             video_path="video.mp4" if video else None)
    assert seen["timeline_volume"] == (1.0 if video else 1.7)
    if video:
        assert seen["mux"]["dubbed_audio_volume"] == 1.7
        assert seen["mux"]["original_audio_volume"] == 0.3
