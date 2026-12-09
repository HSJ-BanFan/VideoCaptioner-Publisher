import io
import subprocess

import pytest

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.entities import SubtitleLayoutEnum
from videocaptioner.core.subtitle import ass_renderer


@pytest.fixture(autouse=True)
def use_qapp():
    yield


def test_failed_probe_selects_software_encoder(monkeypatch, tmp_path):
    captured = []
    monkeypatch.setattr(ass_renderer, "probe_hardware_encoder", lambda *a: (False, "NVENC API mismatch"), raising=False)
    monkeypatch.setattr(ass_renderer, "_check_cuda_available", lambda: False)
    monkeypatch.setattr(ass_renderer, "_get_video_resolution", lambda p: (1920, 1080))
    monkeypatch.setattr(ass_renderer, "auto_wrap_ass_file", lambda p: p)

    def launch(cmd, **kwargs):
        captured.append(cmd)
        return type("Process", (), {"stderr": io.StringIO(""), "wait": lambda self: 0})()

    monkeypatch.setattr(ass_renderer.subprocess, "Popen", launch)
    ass_renderer.render_ass_video("in.mp4", ASRData([ASRDataSeg("hello", 0, 1000)]), str(tmp_path / "out.mp4"), "", SubtitleLayoutEnum.ONLY_ORIGINAL)
    assert captured[0][captured[0].index("-vcodec") + 1] == "libx264"
    assert "-pix_fmt" in captured[0]


def test_renderer_preserves_stderr_after_reading_progress(monkeypatch, tmp_path):
    monkeypatch.setattr(ass_renderer, "_get_video_resolution", lambda p: (1920, 1080))
    monkeypatch.setattr(ass_renderer, "auto_wrap_ass_file", lambda p: p)
    process = type("Process", (), {
        "stderr": io.StringIO("frame=1\n[h264_nvenc] Driver does not support NVENC API\n"),
        "wait": lambda self: 1, "poll": lambda self: 1,
    })()
    monkeypatch.setattr(ass_renderer.subprocess, "Popen", lambda *a, **kw: process)
    with pytest.raises(Exception, match="Driver does not support NVENC API"):
        ass_renderer.render_ass_video("in.mp4", ASRData([ASRDataSeg("hello", 0, 1000)]), str(tmp_path / "out.mp4"), "", SubtitleLayoutEnum.ONLY_ORIGINAL, use_hwaccel=False)


def test_probe_is_a_real_bounded_encode_and_caches_result(monkeypatch):
    ass_renderer._probe_encoder.cache_clear()
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 1, "", "Driver API mismatch")

    monkeypatch.setattr(ass_renderer.subprocess, "run", run)
    for _ in range(2):
        assert not ass_renderer._probe_encoder("ffmpeg", "h264_nvenc", 1, "driver")[0]
    assert len(calls) == 1
    assert "-frames:v" in calls[0][0]
    assert calls[0][1]["timeout"] <= 10


def test_nvenc_probe_uses_a_supported_frame_size(monkeypatch):
    """64x64 fails on the RTX 4050 even when the driver/API is compatible."""
    ass_renderer._probe_encoder.cache_clear()

    def run(cmd, **kwargs):
        source = cmd[cmd.index("-i") + 1]
        assert source == "color=s=256x256:r=1"
        assert cmd[cmd.index("-frames:v") + 1] == "1"
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(ass_renderer.subprocess, "run", run)
    try:
        assert ass_renderer._probe_encoder("ffmpeg", "h264_nvenc", 1, "driver")[0]
    finally:
        ass_renderer._probe_encoder.cache_clear()


def test_successful_probe_uses_nvenc_options_without_x264_crf(monkeypatch, tmp_path):
    captured = []
    monkeypatch.setattr(ass_renderer, "probe_hardware_encoder", lambda *a: (True, ""))
    monkeypatch.setattr(ass_renderer, "_get_video_resolution", lambda p: (1920, 1080))
    monkeypatch.setattr(ass_renderer, "auto_wrap_ass_file", lambda p: p)

    def launch(cmd, **kwargs):
        captured.append(cmd)
        return type("Process", (), {"stderr": io.StringIO(""), "wait": lambda self: 0})()

    monkeypatch.setattr(ass_renderer.subprocess, "Popen", launch)
    ass_renderer.render_ass_video("in.mp4", ASRData([ASRDataSeg("hello", 0, 1000)]),
                                 str(tmp_path / "out.mp4"), "", SubtitleLayoutEnum.ONLY_ORIGINAL)
    cmd = captured[0]
    assert cmd[cmd.index("-vcodec") + 1] == "h264_nvenc"
    assert "-crf" not in cmd and "-cq" in cmd
    assert cmd[cmd.index("-preset") + 1] == "p4"
