"""Offline CLI regressions using local synthetic video and real encoders."""

import json
import shutil
import subprocess

import pytest

from videocaptioner.cli.main import main
from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg

FORMATS = ("srt", "vtt", "ass", "json", "v2.json")
MODES = ("ass", "rounded", "soft")


@pytest.fixture(scope="module")
def synthetic_video(tmp_path_factory):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and FFprobe are required for synthetic synthesis tests")
    video = tmp_path_factory.mktemp("synthesize") / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
            "color=c=0x2A4865:s=320x180:r=25:d=1",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video),
        ],
        check=True, capture_output=True, timeout=30,
    )
    return video


def _subtitle(tmp_path, format, windows):
    path = tmp_path / f"subtitle.{format}"
    data = ASRData([ASRDataSeg("Visible subtitle.", start, end) for start, end in windows])
    if format == "vtt":
        content = "WEBVTT\n\n" + data.to_srt().replace(",", ".")
    elif format == "v2.json":
        content = json.dumps({
            "schema_version": 2,
            "display_cues": [
                {"original_subtitle": cue.text, "start_time": cue.start_time, "end_time": cue.end_time}
                for cue in data.segments
            ],
        })
    elif format == "json":
        content = json.dumps(data.to_json())
    else:
        content = getattr(data, f"to_{format}")()
    path.write_text(content, encoding="utf-8")
    return path


def _cli(video, subtitle, destination, mode, quiet):
    args = [
        "synthesize", str(video), "-s", str(subtitle), "-o", str(destination),
        "--subtitle-mode", "soft" if mode == "soft" else "hard", "--no-hwaccel",
    ]
    if mode != "soft":
        args.extend(["--render-mode", mode])
    if quiet:
        args.append("--quiet")
    return main(args)


@pytest.mark.parametrize("format", FORMATS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("quiet", [False, True])
@pytest.mark.parametrize("windows,index,start,end", [
    ([(800, 200)], 1, 800, 200),
    ([(800, 800)], 1, 800, 800),
    ([(100, 500), (800, 200)], 2, 800, 200),
    ([(100, 500), (800, 800)], 2, 800, 800),
])
def test_invalid_cues_fail_without_creating_or_replacing_output(
    tmp_path, synthetic_video, capsys, format, mode, quiet, windows, index, start, end,
):
    subtitle = _subtitle(tmp_path, format, windows)
    destination = tmp_path / "new-directory" / "output.mp4"
    for existing in (False, True):
        if existing:
            destination.parent.mkdir()
            destination.write_bytes(b"previous output")
        result = _cli(synthetic_video, subtitle, destination, mode, quiet)
        captured = capsys.readouterr()
        assert result != 0, captured
        assert f"cue {index}" in captured.err
        assert f"start={start}" in captured.err
        assert f"end={end}" in captured.err
        assert "0 <= start < end" in captured.err
        assert "Done" not in captured.err
        assert captured.out == ""
        if existing:
            assert destination.read_bytes() == b"previous output"
        else:
            assert not destination.parent.exists()


@pytest.mark.parametrize("format", FORMATS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("quiet", [False, True])
def test_valid_cues_still_render_or_embed(
    tmp_path, synthetic_video, capsys, format, mode, quiet,
):
    subtitle = _subtitle(tmp_path, format, [(0, 500)])
    destination = tmp_path / "new-directory" / "output.mp4"
    assert _cli(synthetic_video, subtitle, destination, mode, quiet) == 0
    captured = capsys.readouterr()
    assert captured.out == (f"{destination}\n" if quiet else "")
    assert ("Done" in captured.err) == (not quiet)
    assert destination.is_file()
    if mode == "soft":
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(destination), "-map", "0:s:0", "-f", "srt", "-"],
            check=True, capture_output=True, text=True, encoding="utf-8", timeout=30,
        )
        assert "Visible subtitle." in result.stdout
    else:
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(destination), "-map", "0:v:0", "-f", "framemd5", "-"],
            check=True, capture_output=True, text=True, encoding="utf-8", timeout=30,
        )
        hashes = {line.rsplit(",", 1)[1] for line in result.stdout.splitlines() if not line.startswith("#")}
        assert len(hashes) > 1, "The static video must change while the subtitle is visible"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("start,end,diagnostic", [
    (-1, 500, "0 <= start < end"),
    (0, float("nan"), "finite"),
    (float("inf"), 500, "finite"),
    (0, float("-inf"), "finite"),
    (0, 10**400, "int too large"),
    ("invalid", 500, "real number"),
])
def test_json_timeline_errors_keep_cue_and_underlying_diagnostic(
    tmp_path, synthetic_video, capsys, mode, start, end, diagnostic,
):
    subtitle = tmp_path / "subtitle.json"
    subtitle.write_text(json.dumps({
        "1": {"original_subtitle": "Visible subtitle.", "start_time": start, "end_time": end},
    }), encoding="utf-8")
    destination = tmp_path / "new-directory" / "output.mp4"
    assert _cli(synthetic_video, subtitle, destination, mode, True) != 0
    captured = capsys.readouterr()
    assert "cue 1" in captured.err
    assert diagnostic in captured.err
    assert captured.out == ""
    assert not destination.parent.exists()


def test_subtitle_load_errors_keep_multiline_context(tmp_path, synthetic_video, capsys, monkeypatch):
    subtitle = tmp_path / "subtitle.srt"
    subtitle.touch()

    def fail_load(path):
        raise ValueError("Subtitle decoding failed\nline 7: invalid timestamp token")

    monkeypatch.setattr(ASRData, "from_subtitle_file", fail_load)
    destination = tmp_path / "new-directory" / "output.mp4"
    assert _cli(synthetic_video, subtitle, destination, "ass", True) != 0
    captured = capsys.readouterr()
    assert "Subtitle decoding failed" in captured.err
    assert "line 7: invalid timestamp token" in captured.err
    assert not destination.parent.exists()
