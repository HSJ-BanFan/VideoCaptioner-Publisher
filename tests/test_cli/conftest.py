from pathlib import Path

import pytest

from videocaptioner.cli import exit_codes as EXIT


@pytest.fixture
def offline_process(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"source-video")
    calls = []

    def write_output(args, config):
        calls.append(args)
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello.\n", encoding="utf-8")
        return EXIT.SUCCESS

    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda *a, **kw: True)
    monkeypatch.setattr("videocaptioner.cli.validators.validate_dubbing", lambda *a, **kw: True)
    for command in ("transcribe", "subtitle", "synthesize", "dub"):
        monkeypatch.setattr(f"videocaptioner.cli.commands.{command}.run", write_output)
    return video, calls
