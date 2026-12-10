"""Frozen CLI commands must discover bundled tools without a system installation."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("bundled_tools", [True, False])
def test_frozen_doctor_initializes_tool_paths(tmp_path: Path, bundled_tools: bool):
    runtime = tmp_path / "_internal"
    bin_dir = runtime / "resource" / "bin"
    bin_dir.mkdir(parents=True)
    if bundled_tools:
        for name in ("ffmpeg", "ffprobe"):
            tool = bin_dir / (f"{name}.exe" if os.name == "nt" else name)
            tool.write_text("#!/bin/sh\necho bundled-tool\n", encoding="utf-8")
            tool.chmod(0o755)

    config = tmp_path / "config.toml"
    config.write_text("", encoding="utf-8")
    env = os.environ.copy()
    env.update({
        "PATH": str(tmp_path),
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
        "WIN_PD_OVERRIDE_LOCAL_APPDATA": str(tmp_path / "localappdata"),
        "VIDEOCAPTIONER_APPDATA_PATH": str(tmp_path / "appdata"),
        "VIDEOCAPTIONER_LLM_API_KEY": "",
        "VIDEOCAPTIONER_TTS_API_KEY": "",
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
    })
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.frozen = True; sys._MEIPASS = sys.argv[1]; "
         "from videocaptioner.cli.main import main; "
         "sys.exit(main(['doctor', '--config', sys.argv[2], '--json']))",
         str(runtime), str(config)],
        env=env, cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", check=False,
    )
    checks = {item["name"]: item for item in json.loads(result.stdout)["checks"]}
    for name in ("ffmpeg", "ffprobe"):
        assert checks[name]["status"] == ("ok" if bundled_tools else "error"), checks[name]
        if bundled_tools:
            assert str(bin_dir) in checks[name]["message"]
    assert result.returncode == (0 if bundled_tools else 4), result.stderr
