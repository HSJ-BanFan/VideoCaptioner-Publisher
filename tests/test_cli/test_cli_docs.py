"""The README command overview must match the registered CLI commands."""

import argparse
import re
from pathlib import Path

from videocaptioner.cli.main import build_parser

ROOT = Path(__file__).resolve().parents[2]


def test_readme_command_overview_matches_parser():
    registered_commands = {
        command
        for action in build_parser()._actions
        if isinstance(action, argparse._SubParsersAction)
        for command in action.choices
    }
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    overview = re.search(
        r"<summary>所有 CLI 命令一览</summary>\s*((?:\|[^\n]*\n)+)",
        readme,
    )
    assert overview is not None, "README.md: missing CLI command overview table"
    documented_commands = set(
        re.findall(r"^\|\s*`([^`]+)`\s*\|", overview.group(1), re.MULTILINE)
    )
    assert documented_commands == registered_commands, (
        "README.md CLI command overview mismatch: "
        f"missing={sorted(registered_commands - documented_commands)}, "
        f"unregistered={sorted(documented_commands - registered_commands)}"
    )
