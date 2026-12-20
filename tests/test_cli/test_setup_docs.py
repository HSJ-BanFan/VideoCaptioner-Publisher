"""Installation and test instructions must resolve in this checkout."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = [
    "docs/guide/getting-started.md",
    "docs/dev/contributing.md",
    "docs/README.md",
    "docs/dev/asr-chunked-usage.md",
    "tests/README.md",
]


@pytest.mark.parametrize("relative_path", DOCS)
def test_documentation_local_file_links_exist(relative_path):
    document = ROOT / relative_path
    links = re.findall(r"\[[^\]]*\]\(([^)]+)\)", document.read_text(encoding="utf-8"))
    missing = []
    for link in links:
        url = urlsplit(link)
        if url.scheme or url.netloc or not url.path or url.path.startswith("/"):
            continue
        target = document.parent / unquote(url.path)
        if not target.exists():
            missing.append(link)
    assert not missing, f"{relative_path}: missing local targets {missing}"


@pytest.mark.parametrize("relative_path", DOCS)
def test_documentation_command_file_targets_exist(relative_path):
    content = (ROOT / relative_path).read_text(encoding="utf-8")
    targets = re.findall(r"pip install -r (\S+)|python(?:3\.\d+)? (\S+\.py)|chmod \+x (\S+)", content)
    targets = [target for group in targets for target in group if target]
    commands = re.findall(r"^uv run pytest (.+)$", content, re.MULTILINE)
    targets += [
        target.split("::", 1)[0]
        for command in commands
        for target in command.split()
        if target.startswith("tests/") and ".py" in target
    ]
    missing = [target for target in targets if not (ROOT / target).is_file()]
    assert not missing, f"{relative_path}: missing command targets {missing}"
