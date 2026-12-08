"""Independent offline contracts for the publishing adapter and persisted workflow."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from videocaptioner.cli.config import format_config
from videocaptioner.core.publish import (
    BiliupCliPublisher,
    atomic_save_json,
    read_json_object,
    reconcile_workspace,
    upload_workspace,
    validate_publish_plan,
    workspace_lock,
)

BVID = "BV1xx411c7mD"


@pytest.fixture(autouse=True)
def offline_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny_network(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Publishing regression tests must not access the network")

    monkeypatch.setattr(socket, "create_connection", deny_network)
    monkeypatch.setattr(socket.socket, "connect", deny_network)


@pytest.fixture
def publish_workspace(tmp_path: Path) -> tuple[Path, dict[str, Any], Path]:
    video = tmp_path / "synthetic.mp4"
    video.write_bytes(b"offline synthetic video placeholder")
    account = tmp_path / "synthetic-account.json"
    account.write_text("{}", encoding="utf-8")
    plan = {
        "schema_version": 1,
        "title": "Synthetic tutorial",
        "desc": "Offline publishing test",
        "tags": ["AI"],
        "tid": 17,
        "copyright": 1,
        "video_path": video.name,
        "is_only_self": 1,
        "source": "",
    }
    atomic_save_json(tmp_path / "publish_plan.json", plan)
    return tmp_path, plan, account


def completed(data: Any, command: list[str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(command or [], 0, json.dumps(data, ensure_ascii=False), "")


@pytest.mark.parametrize("key", ["voucher", "v_voucher"])
def test_challenge_credentials_do_not_enter_dry_run(
    publish_workspace: tuple[Path, dict[str, Any], Path], key: str
) -> None:
    directory, plan, account = publish_workspace
    publisher = BiliupCliPublisher()
    with pytest.raises(ValueError):
        publisher.upload(
            plan,
            cookie_file=account,
            workspace_dir=directory,
            extra_fields={key: "SYNTHETIC_VOUCHER_MARKER"},
        )


@pytest.mark.parametrize(
    "title", ["风控机制解析", "How captcha works", "The coding challenge", "验证码原理"]
)
def test_success_metadata_does_not_trigger_human_verification(
    publish_workspace: tuple[Path, dict[str, Any], Path], title: str
) -> None:
    directory, plan, account = publish_workspace

    def runner(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return completed({"code": 0, "data": {"aid": 123, "bvid": BVID, "title": title}}, command)

    result = BiliupCliPublisher(runner=runner).upload(
        plan, cookie_file=account, workspace_dir=directory, dry_run=False
    )
    assert result.status == "succeeded"
    assert (result.aid, result.bvid) == (123, BVID)


@pytest.mark.parametrize("bvid", ["BV1", "BV123", "BV1xx411c7mDxxx", "BV0xx411c7mD"])
def test_malformed_remote_identity_remains_uncertain(
    publish_workspace: tuple[Path, dict[str, Any], Path], bvid: str
) -> None:
    directory, plan, account = publish_workspace

    def runner(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return completed({"code": 0, "data": {"aid": 123, "bvid": bvid}}, command)

    result = BiliupCliPublisher(runner=runner).upload(
        plan, cookie_file=account, workspace_dir=directory, dry_run=False
    )
    assert result.status == "uncertain"
    assert result.retry_permitted is False


@pytest.mark.parametrize("tags", [["AI", "AI"], ["AI", " AI "]])
def test_duplicate_tags_are_rejected(
    publish_workspace: tuple[Path, dict[str, Any], Path], tags: list[str]
) -> None:
    directory, plan, _ = publish_workspace
    result = validate_publish_plan({**plan, "tags": tags}, workspace_dir=directory)
    assert result.ok is False
    assert any(item.field.startswith("tags") for item in result.violations)


@pytest.mark.parametrize(
    "extra_fields",
    [
        {"dynamic": "x" * 234},
        {"dtime": -1},
        {"tid_v2": -1},
        {"no_reprint": 2},
        {"cover": "unvalidated-image"},
        {"videos": [{"filename": "unvalidated-video"}]},
    ],
)
def test_extension_fields_cannot_override_release_fields(
    publish_workspace: tuple[Path, dict[str, Any], Path], extra_fields: dict[str, Any]
) -> None:
    directory, plan, account = publish_workspace
    with pytest.raises(ValueError):
        BiliupCliPublisher().build_upload_command(
            plan, cookie_file=account, workspace_dir=directory, extra_fields=extra_fields
        )


def test_config_display_does_not_expose_authenticated_proxy_credentials() -> None:
    proxy = "http://synthetic-user:SYNTHETIC_PROXY_PASSWORD@127.0.0.1:7897"
    rendered = format_config({"publish": {"bilibili": {"proxy": proxy}}})
    assert "SYNTHETIC_PROXY_PASSWORD" not in rendered
    assert "synthetic-user" not in rendered


def test_timeout_receipt_survives_restart_and_metadata_edits(
    publish_workspace: tuple[Path, dict[str, Any], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    directory, plan, account = publish_workspace
    calls = []
    original_open = Path.open

    def guarded_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path.resolve() == account.resolve():
            raise AssertionError("Publishing workflow must not open the account file")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)

    def interrupted(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        intent = read_json_object(directory / "publish_receipt.json")
        assert intent["status"] == "uncertain"
        assert intent["attempt_count"] == 1
        assert intent["attempt_title"] == plan["title"]
        raise subprocess.TimeoutExpired(command, 1)

    first = upload_workspace(
        directory, cookie_file=account, exec_upload=True,
        publisher=BiliupCliPublisher(runner=interrupted), clock=lambda: 1000.0,
    )
    assert first["status"] == "uncertain"
    assert len(calls) == 1
    atomic_save_json(directory / "publish_plan.json", {**plan, "title": "Edited after interruption"})

    def forbidden_retry(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Restart must not repeat the uncertain write")

    second = upload_workspace(
        directory, cookie_file=account, exec_upload=True,
        publisher=BiliupCliPublisher(runner=forbidden_retry),
    )
    assert second["status"] == "fenced"
    assert read_json_object(directory / "publish_receipt.json")["attempt_count"] == 1


def test_reconciliation_uses_original_attempt_after_plan_edit(
    publish_workspace: tuple[Path, dict[str, Any], Path]
) -> None:
    directory, plan, account = publish_workspace

    def interrupted(command: list[str], **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(command, 1)

    upload_workspace(
        directory, cookie_file=account, exec_upload=True,
        publisher=BiliupCliPublisher(runner=interrupted), clock=lambda: 1000.0,
    )
    atomic_save_json(directory / "publish_plan.json", {**plan, "title": "New editorial title"})
    calls = []

    def readback(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if "list" in command:
            return subprocess.CompletedProcess(command, 0, f"{BVID}\t{plan['title']}\tpublished\n", "")
        assert command[-2:] == ["show", BVID]
        return completed({"aid": 123, "bvid": BVID, "title": plan["title"], "ctime": 1000}, command)

    publisher = BiliupCliPublisher(runner=readback, min_interval_sec=0)
    result = reconcile_workspace(directory, cookie_file=account, publisher=publisher)
    assert result["status"] == "succeeded"
    assert len(calls) == 2
    receipt = read_json_object(directory / "publish_receipt.json")
    assert receipt["attempt_title"] == plan["title"]
    assert (receipt["aid"], receipt["bvid"]) == (123, BVID)
    assert upload_workspace(directory, cookie_file=account, exec_upload=True, publisher=publisher)["status"] == "already_succeeded"
    assert len(calls) == 2


def test_absent_remote_readback_does_not_reopen_upload(
    publish_workspace: tuple[Path, dict[str, Any], Path]
) -> None:
    directory, _, account = publish_workspace

    def interrupted(command: list[str], **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(command, 1)

    upload_workspace(
        directory, cookie_file=account, exec_upload=True,
        publisher=BiliupCliPublisher(runner=interrupted), clock=lambda: 1000.0,
    )
    reads = []

    def missing_archive(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert "list" in command
        reads.append(command)
        return completed([], command)

    publisher = BiliupCliPublisher(runner=missing_archive)
    result = reconcile_workspace(directory, cookie_file=account, publisher=publisher)
    assert result["status"] == "uncertain"
    assert result["remote_state"] == "not_found"
    assert upload_workspace(directory, cookie_file=account, exec_upload=True, publisher=publisher)["status"] == "fenced"
    assert len(reads) == 1


def test_workspace_lock_excludes_other_processes(tmp_path: Path) -> None:
    lock_path = tmp_path / "publish.lock"
    code = (
        "import sys\n"
        "from videocaptioner.core.publish import workspace_lock\n"
        "try:\n"
        "    with workspace_lock(sys.argv[1]):\n"
        "        sys.exit(3)\n"
        "except OSError:\n"
        "    print('lock-rejected')\n"
    )
    with workspace_lock(lock_path):
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-c", code, str(lock_path)],
            capture_output=True, text=True, timeout=15, check=False,
        )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "lock-rejected"
    with workspace_lock(lock_path):
        pass


def test_abrupt_process_exit_preserves_uncertain_receipt_and_releases_lock(
    publish_workspace: tuple[Path, dict[str, Any], Path]
) -> None:
    directory, _, account = publish_workspace
    code = (
        "import os, sys\n"
        "from videocaptioner.core.publish import BiliupCliPublisher, read_json_object, upload_workspace\n"
        "from pathlib import Path\n"
        "def terminate_after_intent(command, **kwargs):\n"
        "    receipt = read_json_object(Path(sys.argv[1]) / 'publish_receipt.json')\n"
        "    assert receipt['status'] == 'uncertain'\n"
        "    os._exit(17)\n"
        "upload_workspace(sys.argv[1], cookie_file=sys.argv[2], exec_upload=True,\n"
        "                 publisher=BiliupCliPublisher(runner=terminate_after_intent))\n"
    )
    process = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-c", code, str(directory), str(account)],
        capture_output=True, text=True, timeout=15, check=False,
    )
    assert process.returncode == 17, process.stderr
    receipt = read_json_object(directory / "publish_receipt.json")
    assert receipt["status"] == "uncertain"
    assert receipt["attempt_count"] == 1
    with workspace_lock(directory / ".publish.lock"):
        pass

    def forbidden_retry(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("An abruptly interrupted upload must not be repeated")

    restarted = upload_workspace(
        directory, cookie_file=account, exec_upload=True,
        publisher=BiliupCliPublisher(runner=forbidden_retry),
    )
    assert restarted["status"] == "fenced"


_GUARDED_CLI = r"""
import builtins
import importlib.abc
import io
import os
import socket
import subprocess
import sys
from pathlib import Path

class ForbiddenImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        forbidden = ('PyQt5', 'qfluentwidgets', 'modelscope', 'videocaptioner.ui', 'videocaptioner.core.asr')
        if any(fullname == item or fullname.startswith(item + '.') for item in forbidden):
            raise AssertionError('Publish CLI imported forbidden module: ' + fullname)
        return None

def forbid_transport(*args, **kwargs):
    raise AssertionError('Offline publish CLI must not invoke transport or subprocesses')

class ForbiddenProcess(subprocess.Popen):
    def __init__(self, *args, **kwargs):
        forbid_transport(*args, **kwargs)

account = Path(os.environ['REVIEW_ACCOUNT_REF']).resolve()
def guarded_open(original):
    def opened(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and Path(file).resolve() == account:
            raise AssertionError('Publish CLI opened its account reference')
        return original(file, *args, **kwargs)
    return opened

sys.meta_path.insert(0, ForbiddenImports())
socket.create_connection = forbid_transport
socket.socket.connect = forbid_transport
subprocess.run = forbid_transport
subprocess.Popen = ForbiddenProcess
builtins.open = guarded_open(builtins.open)
io.open = guarded_open(io.open)
from videocaptioner.cli.main import main
sys.exit(main(sys.argv[1:]))
"""


def test_real_cli_processes_use_json_and_avoid_gui_credentials_and_transport(tmp_path: Path) -> None:
    profile = tmp_path / "isolated-profile"
    profile.mkdir()
    account = tmp_path / "synthetic-account.json"
    account.write_text("SYNTHETIC_ACCOUNT_DO_NOT_READ", encoding="utf-8")
    video = tmp_path / "中文素材.mp4"
    video.write_bytes(b"offline synthetic media placeholder")
    directory = tmp_path / "发布工作区"
    config = tmp_path / "isolated-config.toml"
    config.write_text(
        f'[publish.bilibili]\ncookie_file = "{account.as_posix()}"\n', encoding="utf-8"
    )
    environment = {
        key: value for key, value in os.environ.items()
        if not key.startswith(("VIDEOCAPTIONER_", "OPENAI_", "ORCA_"))
    }
    environment.update({
        "HOME": str(profile), "USERPROFILE": str(profile),
        "APPDATA": str(profile), "LOCALAPPDATA": str(profile),
        "XDG_CONFIG_HOME": str(profile), "XDG_DATA_HOME": str(profile),
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        "REVIEW_ACCOUNT_REF": str(account),
    })

    def cli(arguments: list[str], expected_code: int) -> dict[str, Any]:
        process = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-c", _GUARDED_CLI, "publish", *arguments,
             "--config", str(config)],
            capture_output=True, text=True, encoding="utf-8", env=environment,
            timeout=15, check=False,
        )
        assert process.returncode == expected_code, process.stderr + process.stdout
        payload = json.loads(process.stdout)
        assert isinstance(payload, dict)
        assert "SYNTHETIC_ACCOUNT_DO_NOT_READ" not in process.stdout + process.stderr
        return payload

    assert cli(["init", str(video), "-o", str(directory), "--title", "中文联调样片"], 0)["plan_valid"]
    assert cli(["validate", str(directory)], 0)["status"] == "valid"
    private = cli(["upload", str(directory)], 0)
    assert private["status"] == "dry_run"
    assert private["is_only_self"] == 1
    assert str(account) not in json.dumps(private["command_preview"])
    public = cli(["upload", str(directory), "--confirm-public"], 0)
    assert public["status"] == "dry_run"
    assert public["is_only_self"] == 0
    assert cli(["status", str(directory)], 0)["status"] == "none"
    assert cli(["reconcile", str(directory), "--dry-run"], 3)["status"] == "no_receipt"
    assert cli(["validate", str(tmp_path / "missing-plan")], 3)["status"] == "missing_plan"
    assert cli(["upload", str(directory), "--exec", "--biliup-bin", "review-missing-biliup"], 4)["status"] == "missing_binary"
    bad_plan = tmp_path / "invalid_plan.json"
    bad_plan.write_text("[]", encoding="utf-8")
    assert cli(["validate", str(bad_plan)], 2)["status"] == "invalid_json"
