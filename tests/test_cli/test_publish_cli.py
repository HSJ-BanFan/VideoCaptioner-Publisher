"""CLI tests for 'videocaptioner publish' subcommands, config masking, and doctor checks."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from videocaptioner.cli import exit_codes as EXIT
from videocaptioner.cli.commands import download
from videocaptioner.cli.config import DEFAULTS, build_config, format_config
from videocaptioner.cli.main import build_parser, main
from videocaptioner.core.publish import init_publish_plan, validate_publish_plan


@pytest.mark.parametrize("extension", ["jpg", "jpeg", "png", "webp"])
def test_publish_init_discovers_exact_stem_sidecars(tmp_path, capsys, extension):
    video = tmp_path / "talk.v1.mp4"
    video.write_bytes(b"offline-video")
    video.with_suffix(".info.json").write_text(json.dumps({
        "title": "Metadata title", "uploader": "Example author",
        "webpage_url": "https://example.invalid/watch?v=123&si=tracking",
        "description": "Original description", "tags": ["Original tag"],
    }), encoding="utf-8")
    cover = video.with_suffix(f".{extension}")
    cover.write_bytes(b"offline-cover")
    (tmp_path / "frame_135.852s.png").write_bytes(b"screenshot")
    assert main(["publish", "init", str(video), "-o", str(tmp_path / "release")]) == EXIT.SUCCESS
    result = json.loads(capsys.readouterr().out)
    plan_file = Path(result["plan_path"])
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    assert plan["title"] == "Metadata title"
    assert plan["source"] == "https://example.invalid/watch?v=123"
    assert plan["copyright"] == 2
    assert "Example author" in plan["desc"]
    assert plan["tags"] == ["中文配音"]
    assert (plan_file.parent / plan["cover"]).resolve() == cover


def test_publish_init_explicit_overrides_win_over_sidecars(tmp_path, capsys):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    video.with_suffix(".info.json").write_text('{"title":"Auto","webpage_url":"https://example.invalid/auto"}', encoding="utf-8")
    video.with_suffix(".jpg").write_bytes(b"auto-cover")
    metadata = tmp_path / "override.json"
    metadata.write_text('{"title":"Explicit metadata"}', encoding="utf-8")
    cover = tmp_path / "override.png"
    cover.write_bytes(b"explicit-cover")
    assert main(["publish", "init", str(video), "--metadata-file", str(metadata),
                 "--cover", str(cover), "--title", "My title", "--desc", "My description",
                 "--tags", "AI,Video", "--copyright", "1"]) == EXIT.SUCCESS
    result = json.loads(capsys.readouterr().out)
    plan_file = Path(result["plan_path"])
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    assert plan["title"] == "My title"
    assert plan["desc"] == "My description"
    assert plan["tags"] == ["AI", "Video"]
    assert plan["copyright"] == 1
    assert plan["source"] == ""
    assert (plan_file.parent / plan["cover"]).resolve() == cover


def test_publish_init_explicit_original_copyright_is_preserved_with_auto_metadata(tmp_path, capsys):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    video.with_suffix(".info.json").write_text('{"webpage_url":"https://example.invalid/auto"}', encoding="utf-8")
    assert main(["publish", "init", str(video), "--copyright", "1"]) == EXIT.SUCCESS
    result = json.loads(capsys.readouterr().out)
    plan = json.loads(Path(result["plan_path"]).read_text(encoding="utf-8"))
    assert plan["copyright"] == 1
    assert plan["source"] == ""
    assert plan["desc"] == ""
    assert plan["cover"] is None


def test_publish_init_ignores_unrelated_and_generic_source_assets(tmp_path, capsys):
    video = tmp_path / "talk.v1.mp4"
    video.write_bytes(b"video")
    for name in ("frame_135.852s.png", "source.jpg", "talk.jpg", "other.webp"):
        (tmp_path / name).write_bytes(b"unrelated")
    (tmp_path / "source.info.json").write_text('{"title":"Unrelated"}', encoding="utf-8")
    video.with_suffix(".info.json").mkdir()
    assert main(["publish", "init", str(video)]) == EXIT.SUCCESS
    result = json.loads(capsys.readouterr().out)
    plan = json.loads(Path(result["plan_path"]).read_text(encoding="utf-8"))
    assert plan["title"] == "talk.v1"
    assert plan["copyright"] == 1
    assert plan["cover"] is None


def test_publish_init_prefers_jpeg_and_preserves_edited_plan_with_broken_metadata(tmp_path, capsys):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    video.with_suffix(".jpg").write_bytes(b"jpg")
    video.with_suffix(".webp").write_bytes(b"webp")
    assert main(["publish", "init", str(video)]) == EXIT.SUCCESS
    result = json.loads(capsys.readouterr().out)
    plan_file = Path(result["plan_path"])
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    assert plan["cover"].endswith("clip.jpg")
    plan["title"] = "Human edit"
    plan_file.write_text(json.dumps(plan), encoding="utf-8")
    video.with_suffix(".info.json").write_text("broken json", encoding="utf-8")
    assert main(["publish", "init", str(video)]) == EXIT.SUCCESS
    assert json.loads(capsys.readouterr().out)["preserved"] is True
    assert json.loads(plan_file.read_text(encoding="utf-8")) == plan


def test_publish_help_and_parser_surface(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "publish" in capsys.readouterr().out

    with pytest.raises(SystemExit) as exc:
        main(["publish", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for action in ("init", "validate", "upload", "reconcile", "status"):
        assert action in out

    parser = build_parser()
    args = parser.parse_args(
        [
            "publish",
            "upload",
            "release/publish_plan.json",
            "--cookie-file",
            "cookies.json",
            "--exec",
            "--confirm-public",
            "--allow-retry",
            "--line",
            "bda2",
            "--limit",
            "4",
        ]
    )
    assert args.command == "publish"
    assert args.publish_action == "upload"
    assert args.exec is True
    assert args.confirm_public is True
    assert args.allow_retry is True
    assert args.line == "bda2"
    assert args.limit == 4


def test_followup_parser_and_offline_default(tmp_path: Path, capsys):
    plan = tmp_path / "publish_plan.json"
    plan.write_text(json.dumps({"title": "演示", "desc": "简介"}), encoding="utf-8")
    assert main(["publish", "followup", str(tmp_path), "--once", "--budget-seconds", "20", "--json"]) == EXIT.SUCCESS
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "dry_run"
    assert not (tmp_path / "publish_receipt.json").exists()


def test_cli_init_validate_dry_run_status_end_to_end(tmp_path: Path):
    # Qt tests can import PyQt5 during collection; check the CLI in its own interpreter.
    code = r'''
import json
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from videocaptioner.cli import exit_codes as EXIT
from videocaptioner.cli.main import main

tmp_path = Path(sys.argv[1])
config_file = tmp_path / "config.toml"
config_file.write_text("", encoding="utf-8")

def run(args):
    with redirect_stdout(StringIO()) as output:
        rc = main([*args, "--config", str(config_file)])
    return rc, json.loads(output.getvalue())

def check():
    video = tmp_path / "dubbed_sample.mp4"
    video.write_bytes(b"synthetic-mp4-bytes")
    ws = tmp_path / "release"

    rc_init, init_out = run(
        [
            "publish",
            "init",
            str(video),
            "-o",
            str(ws),
            "--title",
            "CLI 联调测试视频",
            "--copyright",
            "1",
            "--desc",
            "离线验证成片",
            "--tags",
            "开源,中文配音",
        ]
    )
    assert rc_init == EXIT.SUCCESS
    assert init_out["ok"] is True
    assert init_out["written"] is True

    rc_val, val_out = run(["publish", "validate", str(ws)])
    assert rc_val == EXIT.SUCCESS
    assert val_out["ok"] is True
    assert val_out["status"] == "valid"

    rc_dry, dry_out = run(["publish", "upload", str(ws)])
    assert rc_dry == EXIT.SUCCESS
    assert dry_out["ok"] is True
    assert dry_out["status"] == "dry_run"
    assert dry_out["is_only_self"] == 1
    assert "--is-only-self" in dry_out["command_preview"]

    rc_pub_dry, pub_dry_out = run(["publish", "upload", str(ws), "--confirm-public"])
    assert rc_pub_dry == EXIT.SUCCESS
    assert pub_dry_out["ok"] is True
    assert pub_dry_out["status"] == "dry_run"
    assert pub_dry_out["is_only_self"] == 0

    rc_status, status_out = run(["publish", "status", str(ws)])
    assert rc_status == EXIT.SUCCESS
    assert status_out["ok"] is True
    assert status_out["status"] == "none"

    # Publish CLI must stay GUI-free and ASR-free.
    assert "PyQt5" not in sys.modules
    assert "videocaptioner.ui.main" not in sys.modules

check()
'''
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "VIDEOCAPTIONER_APPDATA_PATH": str(tmp_path / "appdata")},
        capture_output=True, text=True, encoding="utf-8", timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_cli_exit_codes_for_missing_files_cookie_and_binary(tmp_path: Path, capsys):
    # Missing plan -> FILE_NOT_FOUND
    rc_missing = main(["publish", "validate", str(tmp_path / "missing_dir")])
    assert rc_missing == EXIT.FILE_NOT_FOUND
    assert json.loads(capsys.readouterr().out)["status"] == "missing_plan"

    # Missing receipt on reconcile -> FILE_NOT_FOUND
    rc_no_rec = main(["publish", "reconcile", str(tmp_path / "missing_dir"), "--dry-run"])
    assert rc_no_rec == EXIT.FILE_NOT_FOUND
    assert json.loads(capsys.readouterr().out)["status"] == "no_receipt"

    # Missing biliup binary on --exec -> DEPENDENCY_MISSING
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"mp4")
    ws = tmp_path / "ws"
    assert main(["publish", "init", str(video), "-o", str(ws), "--copyright", "1", "--title", "测试"]) == EXIT.SUCCESS
    capsys.readouterr()

    rc_nobin = main(["publish", "upload", str(ws), "--exec", "--biliup-bin", "nonexistent_biliup_binary_xyz"])
    assert rc_nobin == EXIT.DEPENDENCY_MISSING
    assert json.loads(capsys.readouterr().out)["status"] == "missing_binary"

    # Missing cookie file when binary exists -> USAGE_ERROR
    fake_bin = tmp_path / "fake_biliup.exe"
    fake_bin.write_text("", encoding="utf-8")
    rc_nocookie = main(
        ["publish", "upload", str(ws), "--exec", "--biliup-bin", str(fake_bin), "--cookie-file", ""]
    )
    assert rc_nocookie == EXIT.USAGE_ERROR
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "blocked"
    assert any(v["code"] == "cookie_file_missing" for v in out["violations"])


def test_config_masks_cookie_file_and_doctor_redacts_cookie_path(tmp_path: Path, capsys):
    secret_cookie = tmp_path / "private_cookies.json"
    secret_cookie.write_text("{}", encoding="utf-8")

    assert DEFAULTS["publish"]["bilibili"]["executable"] == "biliup"
    proxy_url = "http://proxy_user:proxy_pass@proxy.example.invalid:8080"
    cfg = build_config(
        cli_overrides={
            "publish": {
                "bilibili": {
                    "cookie_file": str(secret_cookie),
                    "proxy": proxy_url,
                }
            }
        }
    )
    formatted = format_config(cfg)
    assert "private_cookies.json" not in formatted
    assert "cookie_file = [REDACTED]" in formatted
    assert "proxy_user" not in formatted
    assert "proxy_pass" not in formatted
    assert "proxy = http://[REDACTED]@proxy.example.invalid:8080" in formatted
    # Underlying configured proxy value must remain unaltered.
    assert cfg["publish"]["bilibili"]["proxy"] == proxy_url

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f'[publish.bilibili]\ncookie_file = "{secret_cookie.as_posix()}"\n',
        encoding="utf-8",
    )
    rc = main(["doctor", "--config", str(cfg_file), "--json"])
    assert rc in (EXIT.SUCCESS, EXIT.DEPENDENCY_MISSING)
    doctor_out = capsys.readouterr().out
    assert "private_cookies.json" not in doctor_out
    data = json.loads(doctor_out)
    names = {c["name"]: c for c in data["checks"]}
    assert "publish.biliup" in names
    assert names["publish.cookie_file"]["status"] == "ok"


def test_public_url_query_words_are_preserved_in_download_and_publish(tmp_path):
    public = "https://example.invalid/watch?v=public&author=public&design=public"
    assert download._public_metadata({"original_url": public})["original_url"] == public
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    video.with_suffix(".info.json").write_text(json.dumps({"original_url": public}), encoding="utf-8")
    result = init_publish_plan(video)
    assert json.loads(Path(result["plan_path"]).read_text(encoding="utf-8"))["source"] == public



@pytest.mark.parametrize("key", [
    "token", "AUTH", "sig", "signature", "key", "api_key", "apikey", "secret",
    "password", "passwd", "cookie", "access_token", "session", "voucher", "h",
    "authorization", "csrf", "session_id", "credential", "client_secret", "%74oken",
    "x-signature", "auth_code", "oauth_token",
])
def test_publish_source_removes_private_query_keys(tmp_path, key):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    video.with_suffix(".info.json").write_text(json.dumps({
        "webpage_url": f"https://user:pass@example.invalid:8443/watch?v=public&{key}=private&si=track",
    }), encoding="utf-8")
    result = init_publish_plan(video)
    plan = json.loads(Path(result["plan_path"]).read_text(encoding="utf-8"))
    assert plan["source"] == "https://example.invalid:8443/watch?v=public"
    assert "private" not in json.dumps(plan)
    assert "user:pass" not in json.dumps(plan)



@pytest.mark.parametrize("metadata_arg", ["", "   "])
def test_publish_blank_metadata_disables_discovery(tmp_path, capsys, metadata_arg):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    video.with_suffix(".info.json").write_text('{"title":"Do not use"}', encoding="utf-8")
    assert main(["publish", "init", str(video), "--metadata-file", metadata_arg]) == EXIT.SUCCESS
    result = json.loads(capsys.readouterr().out)
    plan = json.loads(Path(result["plan_path"]).read_text(encoding="utf-8"))
    assert plan["title"] == "clip"



@pytest.mark.parametrize("content", ["broken json", "[]"])
def test_publish_corrupt_auto_metadata_warns_without_blocking(tmp_path, capsys, content):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    video.with_suffix(".info.json").write_text(content, encoding="utf-8")
    assert main(["publish", "init", str(video)]) == EXIT.SUCCESS
    result = json.loads(capsys.readouterr().out)
    assert any(warning["code"] == "metadata_unreadable" for warning in result["warnings"])
    plan = json.loads(Path(result["plan_path"]).read_text(encoding="utf-8"))
    assert plan["title"] == "clip"
    assert plan["source"] == ""



@pytest.mark.parametrize("preserved", [False, True])
@pytest.mark.parametrize("invalid", ["missing", "broken", "non_object"])
def test_publish_explicit_metadata_is_strict_even_when_plan_exists(tmp_path, preserved, invalid):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    if preserved:
        init_publish_plan(video)
    metadata = tmp_path / "explicit.json"
    if invalid != "missing":
        metadata.write_text("broken" if invalid == "broken" else "[]", encoding="utf-8")
    with pytest.raises(FileNotFoundError if invalid == "missing" else ValueError):
        init_publish_plan(video, metadata_file=metadata)
    if not preserved:
        assert not (tmp_path / 'clip.publish').exists()



def test_auto_metadata_read_error_warns_and_preserved_plan_avoids_read(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    metadata = video.with_suffix(".info.json")
    metadata.write_text("{}", encoding="utf-8")
    read_text = Path.read_text

    def unavailable(path, *args, **kwargs):
        if path == metadata:
            raise OSError("Offline unreadable metadata")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", unavailable)
    result = init_publish_plan(video)
    assert any(item["code"] == "metadata_unreadable" for item in result["warnings"])
    plan = Path(result["plan_path"])
    edited = json.loads(plan.read_text(encoding="utf-8"))
    edited["title"] = "Human edit"
    plan.write_text(json.dumps(edited), encoding="utf-8")
    assert init_publish_plan(video)["preserved"] is True
    assert json.loads(plan.read_text(encoding="utf-8")) == edited
    with pytest.raises(OSError):
        init_publish_plan(video, metadata_file=metadata)



def test_publish_explicit_metadata_path_expands_home_and_fails_in_cli(tmp_path, monkeypatch, capsys):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    metadata = tmp_path / "metadata.json"
    metadata.write_text('{"title":"Explicit title"}', encoding="utf-8")
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    assert main(["publish", "init", str(video), "--metadata-file", "  ~/metadata.json  "]) == EXIT.SUCCESS
    result = json.loads(capsys.readouterr().out)
    plan_path = Path(result["plan_path"])
    assert json.loads(plan_path.read_text(encoding="utf-8"))["title"] == "Explicit title"
    before = plan_path.read_bytes()
    assert main(["publish", "init", str(video), "--metadata-file", str(tmp_path / "missing.json")]) == EXIT.FILE_NOT_FOUND
    assert json.loads(capsys.readouterr().out)["status"] == "file_not_found"
    assert plan_path.read_bytes() == before



def test_original_copyright_keeps_explicit_source(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    video.with_suffix(".info.json").write_text('{"webpage_url":"https://example.invalid/auto"}', encoding="utf-8")
    result = init_publish_plan(video, copyright_type=1, source="https://example.invalid/explicit")
    assert json.loads(Path(result["plan_path"]).read_text(encoding="utf-8"))["source"] == "https://example.invalid/explicit"


@pytest.mark.parametrize('source,invalid,tracking', [
    ('https://[bad', True, False),
    ('https://user:pass@example.com/watch', True, False),
    ('https://example.com/v?t=10', False, True),
])
def test_explicit_source_preserved_for_validation(tmp_path, capsys, source, invalid, tracking):
    video = tmp_path / 'clip.mp4'
    video.write_bytes(b'video')
    assert main(['publish', 'init', str(video), '--source', f'  {source}  ']) == EXIT.SUCCESS
    result = json.loads(capsys.readouterr().out)
    plan = json.loads(Path(result['plan_path']).read_text(encoding='utf-8'))
    assert plan['source'] == source
    assert plan['copyright'] == 2
    validation = validate_publish_plan(plan, workspace_dir=Path(result['workspace']))
    assert ('source_url' in {item.code for item in validation.violations}) is invalid
    assert ('source_tracking' in {item.code for item in validation.warnings}) is tracking


def test_explicit_cover_trims_whitespace(tmp_path):
    video = tmp_path / 'clip.mp4'
    video.write_bytes(b'video')
    cover = video.with_suffix('.png')
    cover.write_bytes(b'cover')
    result = init_publish_plan(video, cover=f'  {cover}  ')
    plan = json.loads(Path(result['plan_path']).read_text(encoding='utf-8'))
    assert (Path(result['workspace']) / plan['cover']).resolve() == cover


def test_publish_init_unlistable_cover_directory(tmp_path, monkeypatch):
    video = tmp_path / 'clip.mp4'
    video.write_bytes(b'video')

    def denied(path):
        raise PermissionError('Offline listing denied')

    monkeypatch.setattr(Path, 'iterdir', denied)
    result = init_publish_plan(video)
    assert Path(result['plan_path']).is_file()
