"""Unit tests for videocaptioner.core.publish (offline, no network, no real cookies)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from videocaptioner.core.publish import (
    BiliupCliPublisher,
    HumanVerificationRequiredError,
    init_publish_plan,
    reconcile_workspace,
    status_workspace,
    upload_workspace,
    validate_publish_plan,
    validate_workspace,
)

SAMPLE_BVID = "BV1xx411c7mD"
SAMPLE_BVID_2 = "BV1yy411c7mE"


def _make_video(tmp_path: Path, name: str = "sample.mp4", content: bytes = b"fake-mp4-data") -> Path:
    path = tmp_path / name
    path.write_bytes(content)
    return path


def _make_cookie_ref(tmp_path: Path, name: str = "acct_a.json") -> Path:
    path = tmp_path / name
    # Synthetic marker; production code must never open or read this file.
    path.write_text('{"SESSDATA": "SYNTHETIC_SECRET_DO_NOT_READ", "bili_jct": "SYNTHETIC_CSRF"}', encoding="utf-8")
    return path


def _valid_plan(video_ref: str, *, copyright_type: int = 2) -> dict:
    plan = {
        "schema_version": 1,
        "title": "开源项目实测：本地翻译与配音流程",
        "desc": "【转载声明】本视频转载自 https://www.youtube.com/watch?v=F3lL98Pj90o，中文翻译与配音。",
        "source": "https://www.youtube.com/watch?v=F3lL98Pj90o",
        "copyright": copyright_type,
        "tid": 171,
        "tid_v2": None,
        "human_type2": None,
        "tags": ["开源", "中文配音"],
        "dynamic": "",
        "no_reprint": 0,
        "dtime": None,
        "is_only_self": 1,
        "video_path": video_ref,
        "cover": None,
    }
    if copyright_type == 1:
        plan["source"] = ""
        plan["desc"] = "原创技术演示视频。"
    return plan


class TestValidators:
    def test_valid_reprint_and_original_plans(self, tmp_path: Path):
        video = _make_video(tmp_path)
        res_reprint = validate_publish_plan(_valid_plan(video.name, copyright_type=2), workspace_dir=tmp_path)
        assert res_reprint.ok, res_reprint.violations
        assert not res_reprint.warnings

        res_orig = validate_publish_plan(_valid_plan(video.name, copyright_type=1), workspace_dir=tmp_path)
        assert res_orig.ok, res_orig.violations

    def test_mobile_truncation_and_tracking_param_warnings(self, tmp_path: Path):
        video = _make_video(tmp_path)
        plan = _valid_plan(video.name)
        plan["title"] = "这是一段明显超过三十八个字符的标题用来测试移动端截断提醒机制是否会稳定触发警告信息提示"
        plan["source"] = "https://www.youtube.com/watch?v=F3lL98Pj90o&si=track123&t=42"
        res = validate_publish_plan(plan, workspace_dir=tmp_path)
        assert res.ok
        warning_codes = {w.code for w in res.warnings}
        assert "mobile_truncation" in warning_codes
        assert "source_tracking" in warning_codes

    def test_no_false_positive_on_normal_words_and_channel_handles(self, tmp_path: Path):
        video = _make_video(tmp_path)
        plan = _valid_plan(video.name)
        plan["title"] = "Fast task-benchmark & disk-storage review"
        plan["source"] = "https://www.youtube.com/@ExampleChannel/videos"
        plan["desc"] = "【转载声明】原频道 https://www.youtube.com/@ExampleChannel"
        res = validate_publish_plan(plan, workspace_dir=tmp_path)
        assert res.ok, res.violations

    def test_rejects_sensitive_data_placeholders_and_bad_tags(self, tmp_path: Path):
        video = _make_video(tmp_path)
        plan = _valid_plan(video.name)
        plan["title"] = "TODO: replace title"
        plan["desc"] = "【转载声明】来自 C:\\Users\\alice\\video.mp4"
        plan["tags"] = ["AI", " ai ", "tag,comma"]
        res = validate_publish_plan(plan, workspace_dir=tmp_path)
        assert not res.ok
        codes = {v.code for v in res.violations}
        assert "unresolved_placeholder" in codes
        assert "sensitive_data" in codes
        assert "tag_duplicate" in codes
        assert "tag_format" in codes

    def test_rejects_credential_file_as_media_asset(self, tmp_path: Path):
        fake_cookie = tmp_path / "cookies.mp4"
        fake_cookie.write_bytes(b"abc")
        plan = _valid_plan(fake_cookie.name, copyright_type=1)
        res = validate_publish_plan(plan, workspace_dir=tmp_path)
        assert not res.ok
        assert any(v.code == "sensitive_data" and v.field == "video_path" for v in res.violations)

    def test_cover_size_and_format_checks(self, tmp_path: Path):
        video = _make_video(tmp_path)
        bad_cover = tmp_path / "cover.gif"
        bad_cover.write_bytes(b"GIF89a")
        plan = _valid_plan(video.name, copyright_type=1)
        plan["cover"] = bad_cover.name
        res = validate_publish_plan(plan, workspace_dir=tmp_path)
        assert not res.ok
        assert any(v.code == "cover_format" for v in res.violations)

        ok_cover = tmp_path / "cover.jpg"
        ok_cover.write_bytes(b"\xff\xd8\xff\xd9")
        plan["cover"] = ok_cover.name
        res2 = validate_publish_plan(plan, workspace_dir=tmp_path)
        assert res2.ok, res2.violations


class TestBiliupAdapter:
    def test_dry_run_command_redacts_cookie_cover_proxy_and_directory(self, tmp_path: Path):
        video = _make_video(tmp_path, "final_dub.mp4")
        cover = tmp_path / "thumb.jpg"
        cover.write_bytes(b"\xff\xd8\xff\xd9")
        cookie = _make_cookie_ref(tmp_path)
        plan = _valid_plan(video.name)
        plan["cover"] = cover.name
        plan["human_type2"] = 1002

        called = []
        adapter = BiliupCliPublisher(
            "biliup",
            proxy="http://user:pass@127.0.0.1:7897",
            runner=lambda *a, **kw: called.append((a, kw)),
            min_interval_sec=0,
        )
        result = adapter.upload(plan, cookie_file=cookie, workspace_dir=tmp_path, is_only_self=1, dry_run=True)
        assert result.status == "dry_run"
        assert not called
        joined = " ".join(result.command)
        assert str(cookie) not in joined
        assert "user:pass" not in joined
        assert str(tmp_path) not in joined
        assert "final_dub.mp4" in result.command
        assert "--is-only-self" in result.command
        idx = result.command.index("--is-only-self")
        assert result.command[idx + 1] == "1"
        ef_idx = result.command.index("--extra-fields")
        assert json.loads(result.command[ef_idx + 1]) == {"human_type2": 1002, "is_only_self": 1}

    def test_upload_parses_rust_prefixed_json_success(self, tmp_path: Path):
        video = _make_video(tmp_path)
        cookie = _make_cookie_ref(tmp_path)
        plan = _valid_plan(video.name)

        def fake_runner(cmd, **kwargs):
            stdout = (
                "2026-12-08T10:00:00Z INFO biliup: uploading...\n"
                f'{{"code": 0, "data": {{"aid": 987654321, "bvid": "{SAMPLE_BVID}"}}}}\n'
            )
            return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

        adapter = BiliupCliPublisher("biliup", runner=fake_runner, min_interval_sec=0)
        res = adapter.upload(plan, cookie_file=cookie, workspace_dir=tmp_path, is_only_self=1, dry_run=False)
        assert res.status == "succeeded"
        assert res.aid == 987654321
        assert res.bvid == SAMPLE_BVID

    def test_upload_timeout_and_nonzero_exit_become_uncertain_without_leaking_stderr(self, tmp_path: Path):
        video = _make_video(tmp_path)
        cookie = _make_cookie_ref(tmp_path)
        plan = _valid_plan(video.name)

        def timeout_runner(cmd, **_kwargs):
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=5)

        adapter1 = BiliupCliPublisher("biliup", runner=timeout_runner, min_interval_sec=0)
        r1 = adapter1.upload(plan, cookie_file=cookie, workspace_dir=tmp_path, dry_run=False)
        assert r1.status == "uncertain"
        assert str(cookie) not in (r1.reason or "")

        def err_runner(_cmd, **_kwargs):
            return SimpleNamespace(returncode=1, stdout="", stderr="SESSDATA=LEAKED_TOKEN internal panic")

        adapter2 = BiliupCliPublisher("biliup", runner=err_runner, min_interval_sec=0)
        r2 = adapter2.upload(plan, cookie_file=cookie, workspace_dir=tmp_path, dry_run=False)
        assert r2.status == "uncertain"
        assert "LEAKED_TOKEN" not in (r2.reason or "")
        assert "SESSDATA" not in (r2.reason or "")

    def test_upload_challenge_raises_human_verification(self, tmp_path: Path):
        video = _make_video(tmp_path)
        cookie = _make_cookie_ref(tmp_path)
        plan = _valid_plan(video.name)

        def challenge_runner(_cmd, **_kwargs):
            return SimpleNamespace(
                returncode=1,
                stdout='{"code": -352, "message": "风控校验", "data": {"v_voucher": "voucher_secret"}}',
                stderr="",
            )

        adapter = BiliupCliPublisher("biliup", runner=challenge_runner, min_interval_sec=0)
        with pytest.raises(HumanVerificationRequiredError) as exc_info:
            adapter.upload(plan, cookie_file=cookie, workspace_dir=tmp_path, dry_run=False)
        assert "voucher_secret" not in str(exc_info.value)

    def test_reconcile_tsv_list_with_show_enrichment_and_ambiguous_fence(self, tmp_path: Path):
        cookie = _make_cookie_ref(tmp_path)
        calls: list[list[str]] = []

        def unique_runner(cmd, **_kwargs):
            calls.append(list(cmd))
            if "list" in cmd:
                return SimpleNamespace(returncode=0, stdout=f"{SAMPLE_BVID}\t测试视频标题\t进行中\n", stderr="")
            if "show" in cmd:
                return SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps(
                        {
                            "code": 0,
                            "data": {
                                "Archive": {
                                    "aid": 555666,
                                    "bvid": SAMPLE_BVID,
                                    "title": "测试视频标题",
                                    "source": "https://www.youtube.com/watch?v=F3lL98Pj90o",
                                    "ctime": 1_800_000_050,
                                }
                            },
                        }
                    ),
                    stderr="",
                )
            raise AssertionError(f"Unexpected command: {cmd}")

        adapter = BiliupCliPublisher("biliup", runner=unique_runner, min_interval_sec=0)
        recovered = adapter.reconcile(
            "测试视频标题",
            cookie_file=cookie,
            source_url="https://www.youtube.com/watch?v=F3lL98Pj90o",
            since_unix=1_800_000_000,
        )
        assert recovered.status == "succeeded"
        assert recovered.aid == 555666
        assert recovered.bvid == SAMPLE_BVID
        assert recovered.remote_state == "found_unique"
        assert any("show" in c for c in calls)

        def ambiguous_runner(_cmd, **_kwargs):
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(
                    {
                        "code": 0,
                        "data": {
                            "archives": [
                                {"aid": 101, "bvid": SAMPLE_BVID, "title": "重复标题", "ctime": 1_800_000_010},
                                {"aid": 102, "bvid": SAMPLE_BVID_2, "title": "重复标题", "ctime": 1_800_000_020},
                            ]
                        },
                    }
                ),
                stderr="",
            )

        adapter2 = BiliupCliPublisher("biliup", runner=ambiguous_runner, min_interval_sec=0)
        amb = adapter2.reconcile("重复标题", cookie_file=cookie, since_unix=1_800_000_000)
        assert amb.status == "uncertain"
        assert amb.remote_state == "ambiguous"
        assert amb.matched_count == 2
        assert amb.retry_permitted is False


class TestWorkflowEndToEnd:
    def test_init_preserves_edits_and_cleans_metadata_source(self, tmp_path: Path):
        video = _make_video(tmp_path, "wayfinder_dub.mp4")
        meta = tmp_path / "wayfinder.info.json"
        meta.write_text(
            json.dumps(
                {
                    "title": "Wayfinder Review",
                    "webpage_url": "https://www.youtube.com/watch?v=F3lL98Pj90o&si=abc123",
                    "uploader": "ExampleCreator",
                }
            ),
            encoding="utf-8",
        )
        ws = tmp_path / "release"
        r1 = init_publish_plan(video, output_dir=ws, metadata_file=meta)
        assert r1["ok"] is True
        assert r1["written"] is True
        plan_path = Path(r1["plan_path"])
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        assert plan["copyright"] == 2
        assert plan["source"] == "https://www.youtube.com/watch?v=F3lL98Pj90o"
        assert "【转载声明】" in plan["desc"]
        assert plan["is_only_self"] == 1

        # Human/agent edits title; second init without force must preserve edits.
        plan["title"] = "手工润色后的标题"
        plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
        r2 = init_publish_plan(video, output_dir=ws, metadata_file=meta)
        assert r2["preserved"] is True
        assert json.loads(plan_path.read_text(encoding="utf-8"))["title"] == "手工润色后的标题"

        val = validate_workspace(ws)
        assert val["ok"] is True
        assert val["video_sha256"]

    def test_write_ahead_receipt_already_succeeded_and_explicit_retry(self, tmp_path: Path):
        video = _make_video(tmp_path, "final.mp4")
        cookie = _make_cookie_ref(tmp_path)
        ws = tmp_path / "release"
        init_publish_plan(video, output_dir=ws, title="测试成片", copyright_type=1, desc="原创测试")
        receipt_path = ws / "publish_receipt.json"

        seen_write_ahead: dict = {}

        def crashing_runner(cmd, **kwargs):
            # Receipt MUST already exist on disk as uncertain before biliup finishes!
            assert receipt_path.is_file()
            seen_write_ahead.update(json.loads(receipt_path.read_text(encoding="utf-8")))
            raise RuntimeError("simulated crash mid-upload")

        adapter_crash = BiliupCliPublisher("biliup", runner=crashing_runner, min_interval_sec=0)
        res_crash = upload_workspace(ws, cookie_file=cookie, exec_upload=True, publisher=adapter_crash)
        assert res_crash["ok"] is False
        assert res_crash["status"] == "uncertain"
        assert seen_write_ahead["status"] == "uncertain"
        assert seen_write_ahead["remote_state"] == "in_flight"
        # Ensure cookie path and contents never leaked into receipt JSON.
        receipt_text = receipt_path.read_text(encoding="utf-8")
        assert str(cookie) not in receipt_text
        assert "SYNTHETIC_SECRET" not in receipt_text

        # Second upload without allow_retry must be fenced!
        called = []
        adapter_ok = BiliupCliPublisher(
            "biliup",
            runner=lambda cmd, **kw: (
                called.append(cmd),
                SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({"code": 0, "data": {"aid": 424242, "bvid": SAMPLE_BVID}}),
                    stderr="",
                ),
            )[1],
            min_interval_sec=0,
        )
        res_fenced = upload_workspace(ws, cookie_file=cookie, exec_upload=True, publisher=adapter_ok)
        assert res_fenced["ok"] is False
        assert res_fenced["status"] == "fenced"
        assert not called

        # Explicit --allow-retry permits a new attempt and records history.
        res_retry = upload_workspace(
            ws,
            cookie_file=cookie,
            exec_upload=True,
            allow_retry=True,
            confirm_public=True,
            publisher=adapter_ok,
        )
        assert res_retry["ok"] is True
        assert res_retry["status"] == "succeeded"
        assert res_retry["is_only_self"] == 0
        assert res_retry["receipt"]["bvid"] == SAMPLE_BVID
        assert res_retry["receipt"]["attempt_count"] == 2
        assert len(res_retry["receipt"]["history"]) == 1

        # Subsequent upload must be idempotently skipped (already_succeeded), never double-uploading.
        called.clear()
        res_dup = upload_workspace(ws, cookie_file=cookie, exec_upload=True, allow_retry=True, publisher=adapter_ok)
        assert res_dup["ok"] is True
        assert res_dup["status"] == "already_succeeded"
        assert not called

        st = status_workspace(ws)
        assert st["ok"] is True
        assert st["status"] == "succeeded"

    def test_reconcile_account_mismatch_and_recovery(self, tmp_path: Path):
        video = _make_video(tmp_path, "clip.mp4")
        cookie_a = _make_cookie_ref(tmp_path, "acct_a.json")
        cookie_b = _make_cookie_ref(tmp_path, "acct_b.json")
        ws = tmp_path / "release"
        init_publish_plan(video, output_dir=ws, title="账号核对测试", copyright_type=1)

        adapter_timeout = BiliupCliPublisher(
            "biliup",
            runner=lambda cmd, **kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(cmd=cmd, timeout=1)),
            min_interval_sec=0,
        )
        r1 = upload_workspace(ws, cookie_file=cookie_a, exec_upload=True, publisher=adapter_timeout, clock=lambda: 1_800_000_000.0)
        assert r1["status"] == "uncertain"

        # Dry-run reconcile never calls biliup.
        r_dry = reconcile_workspace(ws, dry_run=True)
        assert r_dry["ok"] is True
        assert r_dry["status"] == "dry_run"
        assert r_dry["query"]["expected_title"] == "账号核对测试"

        # Different cookie file must be blocked with account_mismatch.
        r_mismatch = reconcile_workspace(ws, cookie_file=cookie_b)
        assert r_mismatch["ok"] is False
        assert r_mismatch["status"] == "account_mismatch"

        # Correct cookie file with unique remote match recovers succeeded.
        adapter_rec = BiliupCliPublisher(
            "biliup",
            runner=lambda cmd, **kw: SimpleNamespace(
                returncode=0,
                stdout=json.dumps(
                    {
                        "code": 0,
                        "data": {
                            "archives": [
                                {"aid": 777888, "bvid": SAMPLE_BVID, "title": "账号核对测试", "ctime": 1_800_000_010}
                            ]
                        },
                    }
                ),
                stderr="",
            ),
            min_interval_sec=0,
        )
        r_ok = reconcile_workspace(ws, cookie_file=cookie_a, publisher=adapter_rec)
        assert r_ok["ok"] is True
        assert r_ok["status"] == "succeeded"
        assert r_ok["receipt"]["bvid"] == SAMPLE_BVID
        assert r_ok["receipt"]["aid"] == 777888

    def test_upload_respects_cross_process_workspace_lock(self, tmp_path: Path):
        video = _make_video(tmp_path, "locked.mp4")
        cookie = _make_cookie_ref(tmp_path)
        ws = tmp_path / "release"
        init_publish_plan(video, output_dir=ws, title="并发锁测试", copyright_type=1)
        lock_file = ws / ".publish.lock"

        holder_code = (
            "import sys, time\n"
            "from videocaptioner.core.publish.storage import workspace_lock\n"
            f"with workspace_lock({str(lock_file)!r}):\n"
            "    print('LOCKED', flush=True)\n"
            "    sys.stdin.readline()\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", holder_code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert proc.stdout is not None
            assert proc.stdout.readline().strip() == "LOCKED"
            called = []
            adapter = BiliupCliPublisher("biliup", runner=lambda *a, **kw: called.append(a), min_interval_sec=0)
            res = upload_workspace(ws, cookie_file=cookie, exec_upload=True, publisher=adapter)
            assert res["ok"] is False
            assert res["status"] == "locked"
            assert not called
        finally:
            if proc.stdin:
                proc.stdin.write("\n")
                proc.stdin.flush()
            proc.wait(timeout=10)

    def test_post_upload_receipt_save_failure_and_interrupt_keep_uncertain_fence(self, tmp_path: Path, monkeypatch):
        import videocaptioner.core.publish.workflow as wf_mod

        video = _make_video(tmp_path, "savefail.mp4")
        cookie = _make_cookie_ref(tmp_path)
        ws = tmp_path / "release_savefail"
        init_publish_plan(video, output_dir=ws, title="写盘异常测试", copyright_type=1)
        receipt_path = ws / "publish_receipt.json"

        real_save = wf_mod.atomic_save_json
        save_calls = {"n": 0}

        def fail_second_save(path, payload):
            save_calls["n"] += 1
            if save_calls["n"] == 2:
                raise OSError("disk full on post-upload receipt save")
            return real_save(path, payload)

        monkeypatch.setattr(wf_mod, "atomic_save_json", fail_second_save)
        adapter_ok = BiliupCliPublisher(
            "biliup",
            runner=lambda *_a, **_kw: SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"code": 0, "data": {"aid": 999111, "bvid": SAMPLE_BVID}}),
                stderr="",
            ),
            min_interval_sec=0,
        )
        res = upload_workspace(ws, cookie_file=cookie, exec_upload=True, publisher=adapter_ok)
        # Must NOT misreport as "locked"; write-ahead uncertain receipt stays on disk.
        assert res["ok"] is False
        assert res["status"] == "uncertain"
        on_disk = json.loads(receipt_path.read_text(encoding="utf-8"))
        assert on_disk["status"] == "uncertain"
        assert on_disk["remote_state"] == "in_flight"

        # Interrupted execution (KeyboardInterrupt) must also preserve the write-ahead fence.
        monkeypatch.setattr(wf_mod, "atomic_save_json", real_save)
        ws2 = tmp_path / "release_interrupt"
        init_publish_plan(video, output_dir=ws2, title="中断保护测试", copyright_type=1)

        def interrupt_runner(*_a, **_kw):
            raise KeyboardInterrupt("simulated Ctrl+C mid-upload")

        adapter_int = BiliupCliPublisher("biliup", runner=interrupt_runner, min_interval_sec=0)
        with pytest.raises(KeyboardInterrupt):
            upload_workspace(ws2, cookie_file=cookie, exec_upload=True, publisher=adapter_int)
        on_disk_int = json.loads((ws2 / "publish_receipt.json").read_text(encoding="utf-8"))
        assert on_disk_int["status"] == "uncertain"
        assert on_disk_int["remote_state"] == "in_flight"
        # Next attempt without --allow-retry must remain fenced.
        res_after_int = upload_workspace(ws2, cookie_file=cookie, exec_upload=True, publisher=adapter_ok)
        assert res_after_int["ok"] is False
        assert res_after_int["status"] == "fenced"

