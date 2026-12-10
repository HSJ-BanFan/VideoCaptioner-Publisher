import io
import json
from urllib.parse import parse_qs

import pytest

from videocaptioner.core.publish import BiliupCliPublisher, HumanVerificationRequiredError
from videocaptioner.core.publish.followup import BiliFollowupClient, followup_workspace
from videocaptioner.core.publish.storage import atomic_save_json, reference_digest


class Web:
    def __init__(self):
        self.calls = []
        self.replies = []
        self.state = 0
        self.private = 0
        self.fail_pin = False

    def archive(self, bvid):
        self.calls.append("archive")
        return {"aid": 7, "bvid": bvid, "state": self.state, "is_only_self": self.private,
                "title": "演示", "desc": "简介", "mid": 42,
                "chapter": {"can_edit": False, "can_edit_msg": "仅支持时长超过1分钟的视频添加章节"}}

    def comments(self, aid):
        self.calls.append("comments")
        return self.replies

    def post(self, aid, text):
        self.calls.append("post")
        self.replies.append({"rpid": 9, "mid": 42, "message": text, "is_top": False})
        return 9

    def pin(self, aid, rpid):
        self.calls.append("pin")
        if self.fail_pin:
            self.fail_pin = False
            raise TimeoutError()
        for reply in self.replies:
            reply["is_top"] = reply["rpid"] == rpid


def workspace(tmp_path):
    cookie = tmp_path / "synthetic.json"
    cookie.write_text("{}", encoding="utf-8")
    atomic_save_json(tmp_path / "publish_plan.json", {"title": "演示", "desc": "简介"})
    atomic_save_json(tmp_path / "publish_receipt.json", {
        "status": "succeeded", "aid": 7, "bvid": "BV1xx411c7mD",
        "account_ref_sha256": reference_digest(cookie),
    })
    atomic_save_json(tmp_path / "comment_plan.json", {"schema_version": 1, "seek_directory": "00:00 演示"})
    return cookie


def test_dry_run_opens_no_credentials_and_makes_no_calls(tmp_path):
    cookie = workspace(tmp_path)
    before = (tmp_path / "publish_receipt.json").read_bytes()
    web = Web()
    assert followup_workspace(tmp_path, cookie_file=cookie, web=web)["status"] == "dry_run"
    assert not web.calls
    assert (tmp_path / "publish_receipt.json").read_bytes() == before


def test_public_and_pin_readback_are_idempotent(tmp_path):
    cookie = workspace(tmp_path)
    web = Web()
    for _ in range(2):
        result = followup_workspace(tmp_path, cookie_file=cookie, exec_followup=True,
                                    confirm_public=True, web=web)
        assert result["status"] == "succeeded"
        assert result["observation"]["title_matches"] and result["observation"]["description_matches"]
    assert web.calls.count("post") == web.calls.count("pin") == 1


def test_pin_timeout_recovers_existing_comment_without_reposting(tmp_path):
    cookie = workspace(tmp_path)
    web = Web()
    web.fail_pin = True
    assert followup_workspace(tmp_path, cookie_file=cookie, exec_followup=True, confirm_public=True, web=web)["status"] == "uncertain"
    assert followup_workspace(tmp_path, cookie_file=cookie, exec_followup=True, confirm_public=True, web=web)["status"] == "succeeded"
    assert web.calls.count("post") == 1


def test_uncertain_absent_comment_and_changed_plan_remain_fenced(tmp_path):
    cookie = workspace(tmp_path)
    web = Web()
    web.fail_pin = True
    followup_workspace(tmp_path, cookie_file=cookie, exec_followup=True, confirm_public=True, web=web)
    web.replies.clear()
    assert followup_workspace(tmp_path, cookie_file=cookie, exec_followup=True, confirm_public=True, web=web)["status"] == "uncertain"
    assert web.calls.count("post") == 1
    atomic_save_json(tmp_path / "comment_plan.json", {"schema_version": 1, "seek_directory": "00:00 改稿"})
    assert followup_workspace(tmp_path, cookie_file=cookie, exec_followup=True, confirm_public=True, web=web)["status"] == "blocked"


def test_authorization_account_audit_and_foreign_comment(tmp_path):
    cookie = workspace(tmp_path)
    web = Web()
    assert followup_workspace(tmp_path, cookie_file=cookie, exec_followup=True, web=web)["status"] == "blocked"
    assert not web.calls
    web.state = -4
    assert followup_workspace(tmp_path, cookie_file=cookie, exec_followup=True, confirm_public=True, web=web)["status"] == "waiting_remote"
    assert "post" not in web.calls
    web.state = 0
    web.replies.append({"rpid": 8, "mid": 99, "message": "00:00 演示", "is_top": True})
    assert followup_workspace(tmp_path, cookie_file=cookie, exec_followup=True, confirm_public=True, web=web)["status"] == "succeeded"
    assert web.calls.count("post") == 1


def test_http_client_synthetic_credentials_deadline_and_challenges(tmp_path):
    cookie = tmp_path / "synthetic.json"
    atomic_save_json(cookie, {"SESSDATA": "synthetic-session", "bili_jct": "synthetic-csrf", "DedeUserID": "42"})
    calls = []

    def transport(request, *, timeout):
        calls.append((request, timeout))
        return io.BytesIO(json.dumps({"code": 0, "data": {"reply": {"rpid": 9}}}).encode())

    client = BiliFollowupClient(cookie, deadline=8, clock=lambda: 0, transport=transport)
    assert client.post(7, "00:00 演示") == 9
    request, timeout = calls[0]
    assert timeout == 8
    assert parse_qs(request.data.decode())["csrf"] == ["synthetic-csrf"]
    assert parse_qs(request.data.decode())["message"] == ["00:00 演示"]
    client.transport = lambda *a, **k: io.BytesIO(b'{"code":-352}')
    with pytest.raises(HumanVerificationRequiredError):
        client.archive("BV1xx411c7mD")


def test_rust_info_list_reconciliation_preserves_completeness():
    import subprocess

    prefix = "2026-12-10 19:54:42  INFO biliup_cli::uploader: user: synthetic-user\n"
    archive = {"aid": 7, "bvid": "BV1xx411c7mD", "title": "大肥鱼 Live2D", "ctime": 100}
    responses = iter([subprocess.CompletedProcess([], 0, prefix + "BV1xx411c7mD\t大肥鱼 Live2D\t开放浏览\n", ""),
                      subprocess.CompletedProcess([], 0, prefix + json.dumps({"archive": archive}), "")])
    publisher = BiliupCliPublisher(runner=lambda *a, **k: next(responses), min_interval_sec=0)
    assert publisher.reconcile("大肥鱼 Live2D", cookie_file="synthetic.json", since_unix=99).status == "succeeded"
    for text in (prefix, prefix + "BV1xx411c7mD\tOther\t开放浏览\ntruncated"):
        publisher = BiliupCliPublisher(runner=lambda *a, **k: subprocess.CompletedProcess([], 0, text, ""))
        assert publisher.reconcile("Missing", cookie_file="synthetic.json", since_unix=99).status == "uncertain"


def test_budget_and_remote_identity_fence(tmp_path):
    cookie = workspace(tmp_path)
    web = Web()
    ticks = iter([0, 40])
    result = followup_workspace(tmp_path, cookie_file=cookie, exec_followup=True,
                                confirm_public=True, web=web, clock=lambda: next(ticks))
    assert result["status"] == "waiting_remote"
    assert not web.calls

    class ForeignWeb(Web):
        def archive(self, bvid):
            return {**super().archive(bvid), "aid": 8}

    foreign = ForeignWeb()
    assert followup_workspace(tmp_path, cookie_file=cookie, exec_followup=True,
                              confirm_public=True, web=foreign)["status"] == "blocked"
    assert "post" not in foreign.calls


def test_account_mismatch_and_read_only_verification(tmp_path):
    cookie = workspace(tmp_path)
    web = Web()
    assert followup_workspace(tmp_path, cookie_file=tmp_path / "other.json", exec_followup=True,
                              confirm_public=True, web=web)["status"] == "blocked"
    assert not web.calls
    (tmp_path / "comment_plan.json").unlink()
    assert followup_workspace(tmp_path, cookie_file=cookie, exec_followup=True, web=web)["status"] == "succeeded"
    assert web.calls == ["archive"]
