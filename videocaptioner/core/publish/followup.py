"""Bounded public-archive and pinned-directory readback, independent of production."""

from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .biliup_adapter import (
    BiliPublishError,
    HumanVerificationRequiredError,
    _extract_identifiers,
    check_bili_response,
)
from .storage import (
    atomic_save_json,
    content_digest,
    read_json_object,
    reference_digest,
    workspace_lock,
)
from .validators import contains_sensitive_data, redact_sensitive_data
from .workflow import resolve_workspace


class BiliFollowupClient:
    """Own lazy credentials; every HTTP call shares a caller's deadline."""

    def __init__(self, cookie_file, *, deadline, clock=time.monotonic, transport=urlopen):
        self.cookie_file = Path(cookie_file)
        self.deadline, self.clock, self.transport = deadline, clock, transport
        self._cookies = None

    def request(self, host, path, *, params=None, payload=None):
        remaining = self.deadline - self.clock()
        if remaining <= 0:
            raise TimeoutError()
        if self._cookies is None:
            try:
                saved = read_json_object(self.cookie_file)
                values = saved.get("cookie_info", {}).get("cookies")
                self._cookies = ({item["name"]: item["value"] for item in values}
                                 if isinstance(values, list) else saved)
                for key in ("SESSDATA", "bili_jct", "DedeUserID"):
                    value = self._cookies.get(key)
                    if not isinstance(value, str) or not value or any(c in value for c in "\r\n;"):
                        raise ValueError()
            except (OSError, ValueError, KeyError, TypeError):
                raise HumanVerificationRequiredError("credentials") from None
        body = None
        if payload is not None:
            body = urlencode({**payload, "csrf": self._cookies["bili_jct"]}).encode("utf-8")
        url = host + path + ("?" + urlencode(params) if params else "")
        request = Request(url, data=body, headers={
            "Cookie": "; ".join(f"{key}={self._cookies[key]}" for key in ("SESSDATA", "bili_jct", "DedeUserID")),
            "Referer": "https://www.bilibili.com/", "User-Agent": "Mozilla/5.0",
        })
        try:
            with self.transport(request, timeout=min(10, remaining)) as response:
                data = json.load(response)
        except (TimeoutError, OSError, ValueError):
            raise BiliPublishError("transport", "Remote readback is incomplete.") from None
        if not isinstance(data, dict):
            raise BiliPublishError("response", "Invalid remote response.")
        check_bili_response(data)
        return redact_sensitive_data(data.get("data", {}), (self._cookies["SESSDATA"], self._cookies["bili_jct"]))

    def archive(self, bvid):
        data = self.request("https://member.bilibili.com", "/x/vupre/web/archive/view", params={"bvid": bvid})
        archive = data.get("archive")
        if not isinstance(archive, dict):
            raise BiliPublishError("response", "Missing archive readback.")
        return archive

    def comments(self, aid):
        results = {}
        cursor = 0
        for _ in range(10):
            data = self.request("https://api.bilibili.com", "/x/v2/reply/main",
                                params={"type": 1, "oid": aid, "mode": 3, "next": cursor})
            tops = list(data.get("top_replies", []) or [])
            tops.extend(item for item in (data.get("top", {}) or {}).values() if isinstance(item, dict))
            for is_top, replies in ((True, tops), (False, data.get("replies", []) or [])):
                for item in replies:
                    if item.get("rpid") and item["rpid"] not in results:
                        results[item["rpid"]] = {"rpid": item["rpid"], "mid": item.get("member", {}).get("mid"),
                                                 "message": item.get("content", {}).get("message"), "is_top": is_top}
            page = data.get("cursor", {})
            if page.get("is_end") is True:
                return list(results.values())
            next_cursor = page.get("next")
            if next_cursor is None or next_cursor == cursor:
                break
            cursor = next_cursor
        raise BiliPublishError("response", "Incomplete comment readback; duplicate posting remains fenced.")

    def post(self, aid, text):
        data = self.request("https://api.bilibili.com", "/x/v2/reply/add",
                            payload={"type": 1, "oid": aid, "message": text})
        rpid = data.get("reply", data).get("rpid")
        if not rpid:
            raise BiliPublishError("response", "Comment creation returned no identifier.")
        return rpid

    def pin(self, aid, rpid):
        self.request("https://api.bilibili.com", "/x/v2/reply/top",
                     payload={"type": 1, "oid": aid, "rpid": rpid, "action": 1})


def followup_workspace(target, *, cookie_file=None, exec_followup=False, confirm_public=False,
                       budget_seconds=30, web=None, clock=time.monotonic):
    """One tick: verify public visibility and optionally post/pin a directory.

    No upload, visibility edit, chapter submission, or process-local polling occurs.
    Write intents and independent outcomes persist separately from upload success.
    """
    if not 0 < budget_seconds <= 60:
        raise ValueError("Followup budget must be between 0 and 60 seconds.")
    directory, plan_path, receipt_path, lock_path = resolve_workspace(target)
    plan = read_json_object(plan_path)
    comment_path = directory / "comment_plan.json"
    text = ""
    if comment_path.is_file():
        comment = read_json_object(comment_path)
        if comment.get("schema_version") != 1:
            raise ValueError("Comment plan requires schema_version 1.")
        text = comment.get("seek_directory", "")
        if not isinstance(text, str) or len(text) > 1000 or contains_sensitive_data(text):
            raise ValueError("Comment directory must be safe text of at most 1000 characters.")
    base = {"command": "publish followup", "ok": False}
    if not exec_followup:
        return base | {"ok": True, "status": "dry_run", "pinned_directory_planned": bool(text)}
    if not cookie_file or (text and not confirm_public):
        return base | {"status": "blocked", "next_action": "Provide the upload account reference and authorize public comment writes."}
    deadline = clock() + budget_seconds
    try:
        with workspace_lock(lock_path):
            receipt = read_json_object(receipt_path)
            if receipt.get("status") != "succeeded" or not _extract_identifiers(receipt):
                return base | {"status": "blocked", "next_action": "Reconcile the upload before followup."}
            if receipt.get("account_ref_sha256") != reference_digest(cookie_file):
                return base | {"status": "blocked", "next_action": "Use the original upload account reference."}
            state = receipt.setdefault("followup", {})
            digest = content_digest({"plan": plan, "comment": text})
            if state.get("plan_digest") and state["plan_digest"] != digest:
                return base | {"status": "blocked", "next_action": "Review the changed plan and previous followup receipt."}
            state["plan_digest"] = digest
            client = web if web is not None else BiliFollowupClient(cookie_file, deadline=deadline, clock=clock)

            def save(status, **fields):
                state.update(status=status, **fields)
                atomic_save_json(receipt_path, redact_sensitive_data(receipt, (str(cookie_file),)))
                return base | {"ok": status == "succeeded", "status": status,
                               "observation": state.get("observation", {}), "followup": redact_sensitive_data(state)}

            def within_budget():
                if clock() >= deadline:
                    raise TimeoutError()

            try:
                within_budget()
                archive = client.archive(receipt["bvid"])
                if _extract_identifiers(archive) != _extract_identifiers(receipt):
                    return save("blocked", reason="Remote archive identity differs from the upload receipt.")
                observation = {"state": archive.get("state"), "is_only_self": archive.get("is_only_self"),
                               "title_matches": archive.get("title") == plan.get("title"),
                               "description_matches": archive.get("desc") == plan.get("desc"),
                               "chapter": archive.get("chapter")}
                state["observation"] = observation
                if not observation["title_matches"] or not observation["description_matches"]:
                    return save("blocked", reason="Remote metadata differs from the reviewed plan.")
                if archive.get("state") != 0 or archive.get("is_only_self") != 0:
                    return save("waiting_remote", next_attempt_at=time.time() + 120)
                if not text:
                    return save("succeeded")
                within_budget()
                replies = client.comments(receipt["aid"])
                matches = [reply for reply in replies if reply.get("message") == text
                           and str(reply.get("mid")) == str(archive.get("mid")) and archive.get("mid") is not None]
                if matches:
                    reply = next((r for r in matches if str(r["rpid"]) == str(state.get("rpid"))), matches[0])
                    rpid = reply["rpid"]
                    if reply.get("is_top") is True:
                        return save("succeeded", rpid=rpid)
                else:
                    if state.get("phase") in {"post", "pin", "readback"}:
                        return save("uncertain", reason="Previously attempted comment absent; duplicate posting prohibited.")
                    current_text = read_json_object(comment_path).get("seek_directory", "")
                    if content_digest({"plan": read_json_object(plan_path), "comment": current_text}) != digest:
                        return save("blocked", reason="Plan changed during readback; review it before writing.")
                    within_budget()
                    save("uncertain", phase="post")
                    rpid = client.post(receipt["aid"], text)
                within_budget()
                save("uncertain", phase="pin", rpid=rpid)
                client.pin(receipt["aid"], rpid)
                within_budget()
                save("uncertain", phase="readback")
                replies = client.comments(receipt["aid"])
                if not any(str(r.get("rpid")) == str(rpid) and r.get("is_top") is True
                           and r.get("message") == text and str(r.get("mid")) == str(archive.get("mid")) for r in replies):
                    return save("uncertain", reason="Pinned comment not yet verified.")
                return save("succeeded", rpid=rpid)
            except HumanVerificationRequiredError:
                return save("awaiting_human", reason="Resolve normal platform login or verification, then resume readback.")
            except (TimeoutError, BiliPublishError, OSError):
                return save("uncertain" if state.get("phase") else "waiting_remote", next_attempt_at=time.time() + 120)
    except (BlockingIOError, PermissionError):
        return base | {"status": "locked", "next_action": "Another publisher holds this workspace lock."}
