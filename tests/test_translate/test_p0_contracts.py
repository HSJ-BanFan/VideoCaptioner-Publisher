"""Offline P0 contract tests for translation validation, caching, budget, logging, and provenance."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import openai
import pytest
from diskcache import Cache

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.entities import SubtitleProcessData
from videocaptioner.core.llm import client as llm_client
from videocaptioner.core.llm import request_logger
from videocaptioner.core.optimize.optimize import SubtitleOptimizer
from videocaptioner.core.translate.llm_translator import LLMTranslator
from videocaptioner.core.translate.types import TargetLanguage
from videocaptioner.core.utils import cache as cache_mod


def _fake_chat_response(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        model_dump=lambda: {"choices": [{"message": {"content": content}}]},
    )


def _make_translator(tmp_cache: Cache, *, is_reflect: bool = False, custom_prompt: str = "") -> LLMTranslator:
    tr = LLMTranslator(
        thread_num=2,
        batch_num=3,
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        model="gpt-test-model",
        custom_prompt=custom_prompt,
        is_reflect=is_reflect,
        update_callback=None,
    )
    tr._cache = tmp_cache
    return tr


@pytest.fixture
def isolated_caches(tmp_path, monkeypatch):
    tr_cache = Cache(str(tmp_path / "tr_cache"))
    llm_c = Cache(str(tmp_path / "llm_cache"))
    monkeypatch.setattr("videocaptioner.core.translate.base.get_translate_cache", lambda: tr_cache)
    monkeypatch.setattr("videocaptioner.core.llm.client.get_llm_cache", lambda: llm_c)
    cache_mod.disable_cache()
    yield tr_cache, llm_c
    cache_mod.disable_cache()
    tr_cache.close()
    llm_c.close()


def test_validation_rejects_empty_null_nonstring_and_leaked_notes(isolated_caches):
    tr_cache, _ = isolated_caches
    tr = _make_translator(tr_cache, is_reflect=False)
    expected = {"1": "Hello", "2": "World"}

    for bad_val in ["", "   ", None, ["list"], {"nested": "obj"}, "None", "（与上一句合并处理）"]:
        ok, err = tr._validate_llm_response({"1": "你好", "2": bad_val}, expected)
        assert not ok, f"Expected validation to reject {bad_val!r}"
        assert "2" in err

    tr_reflect = _make_translator(tr_cache, is_reflect=True)
    for bad_reflect in [
        {"native_translation": ""},
        {"native_translation": "   "},
        {"native_translation": None},
        {"initial": "初译"},
    ]:
        ok, _ = tr_reflect._validate_llm_response(
            {"1": {"native_translation": "你好"}, "2": bad_reflect}, expected
        )
        assert not ok


def test_partial_recovery_retains_valid_items_and_retries_only_unresolved(isolated_caches, monkeypatch):
    tr_cache, _ = isolated_caches
    tr = _make_translator(tr_cache)
    seen_payloads = []

    responses = iter([
        # Attempt 1: key "1" and "3" are valid, key "2" is empty string -> only "2" should be retried
        _fake_chat_response(json.dumps({"1": "第一句", "2": "   ", "3": "第三句"}, ensure_ascii=False)),
        # Attempt 2: returns only key "2"
        _fake_chat_response(json.dumps({"2": "补齐第二句"}, ensure_ascii=False)),
    ])

    def fake_call_llm(*, messages, model, **kwargs):
        seen_payloads.append(json.loads(messages[-1]["content"]))
        return next(responses)

    monkeypatch.setattr("videocaptioner.core.translate.llm_translator.call_llm", fake_call_llm)

    chunk = [
        SubtitleProcessData(index=1, original_text="Line one"),
        SubtitleProcessData(index=2, original_text="Line two"),
        SubtitleProcessData(index=3, original_text="Line three"),
    ]
    out = tr._translate_chunk(chunk)

    assert len(seen_payloads) == 2
    assert set(seen_payloads[0].keys()) == {"1", "2", "3"}
    assert set(seen_payloads[1].keys()) == {"2"}
    assert [d.translated_text for d in out] == ["第一句", "补齐第二句", "第三句"]
    tr.stop()


def test_extra_keys_prevent_shifted_partial_harvest_and_duplicate_keys_detected(isolated_caches, monkeypatch):
    tr_cache, _ = isolated_caches
    tr = _make_translator(tr_cache)
    seen_payloads = []

    responses = iter([
        # Attempt 1: 0-based shifted keys {"0": "错位1", "1": "错位2"} -> extra key "0" present, must NOT trust "1"!
        _fake_chat_response('{"0": "错位1", "1": "错位2"}'),
        # Attempt 2: duplicate key "1" in raw JSON -> must reject and retry
        _fake_chat_response('{"1": "甲", "1": "乙", "2": "丙"}'),
        # Attempt 3: clean response
        _fake_chat_response('{"1": "正确一", "2": "正确二"}'),
    ])

    def fake_call_llm(*, messages, model, **kwargs):
        seen_payloads.append(messages[-1]["content"])
        return next(responses)

    monkeypatch.setattr("videocaptioner.core.translate.llm_translator.call_llm", fake_call_llm)

    chunk = [
        SubtitleProcessData(index=1, original_text="First"),
        SubtitleProcessData(index=2, original_text="Second"),
    ]
    out = tr._translate_chunk(chunk)
    assert [d.translated_text for d in out] == ["正确一", "正确二"]
    # Attempt 2 still requested BOTH "1" and "2" because Attempt 1 had shifted extra key "0"
    assert '"1"' in seen_payloads[1] and '"2"' in seen_payloads[1]
    tr.stop()


def test_exhausted_recovery_raises_and_never_falls_back_to_english_or_caches(isolated_caches, monkeypatch):
    tr_cache, _ = isolated_caches
    cache_mod.enable_cache()
    tr = _make_translator(tr_cache)

    monkeypatch.setattr(
        "videocaptioner.core.translate.llm_translator.call_llm",
        lambda **kw: _fake_chat_response('{"1": "有效译文"}'),  # key "2" missing on all 3 attempts
    )

    asr = ASRData([ASRDataSeg("Hello", 0, 1000), ASRDataSeg("Missing line", 1000, 2000)])
    with pytest.raises(RuntimeError, match="Translation failed"):
        tr.translate_subtitle(asr)

    assert len(tr_cache) == 0
    tr.stop()


def test_cache_key_isolates_reflect_prompt_endpoint_neighbors_and_revalidates_replay(isolated_caches, monkeypatch):
    tr_cache, _ = isolated_caches
    cache_mod.enable_cache()

    chunk = [SubtitleProcessData(index=1, original_text="Same text")]
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway-a.example/v1")
    tr_std = _make_translator(tr_cache, is_reflect=False, custom_prompt="")
    tr_ref = _make_translator(tr_cache, is_reflect=True, custom_prompt="")
    tr_prm = _make_translator(tr_cache, is_reflect=False, custom_prompt="术语：lesson=课节")

    k_std = tr_std._get_cache_key(chunk)
    k_ref = tr_ref._get_cache_key(chunk)
    k_prm = tr_prm._get_cache_key(chunk)
    assert len({k_std, k_ref, k_prm}) == 3

    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway-b.example/v1")
    k_ep2 = tr_std._get_cache_key(chunk)
    assert k_ep2 != k_std

    # Poison cache with empty translated_text -> must evict and call LLM
    poisoned = [SubtitleProcessData(index=1, original_text="Same text", translated_text="")]
    tr_cache.set(k_ep2, poisoned)

    calls = 0

    def fake_call_llm(**kwargs):
        nonlocal calls
        calls += 1
        return _fake_chat_response('{"1": "重算后的有效译文"}')

    monkeypatch.setattr("videocaptioner.core.translate.llm_translator.call_llm", fake_call_llm)
    res = tr_std._safe_translate_chunk([SubtitleProcessData(index=1, original_text="Same text")])
    assert calls == 1
    assert res[0].translated_text == "重算后的有效译文"

    # When cache is globally disabled, _safe_translate_chunk must bypass _cache
    cache_mod.disable_cache()
    res2 = tr_std._safe_translate_chunk([SubtitleProcessData(index=1, original_text="Same text")])
    assert calls == 2
    assert res2[0].translated_text == "重算后的有效译文"

    tr_std.stop()
    tr_ref.stop()
    tr_prm.stop()


def test_shared_llm_budget_and_temperature_fallback(isolated_caches, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://mock.local/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-redacted")
    llm_client._temperature_unsupported.clear()

    seen_kwargs = []
    fake_client = MagicMock()

    def create_side_effect(**kwargs):
        seen_kwargs.append(dict(kwargs))
        if "temperature" in kwargs:
            req = httpx.Request("POST", "https://mock.local/v1/chat/completions")
            resp = httpx.Response(400, request=req, json={"error": {"message": "Unsupported parameter: 'temperature'"}})
            raise openai.BadRequestError("Unsupported parameter: 'temperature'", response=resp, body=None)
        return _fake_chat_response("OK")

    fake_client.chat.completions.create.side_effect = create_side_effect
    monkeypatch.setattr(llm_client, "get_llm_client", lambda: fake_client)

    with llm_client.llm_budget_scope(max_attempts=3) as budget:
        out1 = llm_client.call_llm([{"role": "user", "content": "hi"}], model="strict-model", temperature=0.1)
        assert out1.choices[0].message.content == "OK"
        # 1st attempt failed 400 with temperature, 2nd succeeded without temperature
        assert budget.attempts_used == 2
        assert "temperature" in seen_kwargs[0]
        assert "temperature" not in seen_kwargs[1]

        # 3rd attempt uses remembered compatibility (no temperature sent)
        out2 = llm_client.call_llm([{"role": "user", "content": "hi2"}], model="strict-model", temperature=0.1)
        assert out2.choices[0].message.content == "OK"
        assert budget.attempts_used == 3

        # 4th attempt exceeds max_attempts=3
        with pytest.raises(llm_client.LLMBudgetExceededError):
            llm_client.call_llm([{"role": "user", "content": "hi3"}], model="strict-model", temperature=0.1)


def test_request_logger_correlates_out_of_order_concurrent_responses(tmp_path, monkeypatch):
    log_file = tmp_path / "llm_requests.jsonl"
    monkeypatch.setattr(request_logger, "LOG_PATH", tmp_path)
    monkeypatch.setattr(request_logger, "LLM_LOG_FILE", log_file)
    request_logger._pending_requests.clear()
    request_logger._request_id_to_call_id.clear()

    req_a = httpx.Request("POST", "https://api.example/v1/chat/completions", content=b'{"tag":"A"}')
    req_b = httpx.Request("POST", "https://api.example/v1/chat/completions", content=b'{"tag":"B"}')

    with request_logger.bind_llm_call_id("call_A"):
        request_logger._on_request(req_a)
    with request_logger.bind_llm_call_id("call_B"):
        request_logger._on_request(req_b)

    # Both complete before log_llm_response runs, and log_llm_response is called for B first!
    request_logger._on_response(httpx.Response(200, request=req_a))
    request_logger._on_response(httpx.Response(200, request=req_b))

    request_logger.log_llm_response(_fake_chat_response("resp_B"), call_id="call_B")
    request_logger.log_llm_response(_fake_chat_response("resp_A"), call_id="call_A")

    entries = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 2
    assert entries[0]["call_id"] == "call_B"
    assert entries[0]["request"]["tag"] == "B"
    assert entries[0]["response"]["choices"][0]["message"]["content"] == "resp_B"
    assert entries[1]["call_id"] == "call_A"
    assert entries[1]["request"]["tag"] == "A"
    assert entries[1]["response"]["choices"][0]["message"]["content"] == "resp_A"


def test_raw_asr_provenance_preserved_across_optimize_json_and_translator_prompt(isolated_caches):
    tr_cache, _ = isolated_caches
    orig_segs = [
        ASRDataSeg("assigned far path", 0, 1500),
        ASRDataSeg("can't suggest alternatives", 1500, 3000),
    ]
    opt_segs = SubtitleOptimizer._create_segments(
        orig_segs, {"1": "assign file path", "2": "can't suggest alternatives"}
    )
    assert opt_segs[0].text == "assign file path"
    assert opt_segs[0].raw_text == "assigned far path"

    asr = ASRData(opt_segs)
    dumped = asr.to_json()
    assert dumped["1"]["raw_subtitle"] == "assigned far path"
    assert "raw_subtitle" not in dumped["2"]  # identical raw & optimized omitted cleanly

    reloaded = ASRData.from_json(dumped)
    assert reloaded.segments[0].raw_text == "assigned far path"

    tr = _make_translator(tr_cache)
    chunk = [
        SubtitleProcessData(
            index=1,
            original_text=reloaded.segments[0].text,
            raw_text=reloaded.segments[0].raw_text,
        )
    ]
    sys_prompt = tr._build_system_prompt(chunk)
    assert "<raw_asr_reference>" in sys_prompt
    assert "assigned far path" in sys_prompt
    tr.stop()
