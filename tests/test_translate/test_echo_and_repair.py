"""Offline unit tests for V1.3 echo anchoring, targeted repair, and translator integration."""

import json
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List

import httpx
import openai
import pytest
from diskcache import Cache

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.entities import SubtitleProcessData
from videocaptioner.core.llm import client as llm_client
from videocaptioner.core.llm.client import (
    LLMBudgetExceededError,
    get_active_llm_budget,
    llm_budget_scope,
)
from videocaptioner.core.llm.context import (
    clear_task_context,
    get_task_context,
    set_task_context,
)
from videocaptioner.core.prompts import get_prompt
from videocaptioner.core.translate.base import TRANSLATE_CACHE_SCHEMA_VERSION
from videocaptioner.core.translate.factory import TranslatorFactory
from videocaptioner.core.translate.glossary import (
    ChapterContext,
    GlossaryEntry,
    VideoContextBundle,
)
from videocaptioner.core.translate.llm_translator import LLMTranslator
from videocaptioner.core.translate.repair import (
    ECHO_SIMILARITY_THRESHOLD,
    DuplicateJSONKeyError,
    RepairBudgetTracker,
    estimate_spoken_speed_ratio,
    is_likely_untranslated,
    normalize_echo_tokens,
    parse_json_strict_keys,
    run_targeted_repairs,
    text_skeleton_similarity,
    validate_echo_batch,
)
from videocaptioner.core.translate.types import TargetLanguage, TranslatorType
from videocaptioner.core.utils import cache as cache_mod


def _fake_chat_response(content: str) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        model_dump=lambda: {"choices": [{"message": {"content": content}}]},
    )


@pytest.fixture
def isolated_cache(tmp_path, monkeypatch):
    tr_cache = Cache(str(tmp_path / "tr_cache"))
    monkeypatch.setattr(
        "videocaptioner.core.translate.base.get_translate_cache", lambda: tr_cache
    )
    cache_mod.disable_cache()
    yield tr_cache
    cache_mod.disable_cache()
    tr_cache.close()


def test_schema_version_and_standard_echo_prompt():
    assert TRANSLATE_CACHE_SCHEMA_VERSION == "v3"
    prompt = get_prompt(
        "translate/standard_echo",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE.value,
        custom_prompt="保留 Wayfinder",
    )
    assert "40% off" in prompt and "打六折" in prompt
    assert "Wayfinder" in prompt
    assert "grill-me" in prompt
    assert "<chapter_context_readonly>" in prompt
    assert '"src"' in prompt and '"tr"' in prompt
    assert "保留 Wayfinder" in prompt


def test_text_skeleton_similarity_and_untranslated_detection():
    # Minor punctuation/casing differences remain high similarity
    assert (
        text_skeleton_similarity(
            "I think I figured out a way to plan work!",
            "i think i figured out a way to plan work",
        )
        >= ECHO_SIMILARITY_THRESHOLD
    )
    # Merged adjacent sentences drop well below 0.85
    assert (
        text_skeleton_similarity(
            "First sentence here. And now a completely different second sentence follows.",
            "First sentence here.",
        )
        < ECHO_SIMILARITY_THRESHOLD
    )

    # 4+ Latin words and >= 20 ASCII letters copied verbatim into Chinese -> flagged
    src_en = "This complete English sentence was never translated at all."
    assert is_likely_untranslated(src_en, src_en, TargetLanguage.SIMPLIFIED_CHINESE)
    assert is_likely_untranslated(src_en, src_en, TargetLanguage.JAPANESE)
    assert is_likely_untranslated(src_en, src_en, TargetLanguage.KOREAN)

    # Properly translated Chinese containing English tech terms -> NOT flagged
    assert not is_likely_untranslated(
        src_en,
        "这句完整的 English 句子已经被正常翻译了。",
        TargetLanguage.SIMPLIFIED_CHINESE,
    )

    # Short proper nouns / acronyms -> NOT flagged
    assert not is_likely_untranslated(
        "Wayfinder CLI", "Wayfinder CLI", TargetLanguage.SIMPLIFIED_CHINESE
    )
    assert not is_likely_untranslated(
        "Claude Code PR", "Claude Code PR", TargetLanguage.SIMPLIFIED_CHINESE
    )

    # URLs (even with 4+ path segments) -> NOT flagged
    url = "https://github.com/WEIFENG2333/VideoCaptioner/issues/123"
    assert not is_likely_untranslated(url, url, TargetLanguage.SIMPLIFIED_CHINESE)

    # Non-CJK target -> NOT flagged
    assert not is_likely_untranslated(src_en, src_en, TargetLanguage.ENGLISH)


def test_estimate_spoken_speed_ratio():
    # 20 CJK chars + 1 Latin word (2.2) + 1 digit group (1.5) = 23.7 equiv chars
    # natural_s = 23.7 / 4.3 ~= 5.5116s; in 2.5s slot -> ratio ~= 2.2046
    tr = "这段测试句子包含二十个中文字符还有中文句 Wayfinder 2026"
    ratio = estimate_spoken_speed_ratio(tr, 2500)
    assert ratio > 1.7
    assert estimate_spoken_speed_ratio("你好世界", 0) == 1.0


def test_validate_echo_batch_rules():
    subtitle_dict = {
        "1": "I think I figured out a way to plan any size of work with an agent.",
        "2": "And then we review every single ticket carefully before coding.",
        "3": "It is 40% off right now.",
    }

    # 1. Valid echo batch passes
    ok_resp = {
        "1": {
            "src": "I think I figured out a way to plan any size of work with an agent.",
            "tr": "我觉得我找到了一种用 Agent 规划任意规模工作的方法。",
        },
        "2": {
            "src": "And then we review every single ticket carefully before coding.",
            "tr": "然后在写代码前，我们会仔细审阅每一张工单。",
        },
        "3": {
            "src": "It is 40% off right now.",
            "tr": "现在正好打六折。",
        },
    }
    res_ok = validate_echo_batch(
        ok_resp, subtitle_dict, TargetLanguage.SIMPLIFIED_CHINESE
    )
    assert res_ok.is_valid
    assert res_ok.flagged == {}
    assert res_ok.accepted["3"] == "现在正好打六折。"

    # 2. Merged lines cause src similarity < 0.85 -> flagged echo_mismatch, sibling keys still accepted
    merged_resp = dict(ok_resp)
    merged_resp["2"] = {
        "src": "And then we review every single ticket carefully before coding. It is 40% off right now. Extra merged text.",
        "tr": "然后我们审阅每张工单顺便打六折。",
    }
    res_mismatch = validate_echo_batch(
        merged_resp, subtitle_dict, TargetLanguage.SIMPLIFIED_CHINESE
    )
    assert not res_mismatch.is_valid
    assert res_mismatch.flagged == {"2": "echo_mismatch"}
    assert set(res_mismatch.accepted.keys()) == {"1", "3"}

    # 3. Extra unknown key (e.g. 0-based index shift) rejects entire batch
    shifted_resp = {
        "0": ok_resp["1"],
        "1": ok_resp["2"],
        "2": ok_resp["3"],
    }
    res_extra = validate_echo_batch(
        shifted_resp, subtitle_dict, TargetLanguage.SIMPLIFIED_CHINESE
    )
    assert not res_extra.is_valid
    assert res_extra.has_extra_keys
    assert res_extra.accepted == {}

    # 4. Untranslated 4+ word English copy is flagged
    untr_resp = dict(ok_resp)
    untr_resp["2"] = {
        "src": subtitle_dict["2"],
        "tr": subtitle_dict["2"],
    }
    res_untr = validate_echo_batch(
        untr_resp, subtitle_dict, TargetLanguage.SIMPLIFIED_CHINESE
    )
    assert not res_untr.is_valid
    assert res_untr.flagged == {"2": "untranslated"}
    assert "2" not in res_untr.accepted

    # 5. Leaked editor note or empty 'tr' rejected
    leaked_resp = dict(ok_resp)
    leaked_resp["3"] = {"src": subtitle_dict["3"], "tr": "（与上一句合并处理）"}
    res_leaked = validate_echo_batch(
        leaked_resp, subtitle_dict, TargetLanguage.SIMPLIFIED_CHINESE
    )
    assert not res_leaked.is_valid
    assert res_leaked.flagged == {"3": "invalid_tr"}

    # 6. Missing 'src' on all keys: rejected initially, accepted ONLY with allow_missing_echo_fallback=True
    no_src_resp = {
        "1": {"tr": "第一句译文"},
        "2": {"tr": "第二句译文"},
        "3": {"tr": "现在打六折"},
    }
    res_no_src = validate_echo_batch(
        no_src_resp,
        subtitle_dict,
        TargetLanguage.SIMPLIFIED_CHINESE,
        allow_missing_echo_fallback=False,
    )
    assert not res_no_src.is_valid
    assert res_no_src.accepted == {}
    assert all(v == "missing_echo" for v in res_no_src.flagged.values())

    res_fallback = validate_echo_batch(
        no_src_resp,
        subtitle_dict,
        TargetLanguage.SIMPLIFIED_CHINESE,
        allow_missing_echo_fallback=True,
    )
    assert res_fallback.is_valid
    assert res_fallback.accepted == {
        "1": "第一句译文",
        "2": "第二句译文",
        "3": "现在打六折",
    }

    # Fallback MUST NOT trigger if any item is untranslated
    no_src_untr = dict(no_src_resp)
    no_src_untr["2"] = {"tr": subtitle_dict["2"]}
    res_no_fallback = validate_echo_batch(
        no_src_untr,
        subtitle_dict,
        TargetLanguage.SIMPLIFIED_CHINESE,
        allow_missing_echo_fallback=True,
    )
    assert not res_no_fallback.is_valid
    assert res_no_fallback.flagged["2"] == "untranslated"


def test_targeted_repair_speed_trim_guardrails_and_budget_cap(monkeypatch):
    # Build 40 items -> 5% budget cap = 2 repairs total
    items: List[SubtitleProcessData] = []
    for i in range(1, 41):
        items.append(
            SubtitleProcessData(
                index=i,
                original_text=f"Normal sentence number {i}.",
                translated_text=f"普通句子第{i}条。",
                start_time=(i - 1) * 3000,
                end_time=i * 3000,
            )
        )

    # Item 5: short question with slot < 2500ms (1200ms) -> MUST be hard-skipped even if ratio > 1.7!
    items[4] = SubtitleProcessData(
        index=5,
        original_text="What is Wayfinder?",
        translated_text="Wayfinder 到底是什么工具呢？",
        start_time=12000,
        end_time=13200,  # 1200ms < 2500ms
    )
    assert estimate_spoken_speed_ratio(items[4].translated_text, 1200) > 1.7

    # Item 6: slot >= 2500ms but len < 12 -> MUST be skipped
    items[5] = SubtitleProcessData(
        index=6,
        original_text="API CLI SDK",
        translated_text="API CLI SDK",  # 11 chars < 12
        start_time=14000,
        end_time=16600,
    )

    # Items 10, 15, 20, 25: eligible long fast sentences (slot >= 2500ms, len >= 12, ratio > 1.7)
    # Item 20 has highest ratio, item 10 second highest, items 15 & 25 lower
    items[9] = SubtitleProcessData(
        index=10,
        original_text="Fast sentence ten with many details to explain quickly.",
        translated_text="这是一段语速很快的长句，包含大量非常冗余的书面表达，需要适度凝练一下。",  # 34 chars / 2.6s -> ~3.04x
        start_time=27000,
        end_time=29600,
    )
    items[14] = SubtitleProcessData(
        index=15,
        original_text="Fast sentence fifteen with moderate excess words.",
        translated_text="这是一段稍微偏长一点的中文译文，总共大约二十五个汉字左右。",  # 28 chars / 3.0s -> ~2.17x
        start_time=42000,
        end_time=45000,
    )
    items[19] = SubtitleProcessData(
        index=20,
        original_text="Fastest sentence twenty packed with extra phrasing.",
        translated_text="这是全场语速最快的超级冗长句子，里面塞满了特别多可以删掉的书面废话外壳以及重复修辞表达。",  # 43 chars / 2.5s -> ~4.0x
        start_time=57000,
        end_time=59500,
    )
    items[24] = SubtitleProcessData(
        index=25,
        original_text="Fast sentence twenty five slightly over threshold.",
        translated_text="这段译文也略微超过阈值限制，包含二十四个左右的中文字。",  # 26 chars / 3.0s -> ~2.01x
        start_time=72000,
        end_time=75000,
    )

    called_keys: List[str] = []

    def fake_repair_llm(*, messages, model, **kwargs):
        payload = json.loads(messages[-1]["content"])
        k = next(iter(payload.keys()))
        called_keys.append(k)
        return _fake_chat_response(json.dumps({k: f"凝练后的第{k}句事实保留"}, ensure_ascii=False))

    monkeypatch.setattr("videocaptioner.core.translate.repair.call_llm", fake_repair_llm)

    # Case A: 0 structural failures -> budget = int(40 * 0.05) = 2 -> only top-2 (20 and 10)
    repairs = run_targeted_repairs(
        items,
        structural_failed_indices=[],
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        context_bundle=None,
        max_repair_ratio=0.05,
        speed_trim_threshold=1.7,
        speed_trim_min_slot_ms=2500,
        thread_num=2,
    )
    assert set(called_keys) == {"20", "10"}
    assert "5" not in repairs  # short question hard-skipped
    assert "6" not in repairs  # len < 12 skipped
    assert set(repairs.keys()) == {10, 20}

    # Case B: 1 structural failure -> Stage 1 repairs index 3, leaving budget = 2 - 1 = 1 -> only #20 trimmed!
    called_keys.clear()
    seen_system_prompts: Dict[str, str] = {}

    def fake_repair_with_struct(*, messages, model, **kwargs):
        payload = json.loads(messages[-1]["content"])
        k = next(iter(payload.keys()))
        called_keys.append(k)
        seen_system_prompts[k] = messages[0]["content"]
        if k == "3":
            return _fake_chat_response(
                json.dumps(
                    {
                        "3": {
                            "src": items[2].original_text,
                            "tr": "结构补翻后的第三句。",
                        }
                    },
                    ensure_ascii=False,
                )
            )
        return _fake_chat_response(json.dumps({k: "凝练后的第20句要点"}, ensure_ascii=False))

    monkeypatch.setattr(
        "videocaptioner.core.translate.repair.call_llm", fake_repair_with_struct
    )
    repairs_b = run_targeted_repairs(
        items,
        structural_failed_indices=[3],
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        context_bundle=None,
        max_repair_ratio=0.05,
        thread_num=2,
    )
    assert set(repairs_b.keys()) == {3, 20}
    assert repairs_b[3] == "结构补翻后的第三句。"
    # Verify ±2 surrounding context lines were provided to Stage-1 repair
    assert "Normal sentence number 1." in seen_system_prompts["3"]
    assert "Normal sentence number 2." in seen_system_prompts["3"]
    assert "Normal sentence number 4." in seen_system_prompts["3"]
    assert "仅供参考语境与术语，请勿翻译它们" in seen_system_prompts["3"]


def test_speed_trim_non_fatal_fallback_on_error_or_longer_output(monkeypatch):
    items = [
        SubtitleProcessData(
            index=i,
            original_text=f"Line {i}",
            translated_text="普通短句。",
            start_time=(i - 1) * 3000,
            end_time=i * 3000,
        )
        for i in range(1, 41)
    ]
    orig_fast_1 = "这是一段语速过快需要凝练的长句，里面有很多可以精简的书面表达外壳。"
    orig_fast_2 = "这是第二段语速非常快需要凝练的长句，也包含很多可以删减的书面冗词。"
    items[9] = SubtitleProcessData(
        index=10,
        original_text="Fast line ten",
        translated_text=orig_fast_1,
        start_time=27000,
        end_time=29600,
    )
    items[19] = SubtitleProcessData(
        index=20,
        original_text="Fast line twenty",
        translated_text=orig_fast_2,
        start_time=57000,
        end_time=59500,
    )

    def flaky_trim_llm(*, messages, model, **kwargs):
        payload = json.loads(messages[-1]["content"])
        k = next(iter(payload.keys()))
        if k == "20":
            raise RuntimeError("Transient gateway timeout")
        # Return output LONGER than original -> must be rejected silently
        return _fake_chat_response(
            json.dumps({k: orig_fast_1 + "额外又多写了一大堆废话"}, ensure_ascii=False)
        )

    monkeypatch.setattr("videocaptioner.core.translate.repair.call_llm", flaky_trim_llm)
    repairs = run_targeted_repairs(
        items,
        structural_failed_indices=[],
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        context_bundle=None,
        max_repair_ratio=0.05,
    )
    # Neither threw nor replaced with bad/longer text
    assert repairs == {}


def test_llm_translator_echo_repair_and_context_integration(isolated_cache, monkeypatch):
    bundle = VideoContextBundle(
        video_summary="AI 编码工作流实战演示",
        glossary=[
            GlossaryEntry(
                source="grill-me",
                target="grill-me 追问技能",
                note="需求澄清技能",
                priority=100,
            ),
            GlossaryEntry(
                source="Wayfinder",
                target="Wayfinder",
                note="保留英文项目名",
                priority=100,
            ),
        ],
        chapters=[
            ChapterContext(
                chapter_index=0,
                start_ms=0,
                end_ms=60000,
                summary="开场介绍 Wayfinder 与 grill-me 技能",
                title="Intro",
                perspective_notes="主讲人朗读屏幕 AI 提问时加引导词",
            )
        ],
    )

    # Verify TranslatorFactory forwards all V1.3 kwargs while keeping defaults disabled
    default_tr = TranslatorFactory.create_translator(
        TranslatorType.OPENAI, model="gpt-test"
    )
    assert isinstance(default_tr, LLMTranslator)
    assert default_tr.echo_anchoring is False
    assert default_tr.enable_targeted_repair is False
    assert default_tr.context_bundle is None
    default_tr.stop()

    tr = TranslatorFactory.create_translator(
        TranslatorType.OPENAI,
        thread_num=1,
        batch_num=20,
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        model="gpt-test",
        echo_anchoring=True,
        enable_targeted_repair=True,
        context_bundle=bundle,
        max_repair_ratio=0.10,  # 20 items * 0.10 = 2 total budget (1 structural + 1 speed trim)
        speed_trim_threshold=1.7,
        speed_trim_min_slot_ms=2500,
    )
    assert isinstance(tr, LLMTranslator)
    tr._cache = isolated_cache

    # Build 20 segments:
    # - Seg 2 triggers echo_mismatch across both batch attempts -> rescued by Stage-1 single-item repair
    # - Seg 4 triggers untranslated copy on attempt 1 -> fixed on batch attempt 2
    # - Seg 10 is fast long sentence (slot=2600ms, ratio > 1.7) -> condensed in _post_translate_all Stage-2
    # - Seg 12 is short question (slot=1200ms) -> hard-skipped
    # - Seg 15 is another fast long sentence (lower ratio than seg 10) -> skipped because budget=2-1=1!
    segs: List[ASRDataSeg] = []
    for i in range(1, 21):
        start_ms = (i - 1) * 3000
        end_ms = start_ms + 2800
        text = f"Sentence {i} uses grill-me inside Wayfinder."
        if i == 4:
            text = "This whole English sentence should never remain untranslated."
        elif i == 10:
            end_ms = start_ms + 2600
        elif i == 12:
            text = "What is Wayfinder?"
            end_ms = start_ms + 1200
        elif i == 15:
            end_ms = start_ms + 2800
        segs.append(ASRDataSeg(text, start_ms, end_ms))

    batch_calls: List[Dict[str, str]] = []
    batch_system_prompts: List[str] = []

    def fake_batch_llm(*, messages, model, **kwargs):
        batch_system_prompts.append(messages[0]["content"])
        req = json.loads(messages[-1]["content"])
        batch_calls.append(req)
        out: Dict[str, Any] = {}
        for k, orig in req.items():
            if k == "2":
                # Persistent echo_mismatch on both batch attempts
                out[k] = {
                    "src": "Completely unrelated merged hallucinated text for another line.",
                    "tr": "错行合并的译文",
                }
            elif k == "4" and len(batch_calls) == 1:
                # Untranslated English copy on attempt 1
                out[k] = {"src": orig, "tr": orig}
            elif k == "10":
                out[k] = {
                    "src": orig,
                    "tr": "这是第十句超级冗长的书面化表达译文，包含非常多可以删去的废话外壳和重复说明。",
                }
            elif k == "12":
                out[k] = {"src": orig, "tr": "Wayfinder 到底是什么东西？"}
            elif k == "15":
                out[k] = {
                    "src": orig,
                    "tr": "这是第十五句稍微有点偏长的中文译文，语速略微高于一点七倍。",
                }
            else:
                out[k] = {"src": orig, "tr": f"第{k}句中文译文。"}
        return _fake_chat_response(json.dumps(out, ensure_ascii=False))

    repair_calls: List[str] = []

    def fake_repair_llm(*, messages, model, **kwargs):
        req = json.loads(messages[-1]["content"])
        k = next(iter(req.keys()))
        repair_calls.append(k)
        if k == "2":
            return _fake_chat_response(
                json.dumps(
                    {
                        "2": {
                            "src": segs[1].text,
                            "tr": "第2句通过单条补翻精准修复。",
                        }
                    },
                    ensure_ascii=False,
                )
            )
        return _fake_chat_response(
            json.dumps({k: "第十句精简保留核心事实。"}, ensure_ascii=False)
        )

    monkeypatch.setattr(
        "videocaptioner.core.translate.llm_translator.call_llm", fake_batch_llm
    )
    monkeypatch.setattr(
        "videocaptioner.core.translate.repair.call_llm", fake_repair_llm
    )

    result = tr.translate_subtitle(ASRData(segs))

    # Prompt included chapter context & matched glossary
    assert "<chapter_context_readonly>" in batch_system_prompts[0]
    assert "<batch_terminology_data>" in batch_system_prompts[0]
    assert "grill-me 追问技能" in batch_system_prompts[0]

    # Batch ran 2 steps: step 1 got all except 2 & 4; step 2 retried only 2 & 4, fixing 4
    assert len(batch_calls) == 2
    assert set(batch_calls[1].keys()) == {"2", "4"}

    # Repair ran Stage 1 for "2", then Stage 2 for "10" ONLY (budget = 2 - 1 = 1; "12" <2.5s skipped; "15" cut by budget)
    assert repair_calls == ["2", "10"]
    assert result.segments[1].translated_text == "第2句通过单条补翻精准修复。"
    assert result.segments[3].translated_text == "第4句中文译文。"
    assert result.segments[9].translated_text == "第十句精简保留核心事实。"
    assert result.segments[11].translated_text == "Wayfinder 到底是什么东西？"
    assert (
        result.segments[14].translated_text
        == "这是第十五句稍微有点偏长的中文译文，语速略微高于一点七倍。"
    )
    tr.stop()


def test_echo_repair_exhausted_still_raises_p0_error(isolated_cache, monkeypatch):
    tr = LLMTranslator(
        thread_num=1,
        batch_num=5,
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        model="gpt-test",
        custom_prompt="",
        is_reflect=False,
        update_callback=None,
        echo_anchoring=True,
        enable_targeted_repair=True,
    )
    tr._cache = isolated_cache

    monkeypatch.setattr(
        "videocaptioner.core.translate.llm_translator.call_llm",
        lambda **kw: _fake_chat_response(
            json.dumps(
                {
                    "1": {"src": "Totally wrong source text here", "tr": "错位译文"}
                },
                ensure_ascii=False,
            )
        ),
    )
    monkeypatch.setattr(
        "videocaptioner.core.translate.repair.call_llm",
        lambda **kw: _fake_chat_response(
            json.dumps({"1": {"src": "Still wrong", "tr": ""}}, ensure_ascii=False)
        ),
    )

    asr = ASRData([ASRDataSeg("Actual original source sentence.", 0, 2000)])
    with pytest.raises(RuntimeError, match="Translation failed"):
        tr.translate_subtitle(asr)
    tr.stop()


def test_echo_missing_src_graceful_fallback_in_translator(isolated_cache, monkeypatch):
    tr = LLMTranslator(
        thread_num=1,
        batch_num=5,
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        model="gpt-test",
        custom_prompt="",
        is_reflect=False,
        update_callback=None,
        echo_anchoring=True,
        enable_targeted_repair=True,
    )
    tr._cache = isolated_cache

    batch_attempts = 0

    def gateway_without_src(*, messages, model, **kwargs):
        nonlocal batch_attempts
        batch_attempts += 1
        return _fake_chat_response(
            json.dumps(
                {
                    "1": {"tr": "第一句兼容网关译文"},
                    "2": {"tr": "第二句兼容网关译文"},
                },
                ensure_ascii=False,
            )
        )

    repair_called = False

    def fail_if_repair_called(**kwargs):
        nonlocal repair_called
        repair_called = True
        raise AssertionError("Should not invoke single-item repair on missing_echo fallback")

    monkeypatch.setattr(
        "videocaptioner.core.translate.llm_translator.call_llm", gateway_without_src
    )
    monkeypatch.setattr(
        "videocaptioner.core.translate.repair.call_llm", fail_if_repair_called
    )

    asr = ASRData(
        [
            ASRDataSeg("First line here.", 0, 2000),
            ASRDataSeg("Second line here.", 2000, 4000),
        ]
    )
    out = tr.translate_subtitle(asr)
    assert batch_attempts == 2
    assert not repair_called
    assert tr.degraded_missing_echo_chunks == 1
    assert [s.translated_text for s in out.segments] == [
        "第一句兼容网关译文",
        "第二句兼容网关译文",
    ]
    tr.stop()


def test_parse_json_strict_keys_nested_malformed_and_duplicate_detection():
    # 1. Malformed multi-item echo JSON (trailing comma + colons/braces inside string values)
    # MUST repair cleanly without false-positive DuplicateJSONKeyError on nested "src"/"tr"
    malformed_echo = (
        '{"1": {"src": "hello: {world}", "tr": "你好：世界"}, '
        '"2": {"src": "say \\"hi\\": ok", "tr": "说你好"},}'
    )
    parsed_echo = parse_json_strict_keys(malformed_echo)
    assert parsed_echo["1"]["tr"] == "你好：世界"
    assert parsed_echo["2"]["tr"] == "说你好"

    # 2. Malformed multi-item reflect JSON (trailing comma) must also repair cleanly
    malformed_reflect = (
        '{"1": {"initial_translation": "a", "native_translation": "甲"}, '
        '"2": {"initial_translation": "b", "native_translation": "乙"},}'
    )
    parsed_reflect = parse_json_strict_keys(malformed_reflect)
    assert parsed_reflect["1"]["native_translation"] == "甲"
    assert parsed_reflect["2"]["native_translation"] == "乙"

    # 3. Genuine duplicate top-level key inside malformed echo JSON MUST still raise DuplicateJSONKeyError
    dup_malformed_echo = (
        '{"1": {"src": "hello", "tr": "甲"}, '
        '"1": {"src": "world", "tr": "乙"},}'
    )
    with pytest.raises(DuplicateJSONKeyError) as exc_info:
        parse_json_strict_keys(dup_malformed_echo)
    assert exc_info.value.duplicate_keys == ["1"]


def test_speed_trim_threadpool_propagates_llm_budget_contextvar(monkeypatch):
    items = [
        SubtitleProcessData(
            index=i,
            original_text=f"Line {i}",
            translated_text="普通短句。",
            start_time=(i - 1) * 3000,
            end_time=i * 3000,
        )
        for i in range(1, 41)
    ]
    items[9] = SubtitleProcessData(
        index=10,
        original_text="Fast line ten",
        translated_text="这是一段语速很快的长句，里面塞满了非常多可以精简的书面表达外壳。",
        start_time=27000,
        end_time=29600,
    )
    items[19] = SubtitleProcessData(
        index=20,
        original_text="Fast line twenty",
        translated_text="这是第二段语速很快的长句，里面同样塞满了非常多可以精简的书面废话。",
        start_time=57000,
        end_time=59500,
    )

    observed_budgets: List[Any] = []

    def fake_trim_llm(*, messages, model, **kwargs):
        observed_budgets.append(get_active_llm_budget())
        payload = json.loads(messages[-1]["content"])
        k = next(iter(payload.keys()))
        return _fake_chat_response(
            json.dumps({k: f"精简第{k}句核心意思"}, ensure_ascii=False)
        )

    monkeypatch.setattr("videocaptioner.core.translate.repair.call_llm", fake_trim_llm)

    with llm_budget_scope(max_attempts=10) as active_budget:
        repairs = run_targeted_repairs(
            items,
            structural_failed_indices=[],
            model="gpt-test",
            target_language=TargetLanguage.SIMPLIFIED_CHINESE,
            context_bundle=None,
            max_repair_ratio=0.05,
            thread_num=2,
        )

    assert set(repairs.keys()) == {10, 20}
    assert len(observed_budgets) == 2
    assert all(b is active_budget for b in observed_budgets)


def test_mixed_numeric_and_non_numeric_keys_do_not_raise_typeerror(isolated_cache):
    tr = LLMTranslator(
        thread_num=1,
        batch_num=3,
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        model="gpt-test",
        custom_prompt="",
        is_reflect=False,
        update_callback=None,
    )
    tr._cache = isolated_cache
    ok, err = tr._validate_llm_response(
        {"1": "第一句", "extra_str_key": "意外键"}, {"1": "One", "2": "Two"}
    )
    assert not ok
    assert "extra_str_key" in err
    tr.stop()


def test_validate_echo_batch_rejects_negation_and_number_swaps_and_tracks_degraded_flag():
    # Counterexample 1: negation swap ("do not delete" vs "do delete") has >0.96 skeleton sim
    neg_subtitles = {
        "1": "Make sure you do not delete the real lesson from the database.",
        "2": "Make sure you do delete the real lesson from the database.",
    }
    assert text_skeleton_similarity(neg_subtitles["1"], neg_subtitles["2"]) > 0.95
    swapped_neg = {
        "1": {"src": neg_subtitles["2"], "tr": "确保你要删除数据库里的真实课程。"},
        "2": {"src": neg_subtitles["1"], "tr": "确保你不要删除数据库里的真实课程。"},
    }
    res_neg = validate_echo_batch(
        swapped_neg, neg_subtitles, TargetLanguage.SIMPLIFIED_CHINESE
    )
    assert not res_neg.is_valid
    assert res_neg.accepted == {}
    assert res_neg.flagged == {"1": "echo_mismatch", "2": "echo_mismatch"}
    assert not res_neg.degraded_missing_echo

    # Counterexample 2: numeric swap ("15" vs "50") has >0.98 skeleton sim
    num_subtitles = {
        "1": "Please delete exactly 15 entries from the production table.",
        "2": "Please delete exactly 50 entries from the production table.",
    }
    assert text_skeleton_similarity(num_subtitles["1"], num_subtitles["2"]) > 0.95
    swapped_num = {
        "1": {"src": num_subtitles["2"], "tr": "请从生产表精准删除 50 条记录。"},
        "2": {"src": num_subtitles["1"], "tr": "请从生产表精准删除 15 条记录。"},
    }
    res_num = validate_echo_batch(
        swapped_num, num_subtitles, TargetLanguage.SIMPLIFIED_CHINESE
    )
    assert not res_num.is_valid
    assert res_num.accepted == {}
    assert res_num.flagged == {"1": "echo_mismatch", "2": "echo_mismatch"}

    # Punctuation / curly quotes / dash / case normalization still passes cleanly
    assert normalize_echo_tokens(
        "Use the grill-me skill — don’t skip it!"
    ) == normalize_echo_tokens("use the grill-me skill - don't skip it")
    res_punct = validate_echo_batch(
        {
            "1": {
                "src": "use the grill-me skill - don't skip it",
                "tr": "用一下 grill-me 技能，别跳过。",
            }
        },
        {"1": "Use the grill-me skill — don’t skip it!"},
        TargetLanguage.SIMPLIFIED_CHINESE,
    )
    assert res_punct.is_valid
    assert not res_punct.degraded_missing_echo

    # Fallback sets explicit degraded_missing_echo=True
    res_deg = validate_echo_batch(
        {"1": {"tr": "用一下 grill-me 技能。"}},
        {"1": "Use the grill-me skill."},
        TargetLanguage.SIMPLIFIED_CHINESE,
        allow_missing_echo_fallback=True,
    )
    assert res_deg.is_valid
    assert res_deg.degraded_missing_echo is True


def test_shared_repair_budget_caps_stage1_structural_and_counts_http_attempts(
    isolated_cache, monkeypatch
):
    # 100 items with max_repair_ratio=0.05 -> strict cap of 5 unique items across Stage 1 + Stage 2
    items: List[SubtitleProcessData] = []
    for i in range(1, 101):
        items.append(
            SubtitleProcessData(
                index=i,
                original_text=f"Sentence number {i} in the demo.",
                translated_text=f"演示中的第{i}句译文。",
                start_time=(i - 1) * 3000,
                end_time=i * 3000,
            )
        )
    # Also make item 90 eligible for Stage-2 speed-trim -> must be skipped when Stage 1 exhausts budget!
    items[89] = SubtitleProcessData(
        index=90,
        original_text="Fast sentence ninety with lots of filler.",
        translated_text="这是第九十句语速超快的冗长书面译文，包含很多可以精简删去的废话外壳。",
        start_time=267000,
        end_time=269600,
    )

    structural_failures = [10, 20, 30, 40, 50, 60]
    tracker = RepairBudgetTracker(total_items=len(items), max_repair_ratio=0.05)
    calls_per_key: Dict[str, int] = {}

    def fake_repair_llm(*, messages, model, **kwargs):
        req = json.loads(messages[-1]["content"])
        k = next(iter(req.keys()))
        calls_per_key[k] = calls_per_key.get(k, 0) + 1
        # Item 20 fails 1st attempt with empty tr, succeeds on 2nd attempt -> tests http_attempts != repaired_ids
        if k == "20" and calls_per_key[k] == 1:
            return _fake_chat_response(json.dumps({"20": {"src": items[19].original_text, "tr": ""}}))
        return _fake_chat_response(
            json.dumps(
                {k: {"src": items[int(k) - 1].original_text, "tr": f"修复后的第{k}句"}},
                ensure_ascii=False,
            )
        )

    monkeypatch.setattr("videocaptioner.core.translate.repair.call_llm", fake_repair_llm)

    repairs = run_targeted_repairs(
        items,
        structural_failed_indices=structural_failures,
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        context_bundle=None,
        max_repair_ratio=0.05,
        budget_tracker=tracker,
    )

    assert len(repairs) == 5
    assert set(repairs.keys()) == {10, 20, 30, 40, 50}
    assert tracker.repaired_ids == {10, 20, 30, 40, 50}
    assert tracker.skipped_over_budget == [60]
    assert "60" not in calls_per_key
    assert "90" not in calls_per_key  # Stage-2 skipped because 0 budget remains
    assert tracker.logical_repair_calls == 6  # 4*1 + 1*2 logical calls for 5 unique items
    assert tracker.http_attempts == 0  # monkeypatched call_llm dispatches 0 real SDK HTTP requests
    assert tracker.snapshot()["logical_repair_calls"] == 6

    # Also verify max_http_attempts and expired deadline guardrails
    http_limited = RepairBudgetTracker(
        total_items=100, max_repair_ratio=0.05, max_http_attempts=2
    )
    assert http_limited.try_reserve_item(1) and http_limited.try_consume_http_attempt(1)
    assert http_limited.try_reserve_item(2) and http_limited.try_consume_http_attempt(2)
    assert not http_limited.try_reserve_item(3)
    assert http_limited.skipped_over_budget == [3]

    expired = RepairBudgetTracker(
        total_items=100, max_repair_ratio=0.05, deadline_monotonic=0.0
    )
    assert not expired.try_reserve_item(1)
    assert expired.skipped_over_budget == [1]

    # Verify LLMTranslator surfaces explicit attributable error when Stage-1 failures breach 5% cap
    tr = LLMTranslator(
        thread_num=1,
        batch_num=50,
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        model="gpt-test",
        custom_prompt="",
        is_reflect=False,
        update_callback=None,
        echo_anchoring=True,
        enable_targeted_repair=True,
        max_repair_ratio=0.05,
    )
    tr._cache = isolated_cache

    bad_keys = {"10", "20", "30", "40", "50", "60"}

    def batch_with_6_failures(*, messages, model, **kwargs):
        req = json.loads(messages[-1]["content"])
        out = {}
        for k, orig in req.items():
            if k in bad_keys:
                out[k] = {"src": "Completely mismatched echo line", "tr": "错位译文"}
            else:
                out[k] = {"src": orig, "tr": f"第{k}句译文"}
        return _fake_chat_response(json.dumps(out, ensure_ascii=False))

    repair_called_for: List[str] = []

    def repair_always_ok(*, messages, model, **kwargs):
        req = json.loads(messages[-1]["content"])
        k = next(iter(req.keys()))
        repair_called_for.append(k)
        return _fake_chat_response(
            json.dumps({k: {"src": req[k], "tr": f"修复{k}"}}, ensure_ascii=False)
        )

    monkeypatch.setattr(
        "videocaptioner.core.translate.llm_translator.call_llm", batch_with_6_failures
    )
    monkeypatch.setattr(
        "videocaptioner.core.translate.repair.call_llm", repair_always_ok
    )

    asr = ASRData(
        [ASRDataSeg(f"Sentence {i} text.", (i - 1) * 2000, i * 2000) for i in range(1, 101)]
    )
    with pytest.raises(RuntimeError, match="repair budget exhausted"):
        tr.translate_subtitle(asr)
    assert tr.last_repair_budget is not None
    assert len(tr.last_repair_budget.reserved_ids) == 5
    assert tr.last_repair_budget.skipped_over_budget == [60]
    assert len(repair_called_for) == 5
    tr.stop()


def test_chapter_boundary_first_batch_splitting(isolated_cache, monkeypatch):
    bundle = VideoContextBundle(
        video_summary="三章技术视频",
        chapters=[
            ChapterContext(
                chapter_index=0,
                start_ms=0,
                end_ms=10000,
                summary="第一章：环境搭建摘要",
                title="Setup",
                perspective_notes="第一章视角说明",
            ),
            ChapterContext(
                chapter_index=1,
                start_ms=10000,
                end_ms=20000,
                summary="第二章：核心原理摘要",
                title="Core",
                perspective_notes="第二章视角说明",
            ),
            ChapterContext(
                chapter_index=2,
                start_ms=20000,
                end_ms=30000,
                summary="第三章：上线部署摘要",
                title="Deploy",
                perspective_notes="第三章视角说明",
            ),
        ],
    )

    tr = LLMTranslator(
        thread_num=1,
        batch_num=6,  # Larger than any chapter, yet chapters MUST NOT be mixed!
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        model="gpt-test",
        custom_prompt="",
        is_reflect=False,
        update_callback=None,
        echo_anchoring=True,
        context_bundle=bundle,
    )
    tr._cache = isolated_cache

    segs = [
        # Chapter 0 (4 items)
        ASRDataSeg("Ch0 line 1.", 0, 2000),
        ASRDataSeg("Ch0 line 2.", 2000, 4000),
        ASRDataSeg("Ch0 line 3.", 4000, 6000),
        ASRDataSeg("Ch0 line 4.", 6000, 8000),
        # Chapter 1 (3 items)
        ASRDataSeg("Ch1 line 5.", 10000, 12000),
        ASRDataSeg("Ch1 line 6.", 12000, 14000),
        ASRDataSeg("Ch1 line 7.", 14000, 16000),
        # Chapter 2 (3 items)
        ASRDataSeg("Ch2 line 8.", 20000, 22000),
        ASRDataSeg("Ch2 line 9.", 22000, 24000),
        ASRDataSeg("Ch2 line 10.", 24000, 26000),
    ]

    seen_batches: List[tuple[List[str], str]] = []

    def fake_batch_llm(*, messages, model, **kwargs):
        req = json.loads(messages[-1]["content"])
        seen_batches.append((list(req.keys()), messages[0]["content"]))
        return _fake_chat_response(
            json.dumps(
                {k: {"src": v, "tr": f"译文{k}"} for k, v in req.items()},
                ensure_ascii=False,
            )
        )

    monkeypatch.setattr(
        "videocaptioner.core.translate.llm_translator.call_llm", fake_batch_llm
    )
    out = tr.translate_subtitle(ASRData(segs))
    assert len(out.segments) == 10
    assert [keys for keys, _ in seen_batches] == [
        ["1", "2", "3", "4"],
        ["5", "6", "7"],
        ["8", "9", "10"],
    ]
    assert "第一章：环境搭建摘要" in seen_batches[0][1]
    assert "第二章：核心原理摘要" not in seen_batches[0][1]
    assert "第二章：核心原理摘要" in seen_batches[1][1]
    assert "第一章：环境搭建摘要" not in seen_batches[1][1]
    assert "第三章：上线部署摘要" in seen_batches[2][1]
    assert "第二章：核心原理摘要" not in seen_batches[2][1]
    tr.stop()


def test_deterministic_first_occurrence_and_chapter_scoped_glossary_projection(
    isolated_cache, monkeypatch
):
    bundle = VideoContextBundle(
        video_summary="双章术语作用域与首现测试",
        glossary=[
            GlossaryEntry(
                source="grill-me",
                target="grill-me 追问技能",
                subsequent_target="grill-me",
                priority=100,
            ),
            GlossaryEntry(
                source="map",
                target="路线图",
                sense="roadmap",
                chapter_indices=[0],
                priority=10,
            ),
            GlossaryEntry(
                source="map",
                target="map 映射函数",
                sense="array transform",
                chapter_indices=[1],
                priority=10,
            ),
        ],
        chapters=[
            ChapterContext(
                chapter_index=0,
                start_ms=0,
                end_ms=10000,
                summary="第一章规划",
                title="Plan",
            ),
            ChapterContext(
                chapter_index=1,
                start_ms=10000,
                end_ms=20000,
                summary="第二章编码",
                title="Code",
            ),
        ],
    )

    tr = LLMTranslator(
        thread_num=2,
        batch_num=2,
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        model="gpt-test",
        custom_prompt="",
        is_reflect=False,
        update_callback=None,
        echo_anchoring=True,
        context_bundle=bundle,
    )
    tr._cache = isolated_cache

    segs = [
        # Chapter 0, Batch 1 (#1, #2): first occurrence of grill-me is #2
        ASRDataSeg("Let us review the project map.", 0, 2000),
        ASRDataSeg("Then run the grill-me skill first.", 2000, 4000),
        # Chapter 0, Batch 2 (#3, #4): subsequent occurrence of grill-me is #4
        ASRDataSeg("The map keeps tasks aligned.", 4000, 6000),
        ASRDataSeg("We invoke grill-me again here.", 6000, 8000),
        # Chapter 1, Batch 3 (#5, #6): chapter 1 sense of map + subsequent grill-me
        ASRDataSeg("Call map over the input array.", 10000, 12000),
        ASRDataSeg("Use grill-me if requirements stay unclear.", 12000, 14000),
    ]

    lock = threading.Lock()
    prompts_by_first_key: Dict[str, str] = {}

    def fake_batch_llm(*, messages, model, **kwargs):
        req = json.loads(messages[-1]["content"])
        first_k = next(iter(req.keys()))
        # Deliberately slow down batch 1 so batch 2 finishes BEFORE batch 1 on thread pool
        if first_k == "1":
            time.sleep(0.05)
        with lock:
            prompts_by_first_key[first_k] = messages[0]["content"]
        return _fake_chat_response(
            json.dumps(
                {k: {"src": v, "tr": f"译文{k}"} for k, v in req.items()},
                ensure_ascii=False,
            )
        )

    monkeypatch.setattr(
        "videocaptioner.core.translate.llm_translator.call_llm", fake_batch_llm
    )
    out = tr.translate_subtitle(ASRData(segs))
    assert len(out.segments) == 6

    # Batch 1 (#1, #2) gets full first-mention gloss for grill-me at item #2 and Chapter-0 'map'
    p1 = prompts_by_first_key["1"]
    assert "grill-me => grill-me 追问技能" in p1
    assert "first mention at item #2" in p1
    assert "map => 路线图" in p1
    assert "map 映射函数" not in p1

    # Batch 2 (#3, #4) gets concise subsequent_target 'grill-me' even though it completed before Batch 1!
    p2 = prompts_by_first_key["3"]
    assert "grill-me => grill-me" in p2
    assert "grill-me 追问技能" not in p2
    assert "map => 路线图" in p2
    assert "map 映射函数" not in p2

    # Batch 3 (#5, #6) gets concise subsequent_target 'grill-me' and Chapter-1 'map'
    p3 = prompts_by_first_key["5"]
    assert "grill-me => grill-me" in p3
    assert "grill-me 追问技能" not in p3
    assert "map => map 映射函数" in p3
    assert "map => 路线图" not in p3
    tr.stop()


def _install_mock_sdk_transport(monkeypatch, responder):
    """Install a real OpenAI SDK client backed by offline httpx.MockTransport."""
    monkeypatch.setenv("OPENAI_BASE_URL", "https://offline.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    monkeypatch.setattr(llm_client, "_temperature_unsupported", set())

    requests: List[Dict[str, Any]] = []
    lock = threading.Lock()

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        with lock:
            requests.append(
                {
                    "body": body,
                    "budget": get_active_llm_budget(),
                    "task_context": get_task_context(),
                }
            )
        answer = responder(body)
        if isinstance(answer, httpx.Response):
            return answer
        return httpx.Response(
            200,
            json={
                "id": "offline-mock",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(answer, ensure_ascii=False),
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
        )

    sdk = openai.OpenAI(
        api_key="offline-test-key",
        base_url="https://offline.invalid/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    )
    monkeypatch.setattr(llm_client, "get_llm_client", lambda: sdk)
    return sdk, requests


def test_parallel_translate_workers_inherit_global_llm_budget_and_enforce_cap(
    isolated_cache, monkeypatch
):
    def echo_answer(body: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
        payload = json.loads(body["messages"][-1]["content"])
        return {k: {"src": src, "tr": "保留完整内容"} for k, src in payload.items()}

    two_sentences = ASRData(
        [
            ASRDataSeg("Keep the first database record.", 0, 3000),
            ASRDataSeg("Keep the second database record.", 3000, 6000),
        ]
    )

    sdk1, reqs1 = _install_mock_sdk_transport(monkeypatch, echo_answer)
    tr1 = LLMTranslator(
        thread_num=2,
        batch_num=1,
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        model="offline-contract-model",
        custom_prompt="",
        is_reflect=False,
        update_callback=None,
        echo_anchoring=True,
    )
    tr1._cache = isolated_cache
    set_task_context("budget-worker-test", "fixture.srt", "translate")
    try:
        with llm_budget_scope(max_attempts=2) as budget:
            out = tr1.translate_subtitle(two_sentences)
        assert len(out.segments) == 2
        assert len(reqs1) == 2
        assert budget.attempts_used == 2
        assert all(item["budget"] is budget for item in reqs1)
        assert all(
            item["task_context"] is not None
            and item["task_context"].task_id == "budget-worker-test"
            for item in reqs1
        )
    finally:
        clear_task_context()
        tr1.stop()
        sdk1.close()

    # Global max_attempts=1 must cap total SDK HTTP dispatches across worker threads <= 1 and fail translation
    sdk2, reqs2 = _install_mock_sdk_transport(monkeypatch, echo_answer)
    tr2 = LLMTranslator(
        thread_num=2,
        batch_num=1,
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        model="offline-contract-model",
        custom_prompt="",
        is_reflect=False,
        update_callback=None,
        echo_anchoring=True,
    )
    tr2._cache = isolated_cache
    try:
        with llm_budget_scope(max_attempts=1) as tight_budget:
            with pytest.raises(RuntimeError, match="Translation failed"):
                tr2.translate_subtitle(two_sentences)
        assert len(reqs2) <= 1
        assert tight_budget.attempts_used == len(reqs2)
    finally:
        tr2.stop()
        sdk2.close()


def test_repair_http_attempts_tracks_sdk_temperature_retry_cap_rollback_and_cache(
    tmp_path, monkeypatch
):
    llm_cache = Cache(str(tmp_path / "llm_cache"))
    monkeypatch.setattr("videocaptioner.core.llm.client.get_llm_cache", lambda: llm_cache)
    cache_mod.disable_cache()

    def echo_with_temp_400(body: Dict[str, Any]):
        if "temperature" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "temperature is unsupported by this model",
                        "type": "invalid_request_error",
                        "param": "temperature",
                        "code": None,
                    }
                },
            )
        payload = json.loads(body["messages"][-1]["content"])
        return {k: {"src": src, "tr": "保留完整内容"} for k, src in payload.items()}

    item = SubtitleProcessData(
        index=1, original_text="Do not delete the database record."
    )

    try:
        # 1. Temperature-400 compatibility retry counts 2 SDK HTTP attempts vs 1 logical call
        sdk1, reqs1 = _install_mock_sdk_transport(monkeypatch, echo_with_temp_400)
        try:
            tracker1 = RepairBudgetTracker(total_items=100, max_repair_ratio=0.05)
            with llm_budget_scope(max_attempts=5) as global_budget1:
                res1 = run_targeted_repairs(
                    [item],
                    structural_failed_indices=[1],
                    model="offline-contract-model",
                    target_language=TargetLanguage.SIMPLIFIED_CHINESE,
                    context_bundle=None,
                    budget_tracker=tracker1,
                )
            assert res1 == {1: "保留完整内容"}
            assert len(reqs1) == 2
            assert global_budget1.attempts_used == 2
            assert tracker1.http_attempts == 2
            assert tracker1.logical_repair_calls == 1
        finally:
            sdk1.close()

        # 2. RepairBudgetTracker.max_http_attempts=1 halts BEFORE the 2nd SDK retry dispatch
        sdk2, reqs2 = _install_mock_sdk_transport(monkeypatch, echo_with_temp_400)
        try:
            tracker2 = RepairBudgetTracker(
                total_items=100, max_repair_ratio=0.05, max_http_attempts=1
            )
            with llm_budget_scope(max_attempts=5) as global_budget2:
                res2 = run_targeted_repairs(
                    [item],
                    structural_failed_indices=[1],
                    model="offline-contract-model",
                    target_language=TargetLanguage.SIMPLIFIED_CHINESE,
                    context_bundle=None,
                    budget_tracker=tracker2,
                )
            assert res2 == {}
            assert len(reqs2) == 1
            assert global_budget2.attempts_used == 1
            assert tracker2.http_attempts == 1
            assert tracker2.logical_repair_calls == 1
            assert tracker2.skipped_over_budget == [1]
        finally:
            sdk2.close()

        # 3. Exhausted outer global LLMBudget aborts retry and rolls back tracker.http_attempts
        sdk3, reqs3 = _install_mock_sdk_transport(monkeypatch, echo_with_temp_400)
        try:
            tracker3 = RepairBudgetTracker(total_items=100, max_repair_ratio=0.05)
            with llm_budget_scope(max_attempts=1) as tight_global:
                with pytest.raises(LLMBudgetExceededError):
                    run_targeted_repairs(
                        [item],
                        structural_failed_indices=[1],
                        model="offline-contract-model",
                        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
                        context_bundle=None,
                        budget_tracker=tracker3,
                    )
            assert len(reqs3) == 1
            assert tight_global.attempts_used == 1
            assert tracker3.http_attempts == 1
            assert tracker3.logical_repair_calls == 1
        finally:
            sdk3.close()

        # 4. Cache hit in call_llm() records 0 real SDK HTTP attempts and 1 logical repair call
        def direct_echo(body: Dict[str, Any]):
            payload = json.loads(body["messages"][-1]["content"])
            return {k: {"src": src, "tr": "保留完整内容"} for k, src in payload.items()}

        cache_mod.enable_cache()
        sdk4, reqs4 = _install_mock_sdk_transport(monkeypatch, direct_echo)
        try:
            warm_tracker = RepairBudgetTracker(total_items=100, max_repair_ratio=0.05)
            with llm_budget_scope(max_attempts=5) as warm_budget:
                warm_res = run_targeted_repairs(
                    [item],
                    structural_failed_indices=[1],
                    model="offline-contract-model",
                    target_language=TargetLanguage.SIMPLIFIED_CHINESE,
                    context_bundle=None,
                    budget_tracker=warm_tracker,
                )
            assert warm_res == {1: "保留完整内容"}
            assert len(reqs4) == 1
            assert warm_budget.attempts_used == 1
            assert warm_tracker.http_attempts == 1

            reqs4.clear()
            cached_tracker = RepairBudgetTracker(total_items=100, max_repair_ratio=0.05)
            with llm_budget_scope(max_attempts=5) as cached_budget:
                cached_res = run_targeted_repairs(
                    [item],
                    structural_failed_indices=[1],
                    model="offline-contract-model",
                    target_language=TargetLanguage.SIMPLIFIED_CHINESE,
                    context_bundle=None,
                    budget_tracker=cached_tracker,
                )
            assert cached_res == {1: "保留完整内容"}
            assert len(reqs4) == 0
            assert cached_budget.attempts_used == 0
            assert cached_tracker.http_attempts == 0
            assert cached_tracker.logical_repair_calls == 1
        finally:
            cache_mod.disable_cache()
            sdk4.close()

        # 5. Stage-2 speed-trim in worker thread also counts SDK temperature-400 retry accurately
        def condense_with_temp_400(body: Dict[str, Any]):
            if "temperature" in body:
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            "message": "temperature is unsupported by this model",
                            "type": "invalid_request_error",
                            "param": "temperature",
                            "code": None,
                        }
                    },
                )
            payload = json.loads(body["messages"][-1]["content"])
            k = next(iter(payload.keys()))
            return {k: "精简核心要点。"}

        items_s2 = [
            SubtitleProcessData(
                index=i,
                original_text=f"Sentence {i}.",
                translated_text="普通短句。",
                start_time=(i - 1) * 3000,
                end_time=i * 3000,
            )
            for i in range(1, 21)
        ]
        items_s2[9] = SubtitleProcessData(
            index=10,
            original_text="Fast sentence ten with redundant phrasing.",
            translated_text="这是一段语速很快的长句，里面塞满了非常多可以精简的书面表达外壳。",
            start_time=27000,
            end_time=29600,
        )
        sdk5, reqs5 = _install_mock_sdk_transport(monkeypatch, condense_with_temp_400)
        try:
            tracker5 = RepairBudgetTracker(total_items=20, max_repair_ratio=0.05)
            with llm_budget_scope(max_attempts=5) as global_budget5:
                res5 = run_targeted_repairs(
                    items_s2,
                    structural_failed_indices=[],
                    model="offline-contract-model",
                    target_language=TargetLanguage.SIMPLIFIED_CHINESE,
                    context_bundle=None,
                    max_repair_ratio=0.05,
                    budget_tracker=tracker5,
                    thread_num=2,
                )
            assert res5 == {10: "精简核心要点。"}
            assert len(reqs5) == 2
            assert global_budget5.attempts_used == 2
            assert tracker5.http_attempts == 2
            assert tracker5.logical_repair_calls == 1
        finally:
            sdk5.close()
    finally:
        cache_mod.disable_cache()
        llm_cache.close()
