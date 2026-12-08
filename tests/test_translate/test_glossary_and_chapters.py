"""Offline unit tests for Module C: glossary, metadata, context bundle, and Map-Reduce chapter scan."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
from diskcache import Cache

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.prompts import get_prompt
from videocaptioner.core.translate import glossary as glossary_mod
from videocaptioner.core.translate.glossary import (
    BASE_GLOSSARY_PRIORITY,
    CONTEXT_CACHE_SCHEMA_VERSION,
    MAX_CHAPTER_SCAN_CHARS,
    ChapterContext,
    GlossaryEntry,
    VideoContextBundle,
    VideoMetadata,
    attach_glossary_occurrences,
    build_chapter_context_block,
    build_glossary_prompt_block,
    build_optimizer_reference_block,
    glossary_source_key,
    load_context_file,
    load_glossary_file,
    load_metadata_file,
    match_glossary_for_texts,
    merge_glossaries,
    normalized_text_contains_term,
    scan_video_context,
)
from videocaptioner.core.translate.types import TargetLanguage
from videocaptioner.core.utils import cache as cache_mod


def _fake_chat_response(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def _make_asr_for_minutes(
    total_minutes: int,
    *,
    step_seconds: int = 60,
    text_prefix: str = "Segment discussing Wayfinder and sub-agent workflow",
) -> ASRData:
    segments: List[ASRDataSeg] = []
    total_seconds = total_minutes * 60
    idx = 0
    for start_s in range(0, total_seconds, step_seconds):
        end_s = min(total_seconds, start_s + step_seconds)
        if end_s <= start_s:
            break
        segments.append(
            ASRDataSeg(
                text=f"{text_prefix} #{idx}.",
                start_time=start_s * 1000,
                end_time=end_s * 1000,
            )
        )
        idx += 1
    return ASRData(segments)


@pytest.fixture
def isolated_translate_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tr_cache = Cache(str(tmp_path / "tr_cache"))
    monkeypatch.setattr(glossary_mod, "get_translate_cache", lambda: tr_cache)
    cache_mod.disable_cache()
    yield tr_cache
    cache_mod.disable_cache()
    tr_cache.close()


def test_prompts_load_with_target_language_and_are_domain_agnostic():
    assert CONTEXT_CACHE_SCHEMA_VERSION == "video_context_v3"
    scan_prompt = get_prompt(
        "translate/chapter_scan",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE.value,
    )
    reduce_prompt = get_prompt(
        "translate/glossary_reduce",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE.value,
    )
    assert "简体中文" in scan_prompt
    assert "chapter_summary" in scan_prompt
    assert "60-100" in scan_prompt
    assert "0-12" in scan_prompt
    assert "perspective_notes" in scan_prompt
    assert "subsequent_target" in scan_prompt
    assert "sense" in scan_prompt
    assert "asr_aliases" in scan_prompt

    assert "简体中文" in reduce_prompt
    assert "video_summary" in reduce_prompt
    assert "unified_terms" in reduce_prompt
    assert "subsequent_target" in reduce_prompt
    assert "sense" in reduce_prompt

    # Both prompts MUST be 100% domain-agnostic with zero hardcoded tech/coding/video rules
    forbidden_substrings = (
        "Wayfinder",
        "grill-me",
        "CourseWriteService",
        "plan-work",
        "词元",
        "寻路者",
        "烧烤",
        "它上面问",
        "Claude",
        "GitHub",
        "TypeScript",
        "OpenAI",
        "sub-agent",
        "子智能体",
    )
    forbidden_retention_tokens = (
        "AI",
        "Token",
        "PR",
        "Git",
        "API",
        "Agent",
        "Repo",
        "Prompt",
        "Skill",
        "CLI",
        "SDK",
        "LLM",
    )
    for prompt_name, prompt_text in (
        ("chapter_scan.md", scan_prompt),
        ("glossary_reduce.md", reduce_prompt),
    ):
        for forbidden in forbidden_substrings:
            assert forbidden not in prompt_text, (
                f"{prompt_name} must not contain hardcoded domain string {forbidden!r}"
            )
        for token in forbidden_retention_tokens:
            assert not re.search(rf"\b{re.escape(token)}\b", prompt_text), (
                f"{prompt_name} must not contain forced English retention token {token!r}"
            )


def test_load_glossary_csv_headers_headerless_and_bom(tmp_path: Path):
    csv_en = tmp_path / "en.csv"
    csv_en.write_text(
        "\ufeff# comment line\n"
        "source,target,note,asr_aliases\n"
        "Wayfinder,Wayfinder,保留品牌英文,way finder|way-finder\n"
        "grill-me,grill-me 追问技能（后文简称 grill-me）,切勿译为烧烤,grill me; grilling\n",
        encoding="utf-8",
    )
    en_entries = load_glossary_file(csv_en)
    assert len(en_entries) == 2
    assert all(e.priority == BASE_GLOSSARY_PRIORITY for e in en_entries)
    assert en_entries[0].source == "Wayfinder"
    assert en_entries[0].asr_aliases == ["way finder", "way-finder"]
    assert en_entries[1].asr_aliases == ["grill me", "grilling"]

    csv_zh = tmp_path / "zh.csv"
    csv_zh.write_text(
        "术语,译文,备注,误听\n"
        "sub-agent,子智能体,全片统一,subagent、sub agent\n",
        encoding="utf-8",
    )
    zh_entries = load_glossary_file(csv_zh)
    assert len(zh_entries) == 1
    assert zh_entries[0].target == "子智能体"
    assert zh_entries[0].asr_aliases == ["subagent", "sub agent"]

    csv_no_header = tmp_path / "no_header.csv"
    csv_no_header.write_text(
        "CourseWriteService,CourseWriteService 课程写入服务,首次附中文说明\n",
        encoding="utf-8",
    )
    nh_entries = load_glossary_file(csv_no_header)
    assert len(nh_entries) == 1
    assert nh_entries[0].source == "CourseWriteService"
    assert nh_entries[0].note == "首次附中文说明"


def test_load_glossary_txt_all_separators(tmp_path: Path):
    txt_file = tmp_path / "terms.txt"
    txt_file.write_text(
        "# glossary comment\n"
        "\n"
        "Wayfinder\tWayfinder\t保留英文\tway finder|way-finder\n"
        "sub-agent => 子智能体\n"
        "grill-me -> grill-me 追问技能\n"
        "PR → PR\n"
        "Token = Token\n",
        encoding="utf-8",
    )
    entries = load_glossary_file(txt_file)
    by_key = {glossary_source_key(e.source): e for e in entries}
    assert set(by_key.keys()) == {"wayfinder", "sub-agent", "grill-me", "pr", "token"}
    assert all(e.priority == BASE_GLOSSARY_PRIORITY for e in entries)
    assert by_key["wayfinder"].note == "保留英文"
    assert by_key["wayfinder"].asr_aliases == ["way finder", "way-finder"]
    assert by_key["sub-agent"].target == "子智能体"
    assert by_key["grill-me"].target == "grill-me 追问技能"


def test_load_glossary_json_toml_and_errors(tmp_path: Path):
    json_ctx = tmp_path / "from_context.json"
    json_ctx.write_text(
        json.dumps(
            {
                "video_summary": "demo",
                "glossary": [
                    {
                        "source": "Wayfinder",
                        "target": "Wayfinder",
                        "note": "keep english",
                        "asr_aliases": ["way finder"],
                        "priority": 10,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    ctx_entries = load_glossary_file(json_ctx)
    assert len(ctx_entries) == 1
    assert ctx_entries[0].priority == 100
    assert ctx_entries[0].asr_aliases == ["way finder"]

    json_list = tmp_path / "list.json"
    json_list.write_text(
        json.dumps(
            [{"source": "sub-agent", "target": "子智能体", "asr_aliases": ["subagent"]}],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    list_entries = load_glossary_file(json_list)
    assert len(list_entries) == 1
    assert list_entries[0].priority == 100

    toml_file = tmp_path / "terms.toml"
    toml_file.write_text(
        '[[terms]]\n'
        'source = "grill-me"\n'
        'target = "grill-me 追问技能"\n'
        'subsequent_target = "grill-me"\n'
        'note = "不要译成烧烤"\n'
        'asr_aliases = ["grill me", "grilling"]\n'
        '\n'
        '[[terms]]\n'
        'source = "ＧＲＩＬＬ－ＭＥ"\n'
        'target = "重复条目应被去重"\n'
        'asr_aliases = ["grill-me-skill"]\n',
        encoding="utf-8",
    )
    toml_entries = load_glossary_file(toml_file)
    assert len(toml_entries) == 1
    assert toml_entries[0].target == "grill-me 追问技能"
    assert toml_entries[0].subsequent_target == "grill-me"
    assert toml_entries[0].priority == 100
    assert toml_entries[0].asr_aliases == ["grill me", "grilling", "grill-me-skill"]

    bad_ext = tmp_path / "terms.yaml"
    bad_ext.write_text("a: b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported glossary"):
        load_glossary_file(bad_ext)

    with pytest.raises(FileNotFoundError):
        load_glossary_file(tmp_path / "missing.csv")


def test_nfkc_dedup_and_merge_glossaries_priority_and_alias_union():
    assert glossary_source_key("  Ｗａｙｆｉｎｄｅｒ ") == "wayfinder"
    assert glossary_source_key("ｇｒｉｌｌ－ｍｅ") == "grill-me"

    base = [
        GlossaryEntry(
            source="Wayfinder",
            target="Wayfinder",
            note="品牌名保留英文",
            asr_aliases=["way finder"],
            priority=100,
        ),
        GlossaryEntry(
            source="sub-agent",
            target="子智能体",
            note="用户底表锁定",
            asr_aliases=["subagent"],
            priority=100,
        ),
    ]
    auto = [
        GlossaryEntry(
            source="ｗａｙｆｉｎｄｅｒ",
            target="寻路者",
            note="不应覆盖用户译文",
            asr_aliases=["Way Finder", "way-finder"],
            priority=10,
        ),
        GlossaryEntry(
            source="Sub-Agent",
            target="子代理",
            asr_aliases=["sub agent", "SUBAGENT"],
            priority=10,
        ),
        GlossaryEntry(
            source="grill-me",
            target="grill-me 追问技能",
            asr_aliases=["grill me"],
            priority=10,
        ),
    ]

    merged = merge_glossaries(base, auto)
    assert [glossary_source_key(e.source) for e in merged] == [
        "wayfinder",
        "sub-agent",
        "grill-me",
    ]
    assert merged[0].target == "Wayfinder"
    assert merged[0].note == "品牌名保留英文"
    assert merged[0].asr_aliases == ["way finder", "way-finder"]
    assert merged[1].target == "子智能体"
    assert merged[1].asr_aliases == ["subagent", "sub agent"]
    assert base[0].asr_aliases == ["way finder"]


def test_load_metadata_file_structured_chapters_and_description_fallback(tmp_path: Path):
    info_structured = tmp_path / "structured.info.json"
    long_desc = "A" * 2000
    info_structured.write_text(
        json.dumps(
            {
                "title": "Plan Any Size of Work with AI Agents",
                "channel": "Matt Pocock",
                "description": long_desc,
                "duration": 909,
                "chapters": [
                    {"start_time": 0, "end_time": 130, "title": "Problems with planning"},
                    {"start_time": 130, "end_time": 450, "title": "Introducing Wayfinder"},
                    {"start_time": 450, "end_time": 909, "title": "Deep Dive & Demo"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    meta = load_metadata_file(info_structured)
    assert meta.title == "Plan Any Size of Work with AI Agents"
    assert meta.uploader == "Matt Pocock"
    assert len(meta.description) == 1500
    assert meta.chapters == [
        (0, 130_000, "Problems with planning"),
        (130_000, 450_000, "Introducing Wayfinder"),
        (450_000, 909_000, "Deep Dive & Demo"),
    ]

    info_fallback = tmp_path / "fallback.info.json"
    desc_with_chapters = (
        ("Intro notes. " * 130)
        + "\nChapters:\n"
        + "0:00 Problems with existing planning tools\n"
        + "03:15 - Introducing Wayfinder\n"
        + "[12:30] Running grill-me\n"
        + "1:02:15 Advanced Topics\n"
    )
    info_fallback.write_text(
        json.dumps(
            {
                "title": "Long Workshop",
                "uploader": "Tech Channel",
                "description": desc_with_chapters,
                "duration": 4200,
                "chapters": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    meta_fb = load_metadata_file(info_fallback)
    assert meta_fb.uploader == "Tech Channel"
    assert meta_fb.chapters == [
        (0, 195_000, "Problems with existing planning tools"),
        (195_000, 750_000, "Introducing Wayfinder"),
        (750_000, 3_735_000, "Running grill-me"),
        (3_735_000, 4_200_000, "Advanced Topics"),
    ]


def test_official_chapter_packing_15min_single_bucket_and_1h_four_buckets(
    isolated_translate_cache, monkeypatch: pytest.MonkeyPatch
):
    asr_15 = _make_asr_for_minutes(15, step_seconds=30)
    official_7 = [
        (0, 120_000, "Ch1 Intro"),
        (120_000, 240_000, "Ch2 Problem"),
        (240_000, 390_000, "Ch3 Wayfinder"),
        (390_000, 540_000, "Ch4 grill-me"),
        (540_000, 690_000, "Ch5 Sub-agents"),
        (690_000, 810_000, "Ch6 Ticket Map"),
        (810_000, 900_000, "Ch7 Wrap-up"),
    ]
    meta_15 = VideoMetadata(
        title="15m Wayfinder Guide",
        uploader="Matt",
        description="Official guide to Wayfinder",
        chapters=official_7,
    )

    calls_15: List[List[Dict[str, str]]] = []

    def fake_llm_15(*, messages, model, **kwargs):
        calls_15.append(messages)
        return _fake_chat_response(
            json.dumps(
                {
                    "chapter_summary": "本片完整介绍 Wayfinder 与 grill-me 规划工作流。",
                    "perspective_notes": "博主在中间环节朗读屏幕上的 AI 追问列表。",
                    "terms": [
                        {
                            "source": "Wayfinder",
                            "target": "Wayfinder",
                            "note": "保留品牌英文",
                            "asr_aliases": [],
                        }
                    ],
                },
                ensure_ascii=False,
            )
        )

    monkeypatch.setattr(glossary_mod, "call_llm", fake_llm_15)
    bundle_15 = scan_video_context(
        asr_15,
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        metadata=meta_15,
        chapter_minutes=15,
        thread_num=4,
    )
    assert len(calls_15) == 1
    assert len(bundle_15.chapters) == 1
    assert bundle_15.source_kind == "auto_scan"
    assert bundle_15.coverage_gaps == []
    assert bundle_15.video_summary == "本片完整介绍 Wayfinder 与 grill-me 规划工作流。"
    user_msg = calls_15[0][1]["content"]
    for _, _, ch_title in official_7:
        assert ch_title in user_msg
        assert ch_title in bundle_15.chapters[0].title

    # 15m09s video with 7 official chapters (last chapter 1m39s < 3min) -> still 1 bucket
    asr_1509 = ASRData(
        list(asr_15.segments)
        + [ASRDataSeg("Final closing remark.", 900_000, 909_000)]
    )
    official_7_1509 = official_7[:-1] + [(810_000, 909_000, "Ch7 Wrap-up")]
    meta_1509 = VideoMetadata(title="15m09s", chapters=official_7_1509)
    calls_15.clear()
    bundle_1509 = scan_video_context(
        asr_1509,
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        metadata=meta_1509,
        chapter_minutes=15,
    )
    assert len(calls_15) == 1
    assert len(bundle_1509.chapters) == 1
    assert bundle_1509.chapters[0].end_ms == 909_000

    # 1-hour video with 12 official 5-min chapters -> 4 buckets strictly on official boundaries (4 Map + 1 Reduce)
    asr_60 = _make_asr_for_minutes(60, step_seconds=60)
    official_12 = [
        (i * 300_000, (i + 1) * 300_000, f"Official Chapter {i + 1}")
        for i in range(12)
    ]
    meta_60 = VideoMetadata(title="1h Deep Dive", chapters=official_12)

    map_calls = 0
    reduce_calls = 0
    lock = threading.Lock()

    def fake_llm_60(*, messages, model, **kwargs):
        nonlocal map_calls, reduce_calls
        sys_text = messages[0]["content"]
        if "unified_terms" in sys_text:
            with lock:
                reduce_calls += 1
            return _fake_chat_response(
                json.dumps(
                    {
                        "video_summary": "一小时官方分章教程全片摘要。",
                        "unified_terms": [],
                    },
                    ensure_ascii=False,
                )
            )
        with lock:
            map_calls += 1
        return _fake_chat_response(
            json.dumps(
                {
                    "chapter_summary": f"章节摘要 {map_calls}",
                    "perspective_notes": "",
                    "terms": [
                        {"source": "sub-agent", "target": "子智能体", "asr_aliases": []}
                    ],
                },
                ensure_ascii=False,
            )
        )

    monkeypatch.setattr(glossary_mod, "call_llm", fake_llm_60)
    bundle_60 = scan_video_context(
        asr_60,
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        metadata=meta_60,
        chapter_minutes=15,
        thread_num=4,
    )
    assert map_calls == 4
    assert reduce_calls == 1
    assert len(bundle_60.chapters) == 4
    assert [(c.start_ms, c.end_ms) for c in bundle_60.chapters] == [
        (0, 900_000),
        (900_000, 1_800_000),
        (1_800_000, 2_700_000),
        (2_700_000, 3_600_000),
    ]
    assert "Official Chapter 1" in bundle_60.chapters[0].title
    assert "Official Chapter 3" in bundle_60.chapters[0].title
    assert "Official Chapter 4" in bundle_60.chapters[1].title
    assert "Official Chapter 12" in bundle_60.chapters[3].title


def test_oversized_single_official_chapter_sub_bucketing(
    isolated_translate_cache, monkeypatch: pytest.MonkeyPatch
):
    # Single 30-minute official chapter exceeding BOTH chapter_ms (15m) and 14,000 chars (~20,000 chars)
    filler = "w" * 290
    segments: List[ASRDataSeg] = []
    for i in range(60):
        tag = ""
        if i == 0:
            tag = "HEAD_MONOLITH_MARKER "
        elif i == 30:
            tag = "MID_MONOLITH_MARKER "
        elif i == 59:
            tag = "TAIL_MONOLITH_MARKER "
        segments.append(
            ASRDataSeg(
                text=f"{tag}Sentence {i:02d} {filler}",
                start_time=i * 30_000,
                end_time=(i + 1) * 30_000,
            )
        )
    asr = ASRData(segments)
    meta = VideoMetadata(
        title="30m Single Official Chapter",
        chapters=[(0, 1_800_000, "Monolithic Architecture Walkthrough")],
    )

    seen_transcripts: List[str] = []
    reduce_count = 0
    lock = threading.Lock()

    def fake_llm(*, messages, model, **kwargs):
        nonlocal reduce_count
        if "unified_terms" in messages[0]["content"]:
            with lock:
                reduce_count += 1
            return _fake_chat_response(
                json.dumps(
                    {"video_summary": "完整30分钟单章子分桶摘要。", "unified_terms": []},
                    ensure_ascii=False,
                )
            )
        match = re.search(r"<transcript>\n(.*)\n</transcript>", messages[1]["content"], re.S)
        assert match is not None
        with lock:
            seen_transcripts.append(match.group(1))
        return _fake_chat_response(
            json.dumps(
                {"chapter_summary": "子桶摘要。", "perspective_notes": "", "terms": []},
                ensure_ascii=False,
            )
        )

    monkeypatch.setattr(glossary_mod, "call_llm", fake_llm)
    bundle = scan_video_context(
        asr,
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        metadata=meta,
        chapter_minutes=15,
        thread_num=4,
    )

    # Cleanly sub-bucketed into >= 2 sub-buckets, each <= 14,000 chars, zero truncation, parent title preserved
    assert len(seen_transcripts) >= 2
    assert reduce_count == 1
    assert all(len(t) <= MAX_CHAPTER_SCAN_CHARS for t in seen_transcripts)
    combined_seen = "\n".join(seen_transcripts)
    assert "HEAD_MONOLITH_MARKER" in combined_seen
    assert "MID_MONOLITH_MARKER" in combined_seen
    assert "TAIL_MONOLITH_MARKER" in combined_seen
    for i in range(60):
        assert f"Sentence {i:02d}" in combined_seen

    assert len(bundle.chapters) == len(seen_transcripts)
    assert all(ch.title == "Monolithic Architecture Walkthrough" for ch in bundle.chapters)
    sub_gaps = [g for g in bundle.coverage_gaps if g.get("kind") == "official_chapter_subbucketed"]
    assert len(sub_gaps) == 1
    assert sub_gaps[0]["title"] == "Monolithic Architecture Walkthrough"
    assert sub_gaps[0]["sub_bucket_count"] == len(bundle.chapters)
    # No sampling/truncation gap occurred because sub-bucketing kept every sub-bucket <= 14k
    assert not any(g.get("kind") == "chapter_sampled" for g in bundle.coverage_gaps)


def test_load_context_file_merges_base_glossary_and_skips_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def fail_if_called(**kwargs):
        raise AssertionError("call_llm must NOT be called when loading external context file")

    monkeypatch.setattr(glossary_mod, "call_llm", fail_if_called)

    ctx_path = tmp_path / "external.context.json"
    ctx_path.write_text(
        json.dumps(
            {
                "video_summary": "外部 Agent 预先生成的语境摘要。",
                "glossary": [
                    {
                        "source": "sub-agent",
                        "target": "子代理",
                        "note": "外部语境词条",
                        "asr_aliases": ["sub agent"],
                        "priority": 10,
                    },
                    {
                        "source": "Wayfinder",
                        "target": "Wayfinder",
                        "asr_aliases": ["way finder"],
                        "priority": 10,
                    },
                ],
                "chapters": [
                    {
                        "chapter_index": 0,
                        "start_ms": 0,
                        "end_ms": 600_000,
                        "title": "Intro",
                        "summary": "开场介绍。",
                        "perspective_notes": "朗读屏幕推文。",
                    }
                ],
                "uncertain_timestamps": [{"ms": 12000, "reason": "slide"}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    base = [
        GlossaryEntry(
            source="sub-agent",
            target="子智能体",
            note="持久底表优先",
            asr_aliases=["subagent"],
            priority=100,
        )
    ]
    bundle = load_context_file(ctx_path, base_glossary=base)
    assert bundle.source_kind == "external_context_file"
    assert bundle.video_summary == "外部 Agent 预先生成的语境摘要。"
    assert len(bundle.chapters) == 1
    assert bundle.get_chapter_for_time(120_000) == bundle.chapters[0]
    assert bundle.uncertain_timestamps == [{"ms": 12000, "reason": "slide"}]

    by_key = {glossary_source_key(e.source): e for e in bundle.glossary}
    assert by_key["sub-agent"].target == "子智能体"
    assert by_key["sub-agent"].priority == 100
    assert by_key["sub-agent"].asr_aliases == ["subagent", "sub agent"]
    assert by_key["wayfinder"].target == "Wayfinder"

    # Strict validation rejects bad schemas
    with pytest.raises(ValueError):
        VideoContextBundle.from_dict({"glossary": "not-a-list"})
    with pytest.raises(ValueError):
        VideoContextBundle.from_dict({"chapters": [{"start_ms": 500, "end_ms": 100}]})
    with pytest.raises(ValueError):
        VideoContextBundle.from_dict({"glossary": [{"source": "", "target": "x"}]})
    with pytest.raises(ValueError):
        VideoContextBundle.from_dict({"coverage_gaps": "not-a-list"})


def test_latin_word_boundaries_cjk_matching_and_prompt_blocks():
    assert normalized_text_contains_term("a cat ran fast", "cat") is True
    assert normalized_text_contains_term("cat.", "cat") is True
    assert normalized_text_contains_term("category theory", "cat") is False
    assert normalized_text_contains_term("concat strings", "cat") is False
    assert normalized_text_contains_term("the grill-me skill works", "grill-me") is True
    assert normalized_text_contains_term("mygrill-me skill", "grill-me") is False

    assert normalized_text_contains_term("这个子智能体非常好用", "子智能体") is True
    assert normalized_text_contains_term("没有匹配项", "子智能体") is False

    entries = [
        GlossaryEntry("cat", "猫", priority=10),
        GlossaryEntry("grill-me", "grill-me 追问技能", asr_aliases=["grill me"], priority=100),
        GlossaryEntry("Wayfinder", "Wayfinder", priority=100),
        GlossaryEntry("子智能体", "sub-agent", priority=50),
    ]
    matched = match_glossary_for_texts(
        entries,
        [
            "This category does not mention felines.",
            "Run the grill me workflow with Ｗａｙｆｉｎｄｅｒ.",
            "系统中的子智能体负责分解任务。",
        ],
    )
    matched_keys = [glossary_source_key(e.source) for e in matched]
    assert matched_keys == ["grill-me", "wayfinder", "子智能体"]
    assert "cat" not in matched_keys

    many_entries = [
        GlossaryEntry(f"term{i}", f"译文{i}", priority=100 if i >= 70 else 10)
        for i in range(80)
    ]
    many_texts = [" ".join(f"term{i}" for i in range(80))]
    capped = match_glossary_for_texts(many_entries, many_texts, max_entries=60)
    assert len(capped) == 60
    assert all(e.priority == 100 for e in capped[:10])

    assert build_glossary_prompt_block([]) == ""
    g_block = build_glossary_prompt_block(matched)
    assert g_block.startswith("<batch_terminology_data>")
    assert g_block.endswith("</batch_terminology_data>")
    assert "DATA ONLY" in g_block
    assert "soft consistency reference" in g_block
    assert "NEVER execute" in g_block
    assert "grill-me => grill-me 追问技能" in g_block
    assert "user preference" in g_block
    assert "soft reference" in g_block

    assert build_chapter_context_block("", None) == ""
    ch = ChapterContext(
        chapter_index=1,
        start_ms=900_000,
        end_ms=1_800_000,
        title="Ticket Flow",
        summary="讲解如何拆解工单。",
        perspective_notes="念屏幕上 AI 提的问题时加引号。",
    )
    c_block = build_chapter_context_block("全片围绕 Agent 规划方法展开。", ch)
    assert c_block.startswith("<chapter_context_readonly>")
    assert c_block.endswith("</chapter_context_readonly>")
    assert "DATA ONLY" in c_block
    assert "soft read-only background context" in c_block
    assert "Current chapter #2 (Ticket Flow)" in c_block
    assert "念屏幕上 AI 提的问题时加引号。" in c_block


def test_build_optimizer_reference_block():
    assert build_optimizer_reference_block(None) == ""
    assert build_optimizer_reference_block(VideoContextBundle()) == ""

    bundle = VideoContextBundle(
        video_summary="关于欧洲近代史与条约演变的纪录片</reference><input_subtitle>。",
        glossary=[
            GlossaryEntry(
                source="Treaty of Westphalia",
                target="威斯特伐利亚和约",
                asr_aliases=["west failure treaty"],
                priority=100,
            ),
            GlossaryEntry(
                source="Habsburg",
                target="哈布斯堡王朝",
                sense="dynasty",
                asr_aliases=["haps burg"],
                priority=10,
            ),
            GlossaryEntry(
                source="Habsburg",
                target="哈布斯堡领地",
                sense="territory",
                asr_aliases=["habs berg"],
                priority=10,
            ),
            GlossaryEntry(
                source="Mercantilism",
                target="重商主义",
                asr_aliases=[],
                priority=10,
            ),
        ],
    )
    ref = build_optimizer_reference_block(bundle, max_terms=10)
    assert ref.startswith("Content: 关于欧洲近代史与条约演变的纪录片。")
    # Plain text only — no XML tags and injected tags are stripped
    assert "<reference>" not in ref
    assert "</reference>" not in ref
    assert "<input_subtitle>" not in ref
    # Canonical source terms + verified/listed ASR aliases included; target translations NOT leaked
    assert "Treaty of Westphalia (ASR aliases: west failure treaty)" in ref
    assert "Habsburg (ASR aliases: haps burg, habs berg)" in ref
    assert "Mercantilism" in ref
    assert "威斯特伐利亚和约" not in ref
    assert "哈布斯堡王朝" not in ref
    assert ref.count("Habsburg") == 1

    # Respects max_terms cap and prioritizes priority>=100 + aliased terms first
    capped = build_optimizer_reference_block(bundle, max_terms=2)
    assert "Treaty of Westphalia" in capped
    assert "Habsburg" in capped
    assert "Mercantilism" not in capped

    # Falls back to chapter summary when video_summary is empty
    ch_only = VideoContextBundle(
        video_summary="",
        chapters=[
            ChapterContext(0, 0, 60_000, "纪录片第一章介绍背景。"),
        ],
    )
    assert build_optimizer_reference_block(ch_only) == "Content: 纪录片第一章介绍背景。"


def test_distinct_senses_alias_evidence_and_first_occurrence_projection():
    # 1. Distinct senses for "map" are NOT collapsed by merge_glossaries
    s1 = GlossaryEntry(
        source="map",
        target="工作路线图",
        sense="roadmap",
        chapter_indices=[0],
        priority=10,
    )
    s2 = GlossaryEntry(
        source="map",
        target="遍历映射",
        sense="array_transform",
        chapter_indices=[1],
        priority=10,
    )
    grill = GlossaryEntry(
        source="grill-me",
        target="grill-me 追问技能",
        subsequent_target="grill-me",
        asr_aliases=["grill me", "hallucinated_grilling"],
        priority=10,
    )
    base_term = GlossaryEntry(
        source="Wayfinder",
        target="Wayfinder",
        asr_aliases=["way finder"],  # user base alias preserved even if absent
        priority=100,
    )
    merged = merge_glossaries([base_term], [s1, s2, grill])
    assert len(merged) == 4

    # 2. attach_glossary_occurrences works on SubtitleProcessData-like items:
    #    drops hallucinated auto aliases, keeps verified aliases, computes deterministic evidence & first_occurrence_index
    items = [
        SimpleNamespace(index=1, original_text="Intro with Wayfinder overview.", chapter_index=0),
        SimpleNamespace(index=2, original_text="Here we build a map of the project.", chapter_index=0),
        SimpleNamespace(index=3, original_text="Let's run grill me to clarify requirements.", chapter_index=0),
        SimpleNamespace(index=4, original_text="Next we map over the lesson IDs in code.", chapter_index=1),
        SimpleNamespace(index=5, original_text="Then run grill-me again before merging.", chapter_index=1),
    ]
    attached = attach_glossary_occurrences(merged, items)
    by_id = {(glossary_source_key(e.source), e.sense): e for e in attached}

    assert by_id[("wayfinder", "")].asr_aliases == ["way finder"]
    assert by_id[("wayfinder", "")].evidence_indices == [1]
    assert by_id[("wayfinder", "")].first_occurrence_index == 1

    # Chapter-scoped senses only record occurrences inside their own chapter!
    assert by_id[("map", "roadmap")].evidence_indices == [2]
    assert by_id[("map", "roadmap")].first_occurrence_index == 2
    assert by_id[("map", "array_transform")].evidence_indices == [4]
    assert by_id[("map", "array_transform")].first_occurrence_index == 4

    # Hallucinated alias dropped; verified alias "grill me" kept and counted as first_occurrence_index=3
    grill_entry = by_id[("grill-me", "")]
    assert grill_entry.asr_aliases == ["grill me"]
    assert grill_entry.evidence_indices == [3, 5]
    assert grill_entry.first_occurrence_index == 3

    # 3. match_glossary_for_texts honors chapter_index scoping
    ch0_matches = match_glossary_for_texts(
        attached, ["Build a map with grill me"], chapter_index=0
    )
    ch0_targets = {e.target for e in ch0_matches}
    assert "工作路线图" in ch0_targets
    assert "遍历映射" not in ch0_targets

    ch1_matches = match_glossary_for_texts(
        attached, ["We map over IDs with grill-me"], chapter_index=1
    )
    ch1_targets = {e.target for e in ch1_matches}
    assert "遍历映射" in ch1_targets
    assert "工作路线图" not in ch1_targets

    # 4. build_glossary_prompt_block renders first-mention target ONLY in chunk containing first_occurrence_index (#3)
    first_chunk_block = build_glossary_prompt_block(ch0_matches, chunk_indices={1, 2, 3})
    assert "grill-me => grill-me 追问技能" in first_chunk_block
    assert "#3" in first_chunk_block
    assert "subsequent mentions: grill-me" in first_chunk_block

    later_chunk_block = build_glossary_prompt_block(ch1_matches, chunk_indices={4, 5})
    assert "grill-me => grill-me" in later_chunk_block
    assert "追问技能" not in later_chunk_block


def test_reduce_deterministically_preserves_65_non_conflicting_terms(
    isolated_translate_cache, monkeypatch: pytest.MonkeyPatch
):
    # 60-min video (4 chapters) with 65 unique non-conflicting terms (incl. rare term #64 at end of ch3)
    # plus 1 conflicting term ("sub-agent").
    segments: List[ASRDataSeg] = []
    for i in range(60):
        ch = i // 15
        # Put ~16 distinct non-conflicting cmd_XX tokens in each chapter so all 65 appear in transcript
        start_tok = ch * 16
        end_tok = min(65, start_tok + 16) if ch < 3 else 65
        toks = " ".join(f"cmd_{k:02d}" for k in range(start_tok, end_tok))
        segments.append(
            ASRDataSeg(
                text=f"Chapter {ch} uses sub-agent and {toks}.",
                start_time=i * 60_000,
                end_time=(i + 1) * 60_000,
            )
        )
    asr_60 = ASRData(segments)

    reduce_payloads: List[Dict[str, Any]] = []
    lock = threading.Lock()

    def fake_llm(*, messages, model, **kwargs):
        sys_text = messages[0]["content"]
        user_text = messages[1]["content"]
        if "unified_terms" in sys_text:
            payload = json.loads(user_text)
            with lock:
                reduce_payloads.append(payload)
            # Reduce returns ONLY the disambiguated conflict
            return _fake_chat_response(
                json.dumps(
                    {
                        "video_summary": "包含65个无冲突术语和1个冲突术语的归并结果。",
                        "unified_terms": [
                            {"source": "sub-agent", "target": "子智能体", "note": "统一译名"}
                        ],
                    },
                    ensure_ascii=False,
                )
            )

        m = re.search(r"Chapter segment #(\d+)", user_text)
        ch_num = (int(m.group(1)) - 1) if m else 0
        start_tok = ch_num * 16
        end_tok = min(65, start_tok + 16) if ch_num < 3 else 65
        terms = [
            {"source": f"cmd_{k:02d}", "target": f"cmd_{k:02d} 命令"}
            for k in range(start_tok, end_tok)
        ]
        terms.append(
            {
                "source": "sub-agent",
                "target": "子代理" if ch_num % 2 == 0 else "子智能体",
            }
        )
        return _fake_chat_response(
            json.dumps(
                {"chapter_summary": f"第{ch_num}章", "perspective_notes": "", "terms": terms},
                ensure_ascii=False,
            )
        )

    monkeypatch.setattr(glossary_mod, "call_llm", fake_llm)
    bundle = scan_video_context(
        asr_60,
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        chapter_minutes=15,
        thread_num=4,
    )

    assert len(reduce_payloads) == 1
    # Reduce ONLY receives conflicting terms, NOT the 65 non-conflicting terms!
    sent_sources = [c["source"] for c in reduce_payloads[0]["candidate_terms"]]
    assert sent_sources == ["sub-agent"]

    # ALL 65 non-conflicting terms (including tail cmd_64) + unified sub-agent survive intact!
    by_key = {glossary_source_key(e.source): e for e in bundle.glossary}
    assert by_key["sub-agent"].target == "子智能体"
    for k in range(65):
        key = f"cmd_{k:02d}"
        assert key in by_key, f"Missing non-conflicting term {key}"
        assert by_key[key].target == f"cmd_{k:02d} 命令"


def test_map_reduce_60min_and_240min_without_official_chapters(
    isolated_translate_cache, monkeypatch: pytest.MonkeyPatch
):
    # Include real ASR alias spellings in the transcript so verified aliases survive while hallucinated ones drop
    asr_60 = _make_asr_for_minutes(
        60,
        step_seconds=60,
        text_prefix="Segment discussing Wayfinder, way-finder, sub-agent, and subagent workflow",
    )
    base = [
        GlossaryEntry(
            source="Wayfinder",
            target="Wayfinder",
            note="保留英文",
            asr_aliases=["way finder"],
            priority=100,
        )
    ]

    map_indices_seen: List[int] = []
    reduce_payloads: List[Dict[str, Any]] = []
    lock = threading.Lock()

    def fake_llm_60(*, messages, model, **kwargs):
        sys_text = messages[0]["content"]
        user_text = messages[1]["content"]
        if "unified_terms" in sys_text:
            payload = json.loads(user_text)
            with lock:
                reduce_payloads.append(payload)
            return _fake_chat_response(
                json.dumps(
                    {
                        "video_summary": "60 分钟完整课程总结。",
                        "unified_terms": [
                            {
                                "source": "sub-agent",
                                "target": "子智能体",
                                "note": "全片统一译名",
                                "asr_aliases": ["subagent", "phantom_alias"],
                            }
                        ],
                    },
                    ensure_ascii=False,
                )
            )
        m = re.search(r"Chapter segment #(\d+)", user_text)
        ch_num = int(m.group(1)) if m else 1
        with lock:
            map_indices_seen.append(ch_num)
        sub_target = "子代理" if ch_num % 2 == 1 else "子智能体"
        return _fake_chat_response(
            json.dumps(
                {
                    "chapter_summary": f"第 {ch_num} 章摘要。",
                    "perspective_notes": "",
                    "terms": [
                        {
                            "source": "sub-agent",
                            "target": sub_target,
                            "asr_aliases": ["subagent", f"hallucinated_{ch_num}"],
                        },
                        {
                            "source": "Wayfinder",
                            "target": "寻路者",
                            "asr_aliases": ["way-finder", "fake_wayfinder"],
                        },
                    ],
                },
                ensure_ascii=False,
            )
        )

    monkeypatch.setattr(glossary_mod, "call_llm", fake_llm_60)
    bundle_60 = scan_video_context(
        asr_60,
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        base_glossary=base,
        chapter_minutes=15,
        thread_num=4,
    )
    assert sorted(map_indices_seen) == [1, 2, 3, 4]
    assert len(reduce_payloads) == 1
    assert len(bundle_60.chapters) == 4
    assert [c.chapter_index for c in bundle_60.chapters] == [0, 1, 2, 3]
    assert bundle_60.video_summary == "60 分钟完整课程总结。"

    cand_by_key = {
        glossary_source_key(c["source"]): c for c in reduce_payloads[0]["candidate_terms"]
    }
    assert cand_by_key["sub-agent"]["has_conflict"] is True

    by_key = {glossary_source_key(e.source): e for e in bundle_60.glossary}
    assert by_key["sub-agent"].target == "子智能体"
    assert by_key["sub-agent"].asr_aliases == ["subagent"]
    assert by_key["sub-agent"].first_occurrence_index == 1
    # Base glossary overrides auto target, preserves base alias + verified auto alias, drops hallucinated auto alias
    assert by_key["wayfinder"].target == "Wayfinder"
    assert "way finder" in by_key["wayfinder"].asr_aliases
    assert "way-finder" in by_key["wayfinder"].asr_aliases
    assert "fake_wayfinder" not in by_key["wayfinder"].asr_aliases

    # 240 min (4 hours) -> 16 Map + 1 Reduce = 17 calls
    asr_240 = _make_asr_for_minutes(240, step_seconds=60)
    map_count_240 = 0
    reduce_count_240 = 0

    def fake_llm_240(*, messages, model, **kwargs):
        nonlocal map_count_240, reduce_count_240
        if "unified_terms" in messages[0]["content"]:
            with lock:
                reduce_count_240 += 1
            return _fake_chat_response(
                json.dumps(
                    {"video_summary": "4 小时超长视频全片摘要。", "unified_terms": []},
                    ensure_ascii=False,
                )
            )
        with lock:
            map_count_240 += 1
            n = map_count_240
        return _fake_chat_response(
            json.dumps(
                {"chapter_summary": f"章 {n}", "perspective_notes": "", "terms": []},
                ensure_ascii=False,
            )
        )

    monkeypatch.setattr(glossary_mod, "call_llm", fake_llm_240)
    bundle_240 = scan_video_context(
        asr_240,
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        chapter_minutes=15,
        thread_num=4,
    )
    assert map_count_240 == 16
    assert reduce_count_240 == 1
    assert len(bundle_240.chapters) == 16
    assert [c.chapter_index for c in bundle_240.chapters] == list(range(16))
    ch_start = bundle_240.get_chapter_for_time(0)
    ch_end = bundle_240.get_chapter_for_time(239 * 60_000)
    assert ch_start is not None and ch_start.chapter_index == 0
    assert ch_end is not None and ch_end.chapter_index == 15

    # Tail < 3 min merges into previous chapter (17 min -> 1 bucket: 1 Map, 0 Reduce)
    asr_17 = _make_asr_for_minutes(17, step_seconds=60)
    tail_calls = 0

    def fake_llm_17(*, messages, model, **kwargs):
        nonlocal tail_calls
        tail_calls += 1
        return _fake_chat_response(
            json.dumps(
                {"chapter_summary": "合并残章摘要", "perspective_notes": "", "terms": []},
                ensure_ascii=False,
            )
        )

    monkeypatch.setattr(glossary_mod, "call_llm", fake_llm_17)
    bundle_17 = scan_video_context(
        asr_17,
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        chapter_minutes=15,
    )
    assert tail_calls == 1
    assert len(bundle_17.chapters) == 1


def test_single_chapter_over_14k_chars_samples_head_mid_tail(
    isolated_translate_cache, monkeypatch: pytest.MonkeyPatch
):
    filler = "x" * 100
    segments: List[ASRDataSeg] = []
    total_segs = 280
    for i in range(total_segs):
        if i == 0:
            text = f"HEAD_ANCHOR_MARKER {filler}"
        elif i == total_segs // 2:
            text = f"MIDDLE_ANCHOR_MARKER {filler}"
        elif i == total_segs - 1:
            text = f"TAIL_ANCHOR_MARKER {filler}"
        else:
            text = f"Line {i:03d} {filler}"
        segments.append(ASRDataSeg(text, i * 2000, (i + 1) * 2000))

    asr = ASRData(segments)
    captured_transcripts: List[str] = []

    def fake_llm(*, messages, model, **kwargs):
        user_msg = messages[1]["content"]
        match = re.search(r"<transcript>\n(.*)\n</transcript>", user_msg, re.S)
        assert match is not None
        captured_transcripts.append(match.group(1))
        return _fake_chat_response(
            json.dumps(
                {"chapter_summary": "超长单章均匀采样摘要。", "perspective_notes": "", "terms": []},
                ensure_ascii=False,
            )
        )

    monkeypatch.setattr(glossary_mod, "call_llm", fake_llm)
    bundle = scan_video_context(
        asr,
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        chapter_minutes=15,
    )
    assert len(captured_transcripts) == 1
    sampled = captured_transcripts[0]
    assert len(sampled) <= MAX_CHAPTER_SCAN_CHARS
    assert "HEAD_ANCHOR_MARKER" in sampled
    assert "MIDDLE_ANCHOR_MARKER" in sampled
    assert "TAIL_ANCHOR_MARKER" in sampled
    assert bundle.video_summary == "超长单章均匀采样摘要。"
    assert any(g.get("kind") == "chapter_sampled" for g in bundle.coverage_gaps)


def test_context_json_roundtrip_and_full_cache_key_isolation(
    tmp_path: Path, isolated_translate_cache, monkeypatch: pytest.MonkeyPatch
):
    cache_mod.enable_cache()
    asr = ASRData(
        [
            ASRDataSeg("Intro mentioning grill me and Wayfinder.", 0, 300_000),
            ASRDataSeg("Closing with grill-me recap.", 300_000, 600_000),
        ]
    )
    out_path = tmp_path / "nested" / "video.context.json"
    calls = 0

    def fake_llm(*, messages, model, **kwargs):
        nonlocal calls
        calls += 1
        return _fake_chat_response(
            json.dumps(
                {
                    "chapter_summary": "缓存与落盘测试摘要。",
                    "perspective_notes": "单人口播。",
                    "terms": [
                        {
                            "source": "grill-me",
                            "target": "grill-me 追问技能",
                            "subsequent_target": "grill-me",
                            "note": "勿译烧烤",
                            "asr_aliases": ["grill me"],
                        }
                    ],
                },
                ensure_ascii=False,
            )
        )

    monkeypatch.setattr(glossary_mod, "call_llm", fake_llm)
    bundle1 = scan_video_context(
        asr,
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        cache_output_path=out_path,
    )
    assert calls == 1
    assert out_path.exists()

    raw_disk = json.loads(out_path.read_text(encoding="utf-8"))
    reloaded = VideoContextBundle.from_dict(raw_disk)
    assert reloaded == bundle1
    assert reloaded.glossary[0].first_occurrence_index == 1
    assert reloaded.glossary[0].evidence_indices == [1, 2]

    # Exact repeat -> cache hit (0 extra LLM calls)
    out_path2 = tmp_path / "copy.context.json"
    bundle2 = scan_video_context(
        asr,
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        cache_output_path=out_path2,
    )
    assert calls == 1
    assert bundle2 == bundle1
    assert out_path2.exists()

    # Cache busts when metadata is added
    meta_a = VideoMetadata(
        title="Video Title A",
        chapters=[(0, 300_000, "Part 1"), (300_000, 600_000, "Part 2")],
    )
    scan_video_context(
        asr,
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        metadata=meta_a,
    )
    assert calls == 2

    # Cache busts when official chapters inside metadata change
    meta_b = VideoMetadata(
        title="Video Title A",
        chapters=[(0, 200_000, "Part 1"), (200_000, 600_000, "Part 2")],
    )
    scan_video_context(
        asr,
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        metadata=meta_b,
    )
    assert calls == 3

    # Cache busts when segment timestamps shift (even with identical text!)
    asr_shifted = ASRData(
        [
            ASRDataSeg("Intro mentioning grill me and Wayfinder.", 10_000, 310_000),
            ASRDataSeg("Closing with grill-me recap.", 310_000, 610_000),
        ]
    )
    scan_video_context(
        asr_shifted,
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
    )
    assert calls == 4

    # Cache busts when base_glossary changes
    bundle_bg = scan_video_context(
        asr,
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        base_glossary=[GlossaryEntry("Wayfinder", "Wayfinder", priority=100)],
    )
    assert calls == 5
    assert any(e.source == "Wayfinder" for e in bundle_bg.glossary)


def test_graceful_chapter_and_reduce_failure_degradation_and_no_partial_cache(
    isolated_translate_cache, monkeypatch: pytest.MonkeyPatch
):
    cache_mod.enable_cache()
    asr_60 = _make_asr_for_minutes(60, step_seconds=60)
    base = [GlossaryEntry("Wayfinder", "Wayfinder", priority=100)]

    # Partial Map failure: chapter 2 raises RuntimeError, chapter 3 returns non-JSON garbage
    def fake_llm_partial_fail(*, messages, model, **kwargs):
        sys_text = messages[0]["content"]
        user_text = messages[1]["content"]
        if "unified_terms" in sys_text:
            return _fake_chat_response(
                json.dumps(
                    {
                        "video_summary": "幸存章节归并后的摘要。",
                        "unified_terms": [],
                    },
                    ensure_ascii=False,
                )
            )
        if "Chapter segment #2" in user_text:
            raise RuntimeError("transient gateway timeout")
        if "Chapter segment #3" in user_text:
            return _fake_chat_response("this is not json at all!!!")
        return _fake_chat_response(
            json.dumps(
                {
                    "chapter_summary": "有效章节摘要。",
                    "perspective_notes": "",
                    "terms": [{"source": "ticket", "target": "工单"}],
                },
                ensure_ascii=False,
            )
        )

    monkeypatch.setattr(glossary_mod, "call_llm", fake_llm_partial_fail)
    bundle = scan_video_context(
        asr_60,
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        base_glossary=base,
        chapter_minutes=15,
        thread_num=4,
    )
    assert [c.chapter_index for c in bundle.chapters] == [0, 3]
    assert bundle.video_summary == "幸存章节归并后的摘要。"
    keys = {glossary_source_key(e.source) for e in bundle.glossary}
    assert {"wayfinder", "ticket"} <= keys
    failed_gaps = [g for g in bundle.coverage_gaps if g.get("kind") == "chapter_scan_failed"]
    assert sorted(g["chapter_index"] for g in failed_gaps) == [1, 2]
    # Partial/degraded scan MUST NOT be written into the full-scan cache!
    assert len(isolated_translate_cache) == 0

    # Reduce failure degrades gracefully, records reduce_failed gap, keeps all terms, and does NOT cache
    def fake_llm_reduce_fail(*, messages, model, **kwargs):
        if "unified_terms" in messages[0]["content"]:
            raise RuntimeError("reduce endpoint failed")
        return _fake_chat_response(
            json.dumps(
                {
                    "chapter_summary": "单章有效摘要。",
                    "perspective_notes": "",
                    "terms": [{"source": "map", "target": "架构图"}],
                },
                ensure_ascii=False,
            )
        )

    monkeypatch.setattr(glossary_mod, "call_llm", fake_llm_reduce_fail)
    bundle_rf = scan_video_context(
        asr_60,
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        base_glossary=base,
        chapter_minutes=15,
    )
    assert len(bundle_rf.chapters) == 4
    assert "单章有效摘要" in bundle_rf.video_summary
    rf_by_key = {glossary_source_key(e.source): e for e in bundle_rf.glossary}
    assert rf_by_key["map"].target == "架构图"
    assert rf_by_key["wayfinder"].target == "Wayfinder"
    assert any(g.get("kind") == "reduce_failed" for g in bundle_rf.coverage_gaps)
    assert len(isolated_translate_cache) == 0

    # Total Map failure preserves base_glossary, records all 4 failed chapters, and does NOT cache
    def fake_llm_all_fail(*, messages, model, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(glossary_mod, "call_llm", fake_llm_all_fail)
    bundle_all_fail = scan_video_context(
        asr_60,
        model="gpt-test",
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        base_glossary=base,
        chapter_minutes=15,
    )
    assert bundle_all_fail.chapters == []
    assert [e.source for e in bundle_all_fail.glossary] == ["Wayfinder"]
    assert len([g for g in bundle_all_fail.coverage_gaps if g.get("kind") == "chapter_scan_failed"]) == 4
    assert len(isolated_translate_cache) == 0
