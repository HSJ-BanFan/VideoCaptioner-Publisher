import json

import pytest

from videocaptioner.core.dubbing.subtitle_parser import (
    load_dubbing_segments,
    split_speaker,
)


def test_split_speaker_bracket_format():
    speaker, text = split_speaker("[Alice] Hello there")

    assert speaker == "Alice"
    assert text == "Hello there"


def test_split_speaker_chinese_bracket_format():
    speaker, text = split_speaker("【小明】你好，今天开始测试。")

    assert speaker == "小明"
    assert text == "你好，今天开始测试。"


def test_split_speaker_colon_format():
    speaker, text = split_speaker("Bob: This is a line.")

    assert speaker == "Bob"
    assert text == "This is a line."


def test_split_speaker_default():
    speaker, text = split_speaker("No explicit speaker")

    assert speaker == "default"
    assert text == "No explicit speaker"


@pytest.mark.parametrize(
    "prose_line",
    [
        "不能删除的对象：课程和课节。",
        "大家都在说：给我们来点实战演示",
        "核心原则：别一上来过度规划",
        "（补充说明）这是正常括号开头的字幕正文",
        "(Note) Parenthetical remarks stay intact",
        "Note: Do not strip English note headings",
        "Step 1: Run the test suite",
        "https://example.com/docs",
    ],
)
def test_split_speaker_preserves_chinese_colons_parentheses_and_headings(prose_line: str):
    speaker, text = split_speaker(prose_line)

    assert speaker == "default"
    assert text == prose_line


def test_load_dubbing_segments_preserves_colon_prose_in_srt(tmp_path):
    srt = tmp_path / "cn_colon.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\n不能删除的对象：课程和课节。\n\n"
        "2\n00:00:02,100 --> 00:00:04,000\n大家都在说：来点实战演示吧\n",
        encoding="utf-8",
    )
    segs = load_dubbing_segments(str(srt))
    assert len(segs) == 2
    assert segs[0].speaker == "default"
    assert segs[0].text == "不能删除的对象：课程和课节。"
    assert segs[1].text == "大家都在说：来点实战演示吧"


def test_load_dubbing_segments_rejects_missing_translation_in_translated_json(tmp_path):
    bad_json = tmp_path / "partial.json"
    bad_json.write_text(
        json.dumps(
            {
                "1": {
                    "start_time": 0,
                    "end_time": 1000,
                    "original_subtitle": "Hello world",
                    "translated_subtitle": "你好世界",
                },
                "2": {
                    "start_time": 1000,
                    "end_time": 2000,
                    "original_subtitle": "Untranslated English fallback trap",
                    "translated_subtitle": "",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="refusing to fall back to source text"):
        load_dubbing_segments(str(bad_json), text_track="auto")

    with pytest.raises(ValueError, match="refusing to fall back to source text"):
        load_dubbing_segments(str(bad_json), text_track="target")
