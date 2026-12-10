from pathlib import Path

SKILL_PATH = Path(__file__).parents[2] / "skills" / "SKILL.md"


def read_skill() -> str:
    return SKILL_PATH.read_text(encoding="utf-8")


def test_youtube_role_defaults_are_documented() -> None:
    content = read_skill()

    assert "YouTube 视频智能处理专家" in content
    assert "firefox、chrome、edge" in content
    assert "--cookies-from-browser <browser>" in content
    assert "--translator llm" in content
    assert "--target-language zh-Hans" in content
    assert "--layout target-above" in content
    assert "--reflect" in content
    assert "--subtitle-mode hard" in content


def test_subtitle_source_priority_is_documented() -> None:
    content = read_skill()
    priority = content.split("### YouTube subtitle source priority", 1)[1].split("### ", 1)[0]

    author_source = "1. 原语言作者提供且质量合格的人工字幕"
    asr_source = "2. 没有合格作者字幕时，运行完整视频 ASR"
    assert author_source in priority
    assert asr_source in priority
    assert priority.index(author_source) < priority.index(asr_source)
    assert "不使用 YouTube 自动字幕作为制作输入或兜底" in priority
    assert "--write-auto-subs" not in content
    assert "There is no default ASR" not in content
    assert "询问是否启用 ASR" not in content


def test_role_boundary_keeps_subtitle_algorithms_inside_videocaptioner() -> None:
    content = read_skill()

    assert "Role 只负责编排" in content
    assert "不重新定义字幕合并、拆分、时间轴算法" in content
    assert "videocaptioner subtitle" in content


def test_output_contract_is_documented() -> None:
    content = read_skill()

    expected_items = [
        "video_id_sanitized_title",
        "raw/",
        "subtitles/",
        "video/",
        "clips/",
        "summary.md",
        "metadata.json",
        "bilingual.srt",
        "zh-Hans.srt",
        "optimized_source.srt",
        "clip.mp4",
        "subtitled.mp4",
        "skip synthesize entirely",
    ]
    for item in expected_items:
        assert item in content


def test_llm_missing_config_guidance_is_documented() -> None:
    content = read_skill()

    expected_items = [
        "videocaptioner config show",
        "videocaptioner config set llm.api_key",
        "videocaptioner config set llm.api_base",
        "videocaptioner config set llm.model",
        "PowerShell",
        "CMD",
        "Bash",
        "OPENAI_API_KEY",
    ]
    for item in expected_items:
        assert item in content


def test_skill_documents_youtube_recovery_and_windows_guidance() -> None:
    text = read_skill()
    assert "PowerShell" in text
    assert "$env:HTTP_PROXY" in text
    assert "--cookies-from-browser firefox" in text
    assert "pip install -U yt-dlp" in text
    assert "HTTP Error 429" in text or "429" in text
    assert "Sign in to confirm" in text or "bot" in text.lower()
    assert "--no-hwaccel" in text
    assert "target-above" in text
    assert "--reflect" in text
    assert ".claude/skills/videocaptioner/" in text
