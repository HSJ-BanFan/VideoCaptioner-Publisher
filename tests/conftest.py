"""Root-level test configuration and shared fixtures."""

import ast
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import pytest

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.translate import SubtitleProcessData, TargetLanguage
from videocaptioner.core.utils import cache

# Disable cache for testing
cache.disable_cache()


@pytest.fixture
def case_sensitive_covers(monkeypatch):
    """Require exact image names even when the host filesystem ignores case."""
    is_file = Path.is_file

    def exact_file(path):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            return is_file(path) and any(item.name == path.name for item in path.parent.iterdir())
        return is_file(path)

    monkeypatch.setattr(Path, "is_file", exact_file)


@pytest.fixture(autouse=True)
def isolate_user_config(tmp_path, monkeypatch):
    """Keep the user's production defaults and files outside every test."""
    from videocaptioner.cli.config import ENV_MAP

    monkeypatch.setattr("videocaptioner.cli.config.CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr("videocaptioner.cli.config.CONFIG_FILE", tmp_path / "config" / "config.toml")
    # Unit tests run offline; service tests are integration-gated and fixtures set their own credentials.
    for variable in ENV_MAP:
        monkeypatch.delenv(variable, raising=False)


@pytest.fixture
def mock_llm_client(monkeypatch):
    """Supply the offline service fixture referenced by split and Qt pipeline tests."""
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://offline.invalid/v1")
    monkeypatch.setenv("OPENAI_MODEL", "offline-model")
    thread_module = sys.modules.get("videocaptioner.ui.thread.subtitle_thread")
    if thread_module is not None:
        monkeypatch.setattr(thread_module, "check_llm_connection", lambda *a: (True, "offline"))

    def answer(messages, **kwargs):
        user = next(m["content"] for m in messages if m["role"] == "user")
        system = messages[0]["content"]
        if user.startswith("Please use multiple <br>"):
            text = user.split("\n", 1)[1]
            units = re.findall(r"[\u4e00-\u9fff]|[^\s\u4e00-\u9fff]+\s*|\s+", text)
            content = "<br>".join("".join(units[i:i + 12]) for i in range(0, len(units), 12))
        elif "<input_subtitle>" in user:
            value = re.search(r"<input_subtitle>(.*?)</input_subtitle>", user, re.DOTALL)
            content = json.dumps(ast.literal_eval(value.group(1)), ensure_ascii=False)
        else:
            source = json.loads(user)
            translated = {k: "离线翻译字幕" for k in source}
            if '"src"' in system:
                translated = {k: {"src": v, "tr": "离线翻译字幕"} for k, v in source.items()}
            content = json.dumps(translated, ensure_ascii=False)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    for module in ["videocaptioner.core.split.split_by_llm", "videocaptioner.core.optimize.optimize",
                   "videocaptioner.core.translate.llm_translator", "videocaptioner.core.llm.client"]:
        monkeypatch.setattr(f"{module}.call_llm", answer)

    def google_chunk(self, subtitle_chunk):
        for item in subtitle_chunk:
            item.translated_text = "离线翻译字幕"
        return subtitle_chunk

    monkeypatch.setattr("videocaptioner.core.translate.google_translator.GoogleTranslator._translate_chunk", google_chunk)
    return answer


@pytest.fixture
def sample_asr_data():
    """Create sample ASR data for translation testing."""
    segments = [
        ASRDataSeg(start_time=0, end_time=1000, text="I am a student"),
        ASRDataSeg(start_time=1000, end_time=2000, text="You are a teacher"),
        ASRDataSeg(start_time=2000, end_time=3000, text="VideoCaptioner is a tool for captioning videos"),
    ]
    return ASRData(segments)


@pytest.fixture
def sample_translate_data():
    """Create sample translation data for testing."""
    return [
        SubtitleProcessData(index=1, original_text="I am a student", translated_text=""),
        SubtitleProcessData(index=2, original_text="You are a teacher", translated_text=""),
        SubtitleProcessData(index=3, original_text="VideoCaptioner is a tool for captioning videos", translated_text=""),
    ]


@pytest.fixture
def target_language():
    """Default target language for translation tests."""
    return TargetLanguage.SIMPLIFIED_CHINESE


@pytest.fixture
def check_env_vars():
    """Check if required environment variables are set."""
    def _check(*var_names):
        missing = [var for var in var_names if not os.getenv(var)]
        if missing:
            pytest.skip(f"Required environment variables not set: {', '.join(missing)}")
    return _check


@pytest.fixture
def expected_translations() -> Dict[str, Dict[str, List[str]]]:
    """Expected translation keywords for quality validation."""
    return {
        "简体中文": {
            "I am a student": ["学生"],
            "You are a teacher": ["老师", "教师"],
            "VideoCaptioner is a tool for captioning videos": ["工具"],
        },
        "日本語": {
            "I am a student": ["学生"],
            "You are a teacher": ["先生", "教師"],
        },
        "English": {
            "我是学生": ["student"],
            "你是老师": ["teacher"],
        },
    }


def assert_translation_quality(original: str, translated: str, expected_keywords: List[str]) -> None:
    """Validate translation contains expected keywords."""
    assert translated, f"Translation is empty for: {original}"
    found_keywords = [kw for kw in expected_keywords if kw in translated]
    assert found_keywords, (
        f"Translation quality issue:\n"
        f"  Original: {original}\n"
        f"  Translated: {translated}\n"
        f"  Expected keywords: {expected_keywords}"
    )
