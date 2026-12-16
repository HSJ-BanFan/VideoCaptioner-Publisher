"""Tests for CLI config system — TOML read/write, merging, type safety."""

import json
import os
from argparse import Namespace

import pytest

from videocaptioner.cli import config as cli_config
from videocaptioner.cli import exit_codes as EXIT
from videocaptioner.cli.commands import config_cmd, doctor
from videocaptioner.cli.config import (
    DEFAULTS,
    _deep_merge,
    _get_nested,
    _parse_value,
    _set_nested,
    _toml_value,
    build_config,
    load_config_file,
    load_env_overrides,
    save_config_value,
)
from videocaptioner.cli.main import main


def test_default_dubbing_uses_keyless_edge_tts():
    assert DEFAULTS["dubbing"]["provider"] == "edge"
    assert DEFAULTS["dubbing"]["preset"] == "edge-cn-female"
    assert DEFAULTS["dubbing"]["api_key"] == ""
    assert DEFAULTS["dubbing"]["voice"] == "zh-CN-XiaoxiaoNeural"
    assert DEFAULTS["dubbing"]["display_max_cjk"] == 24
    assert DEFAULTS["dubbing"]["max_speed"] == 1.20
    assert DEFAULTS["dubbing"]["speed"] == 1.05
    assert DEFAULTS["dubbing"]["max_early_borrow_ms"] == 450
    assert DEFAULTS["dubbing"]["max_lookahead_push_ms"] == 650
    assert DEFAULTS["dubbing"]["native_rate_resynthesis"] is True


@pytest.mark.parametrize("timing,expected", [("balanced", 1.2), ("strict", 1.2), ("natural", 1.2)])
def test_pacing_timing_config_defaults(timing, expected):
    from videocaptioner.cli.commands.dub import _build_dubbing_config

    cfg = _build_dubbing_config(build_config(cli_overrides={"dubbing": {"timing": timing}}), {})
    assert cfg.max_speed == expected
    assert cfg.speed == 1.05
    assert cfg.max_early_borrow_ms == 450
    assert cfg.max_lookahead_push_ms == 650
    assert cfg.native_rate_resynthesis is True


@pytest.mark.parametrize("timing,expected", [("balanced", 1.4), ("strict", 1.4), ("natural", 1.25)])
def test_explicit_speed_limit_preserves_existing_timing_modes(tmp_path, monkeypatch, timing, expected):
    from videocaptioner.cli.commands.dub import _build_dubbing_config

    for name in ("VIDEOCAPTIONER_TTS_MAX_SPEED", "VIDEOCAPTIONER_DUB_TIMING"):
        monkeypatch.delenv(name, raising=False)
    cfg = build_config(config_path=tmp_path / "missing.toml",
                       cli_overrides={"dubbing": {"timing": timing, "max_speed": 1.4}})
    assert _build_dubbing_config(cfg, {}).max_speed == expected


def test_speed_limit_file_environment_and_cli_priority(tmp_path, monkeypatch):
    monkeypatch.delenv("VIDEOCAPTIONER_TTS_MAX_SPEED", raising=False)
    path = tmp_path / "config.toml"
    path.write_text('[dubbing]\nmax_speed = 1.15\n', encoding="utf-8")
    assert build_config(config_path=path)["dubbing"]["max_speed"] == 1.15
    monkeypatch.setenv("VIDEOCAPTIONER_TTS_MAX_SPEED", "1.2")
    assert build_config(config_path=path)["dubbing"]["max_speed"] == 1.2
    cfg = build_config(config_path=path, cli_overrides={"dubbing": {"max_speed": 1.1}})
    assert cfg["dubbing"]["max_speed"] == 1.1
    assert cfg["dubbing"]["speed"] == 1.05


def test_v13_subtitle_and_translate_defaults():
    sub = DEFAULTS["subtitle"]
    assert sub["optimize"] is True
    assert sub["sentence_first"] is False
    assert sub["max_word_count_cjk"] == 26
    assert sub["max_word_count_english"] == 20
    assert sub["display_split"] is False
    assert sub["display_max_cjk"] == 24
    assert sub["max_sentence_words_english"] == 28
    assert sub["max_sentence_chars_cjk"] == 42
    assert sub["max_sentence_duration_ms"] == 10000

    tr = DEFAULTS["translate"]
    assert tr["auto_glossary"] is True
    assert tr["glossary_file"] == ""
    assert tr["metadata_file"] == ""
    assert tr["context_file"] == ""
    assert tr["chapter_minutes"] == 15
    assert tr["echo_anchoring"] is True
    assert tr["targeted_repair"] is True
    assert tr["max_repair_ratio"] == 0.05
    assert tr["pacing_hint"] is True
    assert "speed_trim_threshold" not in tr
    assert "speed_trim_min_slot_ms" not in tr


class TestDeepMerge:
    def test_flat_override(self):
        assert _deep_merge({"a": 1}, {"a": 2}) == {"a": 2}

    def test_nested_merge(self):
        base = {"x": {"a": 1, "b": 2}}
        override = {"x": {"b": 3, "c": 4}}
        result = _deep_merge(base, override)
        assert result == {"x": {"a": 1, "b": 3, "c": 4}}

    def test_does_not_mutate_base(self):
        base = {"a": 1}
        _deep_merge(base, {"a": 2})
        assert base == {"a": 1}

    def test_empty_override(self):
        base = {"a": 1}
        assert _deep_merge(base, {}) == {"a": 1}


class TestNestedAccess:
    def test_get_nested(self):
        d = {"a": {"b": {"c": 42}}}
        assert _get_nested(d, "a.b.c") == 42

    def test_get_nested_missing(self):
        assert _get_nested({"a": 1}, "b", "default") == "default"

    def test_get_nested_deep_missing(self):
        assert _get_nested({"a": {"b": 1}}, "a.c.d", None) is None

    def test_set_nested(self):
        d: dict = {}
        _set_nested(d, "a.b.c", 42)
        assert d == {"a": {"b": {"c": 42}}}

    def test_set_nested_overwrite(self):
        d = {"a": {"b": 1}}
        _set_nested(d, "a.b", 2)
        assert d == {"a": {"b": 2}}


class TestParseValue:
    def test_bool_true(self):
        assert _parse_value("true", "subtitle.optimize") is True
        assert _parse_value("yes", "subtitle.optimize") is True
        assert _parse_value("1", "subtitle.optimize") is True

    def test_bool_false(self):
        assert _parse_value("false", "subtitle.optimize") is False
        assert _parse_value("no", "subtitle.optimize") is False
        assert _parse_value("0", "subtitle.optimize") is False

    def test_bool_invalid(self):
        with pytest.raises(ValueError, match="Expected boolean"):
            _parse_value("maybe", "subtitle.optimize")

    def test_int(self):
        assert _parse_value("8", "subtitle.thread_num") == 8
        assert isinstance(_parse_value("8", "subtitle.thread_num"), int)

    def test_int_invalid(self):
        with pytest.raises(ValueError, match="Expected integer"):
            _parse_value("abc", "subtitle.thread_num")

    def test_string(self):
        assert _parse_value("gpt-4o", "llm.model") == "gpt-4o"

    def test_unknown_key_stays_string(self):
        # Key not in DEFAULTS → stays string
        assert _parse_value("anything", "unknown.key") == "anything"

    def test_v13_typed_values(self):
        assert _parse_value("0.08", "translate.max_repair_ratio") == pytest.approx(0.08)
        assert _parse_value("20", "translate.chapter_minutes") == 20
        assert _parse_value("true", "subtitle.display_split") is True
        assert _parse_value("0", "dubbing.display_max_cjk") == 0
        assert isinstance(_parse_value("0", "dubbing.display_max_cjk"), int)


class TestTomlValue:
    def test_bool(self):
        assert _toml_value(True) == "true"
        assert _toml_value(False) == "false"

    def test_int(self):
        assert _toml_value(42) == "42"

    def test_float(self):
        assert _toml_value(0.5) == "0.5"

    def test_string(self):
        assert _toml_value("hello") == '"hello"'

    def test_string_with_quotes(self):
        assert _toml_value('say "hi"') == '"say \\"hi\\""'

    def test_string_with_newline(self):
        assert _toml_value("line1\nline2") == '"line1\\nline2"'


class TestConfigRoundtrip:
    def test_save_and_load(self, tmp_path):
        config_file = tmp_path / "config.toml"

        save_config_value("llm.model", "gpt-4o", config_path=config_file)
        save_config_value("subtitle.thread_num", "8", config_path=config_file)
        save_config_value("subtitle.optimize", "false", config_path=config_file)

        loaded = load_config_file(config_file)
        assert loaded["llm"]["model"] == "gpt-4o"
        assert loaded["subtitle"]["thread_num"] == 8
        assert loaded["subtitle"]["optimize"] is False


class TestBuildConfig:
    def test_defaults_only(self):
        config = build_config(config_path=None)
        assert config["llm"]["model"] == DEFAULTS["llm"]["model"]

    def test_cli_overrides(self):
        config = build_config(cli_overrides={"llm": {"model": "custom"}})
        assert config["llm"]["model"] == "custom"

    def test_env_overrides(self, monkeypatch):
        monkeypatch.setenv("VIDEOCAPTIONER_LLM_MODEL", "env-model")
        config = build_config()
        assert config["llm"]["model"] == "env-model"

    def test_priority_cli_over_env(self, monkeypatch):
        monkeypatch.setenv("VIDEOCAPTIONER_LLM_MODEL", "env-model")
        config = build_config(cli_overrides={"llm": {"model": "cli-model"}})
        assert config["llm"]["model"] == "cli-model"

    def test_env_values_are_typed(self, monkeypatch):
        monkeypatch.setenv("VIDEOCAPTIONER_TTS_MAX_SPEED", "2.0")
        monkeypatch.setenv("VIDEOCAPTIONER_TTS_WORKERS", "3")
        monkeypatch.setenv("VIDEOCAPTIONER_TTS_REWRITE_TOO_LONG", "true")
        monkeypatch.setenv("VIDEOCAPTIONER_TTS_MIX_ORIGINAL_AUDIO", "false")

        overrides = load_env_overrides()

        assert overrides["dubbing"]["max_speed"] == 2.0
        assert overrides["dubbing"]["tts_workers"] == 3
        assert overrides["dubbing"]["rewrite_too_long"] is True
        assert overrides["dubbing"]["mix_original_audio"] is False

    def test_env_glossary_file_override(self, monkeypatch):
        monkeypatch.setenv("VIDEOCAPTIONER_GLOSSARY_FILE", "/tmp/domain_terms.csv")

        overrides = load_env_overrides()
        assert overrides["translate"]["glossary_file"] == "/tmp/domain_terms.csv"

        config = build_config()
        assert config["translate"]["glossary_file"] == "/tmp/domain_terms.csv"


def test_config_and_doctor_respect_isolated_config(tmp_path, capsys):
    expected = tmp_path / "config" / "config.toml"
    assert config_cmd.run(Namespace(config_action="path"), {}) == EXIT.SUCCESS
    assert capsys.readouterr().out.strip() == str(expected)
    assert main(["config", "path"]) == EXIT.SUCCESS
    assert capsys.readouterr().out.strip() == str(expected)
    doctor.run(Namespace(json=True), {})
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert next(check for check in checks if check["name"] == "config.file")["message"] == f"Config file does not exist: {expected}"
    main(["doctor", "--json"])
    checks = json.loads(capsys.readouterr().out)["checks"]
    config_check = next(check for check in checks if check["name"] == "config.file")
    assert config_check["message"] == f"Config file does not exist: {expected}"



def test_host_config_environment_is_cleared():
    assert all(name not in os.environ for name in cli_config.ENV_MAP)
    assert cli_config.build_config()["llm"]["api_key"] == ""



def test_body_can_override_isolated_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    assert cli_config.build_config()["llm"]["api_key"] == "offline-test-key"
