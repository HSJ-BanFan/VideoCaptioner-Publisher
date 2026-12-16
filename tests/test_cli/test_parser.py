"""Tests for CLI argument parsing — verify all commands parse correctly."""

import pytest

from videocaptioner.cli import exit_codes as EXIT
from videocaptioner.cli.commands.process import _resolve_final_output_path
from videocaptioner.cli.main import _build_cli_overrides, build_parser, main


@pytest.mark.parametrize("flags", [[], ["--no-metadata"], ["--no-thumbnail"], ["--no-metadata", "--no-thumbnail"]])
def test_download_sidecar_flags(flags):
    args = build_parser().parse_args(["download", "https://example.invalid/video", *flags])
    assert args.no_metadata is ("--no-metadata" in flags)
    assert args.no_thumbnail is ("--no-thumbnail" in flags)


def test_download_help_documents_sidecars(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["download", "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "--no-metadata" in help_text
    assert "--no-thumbnail" in help_text
    assert "FFmpeg" in help_text


@pytest.mark.parametrize("command", ["subtitle", "process"])
def test_pacing_switch_is_hidden_and_overrides_config(command, capsys):
    parser = build_parser()
    args = parser.parse_args([command, "input.srt", "--no-pacing-hint"])
    assert _build_cli_overrides(args)["translate"]["pacing_hint"] is False
    assert "pacing_hint" not in _build_cli_overrides(parser.parse_args([command, "input.srt"])).get("translate", {})
    with pytest.raises(SystemExit):
        parser.parse_args([command, "--help"])
    assert "--no-pacing-hint" not in capsys.readouterr().out


@pytest.mark.parametrize("command", ["dub", "process"])
def test_native_rate_switch_is_hidden_and_overrides_config(command, capsys):
    parser = build_parser()
    args = parser.parse_args([command, "input.srt", "--no-native-rate"])
    assert _build_cli_overrides(args)["dubbing"]["native_rate_resynthesis"] is False
    with pytest.raises(SystemExit):
        parser.parse_args([command, "--help"])
    assert "--no-native-rate" not in capsys.readouterr().out


@pytest.mark.parametrize("command", ["dub", "process"])
def test_speed_limit_flag_is_configurable_without_changing_base_rate(command):
    parser = build_parser()
    args = parser.parse_args([command, "input.srt", "--max-speed", "1.1"])
    overrides = _build_cli_overrides(args)["dubbing"]
    assert overrides["max_speed"] == 1.1
    assert "speed" not in overrides


class TestMainParser:
    def test_no_args_tries_gui(self, monkeypatch):
        # No args: tries to launch GUI. Mock GUI import to avoid opening it in tests.
        import builtins
        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "videocaptioner.ui.main":
                raise ImportError("mocked")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)
        assert main([]) == EXIT.DEPENDENCY_MISSING

    def test_version(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main(["--version"])
        assert exc.value.code == 0
        assert "videocaptioner" in capsys.readouterr().out

    def test_invalid_subcommand(self):
        with pytest.raises(SystemExit) as exc:
            main(["nonexistent"])
        assert exc.value.code == 2

    def test_help(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main(["--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert "transcribe" in out
        assert "gui" in out
        assert "subtitle" in out
        assert "synthesize" in out
        assert "process" in out
        assert "download" in out
        assert "config" in out
        assert "doctor" in out

    def test_gui_command_reports_missing_gui_dependencies(self, monkeypatch):
        import builtins

        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "videocaptioner.ui.main":
                raise ImportError("mocked")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)
        assert main(["gui"]) == EXIT.DEPENDENCY_MISSING


class TestTranscribeParser:
    def test_missing_input(self):
        with pytest.raises(SystemExit) as exc:
            main(["transcribe"])
        assert exc.value.code == 2

    def test_invalid_asr(self):
        with pytest.raises(SystemExit) as exc:
            main(["transcribe", "test.mp4", "--asr", "invalid"])
        assert exc.value.code == 2

    def test_file_not_found(self):
        assert main(["transcribe", "/nonexistent/file.mp4"]) == EXIT.FILE_NOT_FOUND

    def test_verbose_quiet_mutually_exclusive(self):
        with pytest.raises(SystemExit) as exc:
            main(["transcribe", "test.mp4", "-v", "-q"])
        assert exc.value.code == 2


class TestSubtitleParser:
    def test_missing_input(self):
        with pytest.raises(SystemExit) as exc:
            main(["subtitle"])
        assert exc.value.code == 2

    def test_file_not_found(self):
        assert main(["subtitle", "/nonexistent/file.srt"]) == EXIT.FILE_NOT_FOUND

    def test_invalid_translator(self):
        with pytest.raises(SystemExit) as exc:
            main(["subtitle", "test.srt", "--translator", "invalid"])
        assert exc.value.code == 2

    def test_invalid_target_language(self, tmp_path):
        srt = tmp_path / "test.srt"
        srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n")
        result = main(["subtitle", str(srt), "--translator", "bing", "--target-language", "xyz"])
        assert result == EXIT.USAGE_ERROR

    def test_invalid_format(self):
        with pytest.raises(SystemExit) as exc:
            main(["subtitle", "test.srt", "--format", "vtt"])
        assert exc.value.code == 2

    def test_subtitle_help_v13_public_and_hidden_flags(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main(["subtitle", "--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        for flag in ("--optimize", "--glossary", "--metadata-file", "--context-file", "--no-auto-glossary", "--display-split"):
            assert flag in out
        for hidden in (
            "--sentence-first",
            "--legacy-split",
            "--chapter-minutes",
            "--no-echo-anchoring",
            "--no-targeted-repair",
            "--max-repair-ratio",
            "--display-max-cjk",
        ):
            assert hidden not in out

    def test_subtitle_v13_cli_overrides(self):
        parser = build_parser()
        args = parser.parse_args([
            "subtitle",
            "input.srt",
            "--optimize",
            "--glossary",
            "terms.csv",
            "--metadata-file",
            "video.info.json",
            "--context-file",
            "video.context.json",
            "--no-auto-glossary",
            "--display-split",
            "--legacy-split",
            "--chapter-minutes",
            "20",
            "--no-echo-anchoring",
            "--no-targeted-repair",
            "--max-repair-ratio",
            "0.08",
            "--display-max-cjk",
            "15",
        ])
        overrides = _build_cli_overrides(args)
        assert overrides["subtitle"]["optimize"] is True
        assert overrides["subtitle"]["sentence_first"] is False
        assert overrides["subtitle"]["display_split"] is True
        assert overrides["subtitle"]["display_max_cjk"] == 15
        assert overrides["dubbing"]["display_max_cjk"] == 15
        assert overrides["translate"]["glossary_file"] == "terms.csv"
        assert overrides["translate"]["metadata_file"] == "video.info.json"
        assert overrides["translate"]["context_file"] == "video.context.json"
        assert overrides["translate"]["auto_glossary"] is False
        assert overrides["translate"]["chapter_minutes"] == 20
        assert overrides["translate"]["echo_anchoring"] is False
        assert overrides["translate"]["targeted_repair"] is False
        assert overrides["translate"]["max_repair_ratio"] == pytest.approx(0.08)

    def test_subtitle_no_optimize_overrides_optimize(self):
        parser = build_parser()
        args = parser.parse_args(["subtitle", "input.srt", "--optimize", "--no-optimize"])
        overrides = _build_cli_overrides(args)
        assert overrides["subtitle"]["optimize"] is False

    def test_subtitle_display_max_cjk_zero_override(self):
        parser = build_parser()
        args = parser.parse_args(["subtitle", "input.srt", "--display-max-cjk", "0"])
        overrides = _build_cli_overrides(args)
        assert overrides["subtitle"]["display_max_cjk"] == 0
        assert overrides["dubbing"]["display_max_cjk"] == 0

    def test_subtitle_sentence_first_opt_in_and_legacy_override(self):
        parser = build_parser()
        args = parser.parse_args(["subtitle", "input.srt", "--sentence-first"])
        overrides = _build_cli_overrides(args)
        assert overrides["subtitle"]["sentence_first"] is True

        args_both = parser.parse_args(["subtitle", "input.srt", "--sentence-first", "--legacy-split"])
        overrides_both = _build_cli_overrides(args_both)
        assert overrides_both["subtitle"]["sentence_first"] is False


class TestSynthesizeParser:
    def test_missing_subtitle_flag(self):
        with pytest.raises(SystemExit) as exc:
            main(["synthesize", "video.mp4"])
        assert exc.value.code == 2

    def test_file_not_found(self):
        assert main(["synthesize", "/no/video.mp4", "-s", "/no/sub.srt"]) == EXIT.FILE_NOT_FOUND

    def test_synthesize_help_includes_no_hwaccel(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main(["synthesize", "--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert "--no-hwaccel" in out


class TestDownloadParser:
    def test_download_help_includes_download_options(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main(["download", "--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert "--cookies-from-browser" in out
        assert "--format" in out
        assert "--proxy" in out


class TestProcessParser:
    def test_dub_options_parse_with_missing_input(self):
        result = main([
            "process",
            "/no/video.mp4",
            "--dub-only",
            "--dub-provider",
            "siliconflow",
            "--dub-preset",
            "siliconflow-cn-female",
            "--tts-model",
            "FunAudioLLM/CosyVoice2-0.5B",
            "--voice",
            "FunAudioLLM/CosyVoice2-0.5B:anna",
        ])
        assert result == EXIT.FILE_NOT_FOUND

    def test_process_dub_final_output_defaults_to_dubbed_captioned(self, tmp_path):
        result = _resolve_final_output_path(None, tmp_path, tmp_path / "talk.mp4", True, False, False)

        assert result.endswith("talk_dubbed_captioned.mp4")

    def test_process_dub_only_uses_user_output_file(self, tmp_path):
        result = _resolve_final_output_path(str(tmp_path / "final.mp4"), tmp_path, tmp_path / "talk.mp4", True, True, False)

        assert result.endswith("final.mp4")

    def test_process_help_hides_advanced_dubbing_options(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main(["process", "--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert "--preset" in out
        assert "--timing" in out
        assert "--audio-mode" in out
        assert "--style-prompt" not in out
        assert "--tts-api-base" not in out
        for flag in ("--optimize", "--glossary", "--metadata-file", "--context-file", "--no-auto-glossary", "--display-split"):
            assert flag in out
        for hidden in (
            "--sentence-first",
            "--legacy-split",
            "--chapter-minutes",
            "--no-echo-anchoring",
            "--no-targeted-repair",
            "--max-repair-ratio",
            "--display-max-cjk",
        ):
            assert hidden not in out

    def test_process_v13_cli_overrides(self):
        parser = build_parser()
        args = parser.parse_args([
            "process",
            "video.mp4",
            "--optimize",
            "--glossary",
            "g.toml",
            "--metadata-file",
            "v.info.json",
            "--context-file",
            "v.context.json",
            "--no-auto-glossary",
            "--display-split",
            "--legacy-split",
            "--chapter-minutes",
            "10",
            "--no-echo-anchoring",
            "--no-targeted-repair",
            "--max-repair-ratio",
            "0.03",
            "--display-max-cjk",
            "18",
        ])
        overrides = _build_cli_overrides(args)
        assert overrides["subtitle"]["optimize"] is True
        assert overrides["subtitle"]["sentence_first"] is False
        assert overrides["subtitle"]["display_split"] is True
        assert overrides["subtitle"]["display_max_cjk"] == 18
        assert overrides["dubbing"]["display_max_cjk"] == 18
        assert overrides["translate"]["glossary_file"] == "g.toml"
        assert overrides["translate"]["metadata_file"] == "v.info.json"
        assert overrides["translate"]["context_file"] == "v.context.json"
        assert overrides["translate"]["auto_glossary"] is False
        assert overrides["translate"]["chapter_minutes"] == 10
        assert overrides["translate"]["echo_anchoring"] is False
        assert overrides["translate"]["targeted_repair"] is False
        assert overrides["translate"]["max_repair_ratio"] == pytest.approx(0.03)

    def test_process_sentence_first_opt_in_override(self):
        parser = build_parser()
        args = parser.parse_args(["process", "video.mp4", "--sentence-first"])
        overrides = _build_cli_overrides(args)
        assert overrides["subtitle"]["sentence_first"] is True


class TestDubParser:
    def test_missing_subtitle(self):
        with pytest.raises(SystemExit) as exc:
            main(["dub"])
        assert exc.value.code == 2

    def test_file_not_found(self):
        assert main(["dub", "/no/sub.srt"]) == EXIT.FILE_NOT_FOUND

    def test_help_hides_provider_details(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main(["dub", "--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert "--preset" in out
        assert "--speak" in out
        assert "--adapt-length" in out
        assert "--style-prompt" not in out
        assert "--tts-model" not in out
        assert "--dub-preset" not in out
        assert "--display-max-cjk" not in out

    def test_dub_parses_hidden_display_max_cjk(self):
        parser = build_parser()
        args = parser.parse_args(["dub", "sub.srt", "--display-max-cjk", "15"])
        overrides = _build_cli_overrides(args)
        assert overrides["dubbing"]["display_max_cjk"] == 15
        assert overrides["subtitle"]["display_max_cjk"] == 15

    def test_gemini_clone_fails_before_synthesis(self, tmp_path):
        srt = tmp_path / "test.srt"
        srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
        ref = tmp_path / "ref.wav"
        ref.write_bytes(b"not real audio")

        result = main([
            "dub",
            str(srt),
            "--preset",
            "gemini-en-friendly",
            "--tts-api-key",
            "test-key",
            "--clone-audio",
            str(ref),
            "--clone-text",
            "Hello",
        ])

        assert result == EXIT.USAGE_ERROR

    def test_edge_clone_fails_before_synthesis_without_api_key(self, tmp_path):
        srt = tmp_path / "test.srt"
        srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
        ref = tmp_path / "ref.wav"
        ref.write_bytes(b"not real audio")

        result = main([
            "dub",
            str(srt),
            "--preset",
            "edge-cn-female",
            "--clone-audio",
            str(ref),
            "--clone-text",
            "Hello",
        ])

        assert result == EXIT.USAGE_ERROR


class TestConfigParser:
    def test_no_action(self):
        assert main(["config"]) == EXIT.USAGE_ERROR

    def test_set_unknown_key(self):
        assert main(["config", "set", "garbage.key", "value"]) == EXIT.GENERAL_ERROR

    def test_set_section_key(self):
        assert main(["config", "set", "subtitle", "bad"]) == EXIT.GENERAL_ERROR

    def test_set_invalid_int(self):
        assert main(["config", "set", "subtitle.thread_num", "abc"]) == EXIT.GENERAL_ERROR

    def test_set_invalid_bool(self):
        assert main(["config", "set", "subtitle.optimize", "maybe"]) == EXIT.GENERAL_ERROR

    def test_get_unknown_key(self):
        assert main(["config", "get", "nonexistent.key"]) == EXIT.GENERAL_ERROR

    def test_show(self, capsys):
        result = main(["config", "show"])
        assert result == EXIT.SUCCESS
        out = capsys.readouterr().out
        assert "llm:" in out
        assert "api_key" in out

    def test_path(self, capsys):
        result = main(["config", "path"])
        assert result == EXIT.SUCCESS
        out = capsys.readouterr().out
        assert "config.toml" in out

    def test_init_print_template(self, capsys):
        result = main(["config", "init", "--non-interactive", "--print-template", "--profile", "dubbing"])
        assert result == EXIT.SUCCESS
        out = capsys.readouterr().out
        assert "[dubbing]" in out
        assert "edge-cn-female" in out
        assert "audio_mode" in out


class TestDoctorParser:
    def test_doctor_json(self, capsys):
        result = main(["doctor", "--json"])
        assert result in {EXIT.SUCCESS, EXIT.DEPENDENCY_MISSING}
        out = capsys.readouterr().out
        assert '"checks"' in out

    def test_doctor_help(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main(["doctor", "--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert "--json" in out
        assert "--check-api" in out
