"""Offline unit tests for V1.3 subtitle & process CLI orchestration."""

import json
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock

from videocaptioner.cli import exit_codes as EXIT
from videocaptioner.cli.commands import process as process_cmd
from videocaptioner.cli.commands import subtitle as subtitle_cmd
from videocaptioner.cli.config import build_config
from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg


def _make_word_srt(path: Path) -> None:
    path.write_text(
        "1\n00:00:00,000 --> 00:00:00,400\nHello\n\n"
        "2\n00:00:00,400 --> 00:00:00,900\nworld.\n",
        encoding="utf-8",
    )


def _make_llm_config(**overrides) -> dict:
    cfg = build_config(
        cli_overrides={
            "llm": {
                "api_key": "test-key",
                "api_base": "http://127.0.0.1:9999/v1",
                "model": "test-model",
            },
            "translate": {
                "service": "llm",
                "target_language": "zh-Hans",
            },
            **overrides,
        }
    )
    return cfg


def _make_subtitle_args(input_path: Path, output_path: Path, **extra) -> Namespace:
    base = {
        "input": str(input_path),
        "output": str(output_path),
        "format": "srt",
        "optimize": False,
        "no_optimize": False,
        "no_translate": False,
        "no_split": False,
        "legacy_split": False,
        "display_split": False,
        "display_max_cjk": None,
        "translator": "llm",
        "target_language": "zh-Hans",
        "reflect": False,
        "glossary": None,
        "metadata_file": None,
        "context_file": None,
        "no_auto_glossary": False,
        "chapter_minutes": None,
        "no_echo_anchoring": False,
        "no_targeted_repair": False,
        "max_repair_ratio": None,
        "max_cjk": None,
        "max_english": None,
        "prompt": None,
        "prompt_file": None,
        "thread_num": None,
        "batch_size": None,
        "layout": None,
        "verbose": False,
        "quiet": True,
        "config": None,
    }
    base.update(extra)
    return Namespace(**base)


def _fake_translated_asr(text: str = "Hello world.", translated: str = "你好世界。") -> ASRData:
    return ASRData([ASRDataSeg(text=text, start_time=0, end_time=1000, translated_text=translated)])


def test_subtitle_v13_default_sentence_first_orchestration(tmp_path, monkeypatch):
    srt = tmp_path / "talk.srt"
    out = tmp_path / "talk_zh.srt"
    _make_word_srt(srt)

    grouped_asr = ASRData([ASRDataSeg(text="Hello world.", start_time=0, end_time=900)])
    mock_group = MagicMock(return_value=grouped_asr)
    mock_legacy_splitter = MagicMock()
    mock_optimizer = MagicMock()
    mock_display_split = MagicMock(side_effect=lambda data, **kw: data)

    fake_bundle = MagicMock(name="context_bundle")
    mock_scan = MagicMock(return_value=fake_bundle)

    mock_translator = MagicMock()
    mock_translator.translate_subtitle.return_value = _fake_translated_asr()
    mock_create_translator = MagicMock(return_value=mock_translator)

    monkeypatch.setattr("videocaptioner.core.split.sentence_grouper.group_words_to_sentences", mock_group)
    monkeypatch.setattr(
        "videocaptioner.core.split.sentence_grouper.split_translated_sentences_for_display",
        mock_display_split,
    )
    monkeypatch.setattr("videocaptioner.core.split.split.SubtitleSplitter", mock_legacy_splitter)
    monkeypatch.setattr("videocaptioner.core.optimize.optimize.SubtitleOptimizer", mock_optimizer)
    monkeypatch.setattr("videocaptioner.core.translate.glossary.scan_video_context", mock_scan)
    monkeypatch.setattr(
        "videocaptioner.core.translate.factory.TranslatorFactory.create_translator",
        mock_create_translator,
    )

    ret = subtitle_cmd.run(_make_subtitle_args(srt, out), _make_llm_config())

    assert ret == EXIT.SUCCESS
    assert out.exists()

    mock_group.assert_called_once()
    assert mock_group.call_args.kwargs["max_words_en"] == 28
    assert mock_group.call_args.kwargs["max_chars_cjk"] == 42
    assert mock_group.call_args.kwargs["max_duration_ms"] == 10000
    assert mock_group.call_args.kwargs["llm_model"] == "test-model"

    mock_legacy_splitter.assert_not_called()
    mock_optimizer.assert_not_called()
    mock_display_split.assert_not_called()

    mock_scan.assert_called_once()
    assert mock_scan.call_args.kwargs["cache_output_path"] == out.with_suffix(".context.json")
    assert mock_scan.call_args.kwargs["chapter_minutes"] == 15

    mock_create_translator.assert_called_once()
    t_kwargs = mock_create_translator.call_args.kwargs
    assert t_kwargs["echo_anchoring"] is True
    assert t_kwargs["enable_targeted_repair"] is True
    assert t_kwargs["context_bundle"] is fake_bundle
    assert t_kwargs["max_repair_ratio"] == 0.05
    assert t_kwargs["speed_trim_threshold"] == 1.7
    assert t_kwargs["speed_trim_min_slot_ms"] == 2500


def test_subtitle_context_file_skips_scan_and_merges_base_glossary(tmp_path, monkeypatch):
    srt = tmp_path / "talk.srt"
    out = tmp_path / "talk_zh.srt"
    ctx_file = tmp_path / "precomputed.context.json"
    glossary_file = tmp_path / "domain.csv"
    _make_word_srt(srt)
    ctx_file.write_text('{"video_summary": "demo", "glossary": [], "chapters": []}', encoding="utf-8")
    glossary_file.write_text("source,target\nWayfinder,Wayfinder\n", encoding="utf-8")

    fake_entries = [MagicMock(name="entry")]
    fake_bundle = MagicMock(name="loaded_bundle")
    mock_load_glossary = MagicMock(return_value=fake_entries)
    mock_load_context = MagicMock(return_value=fake_bundle)
    mock_scan = MagicMock()

    mock_translator = MagicMock()
    mock_translator.translate_subtitle.return_value = _fake_translated_asr()
    mock_create_translator = MagicMock(return_value=mock_translator)

    monkeypatch.setattr(
        "videocaptioner.core.split.sentence_grouper.group_words_to_sentences",
        lambda data, **kw: data,
    )
    monkeypatch.setattr("videocaptioner.core.translate.glossary.load_glossary_file", mock_load_glossary)
    monkeypatch.setattr("videocaptioner.core.translate.glossary.load_context_file", mock_load_context)
    monkeypatch.setattr("videocaptioner.core.translate.glossary.scan_video_context", mock_scan)
    monkeypatch.setattr(
        "videocaptioner.core.translate.factory.TranslatorFactory.create_translator",
        mock_create_translator,
    )

    ret = subtitle_cmd.run(
        _make_subtitle_args(srt, out, context_file=str(ctx_file), glossary=str(glossary_file)),
        _make_llm_config(),
    )

    assert ret == EXIT.SUCCESS
    mock_load_glossary.assert_called_once_with(glossary_file)
    mock_load_context.assert_called_once_with(ctx_file, base_glossary=fake_entries)
    mock_scan.assert_not_called()
    assert mock_create_translator.call_args.kwargs["context_bundle"] is fake_bundle


def test_subtitle_no_auto_glossary_uses_base_glossary_only(tmp_path, monkeypatch):
    srt = tmp_path / "talk.srt"
    out = tmp_path / "talk_zh.srt"
    glossary_file = tmp_path / "domain.txt"
    _make_word_srt(srt)
    glossary_file.write_text("Wayfinder\tWayfinder\n", encoding="utf-8")

    fake_entries = [MagicMock(name="entry")]
    mock_scan = MagicMock()
    mock_translator = MagicMock()
    mock_translator.translate_subtitle.return_value = _fake_translated_asr()
    mock_create_translator = MagicMock(return_value=mock_translator)

    monkeypatch.setattr(
        "videocaptioner.core.split.sentence_grouper.group_words_to_sentences",
        lambda data, **kw: data,
    )
    monkeypatch.setattr(
        "videocaptioner.core.translate.glossary.load_glossary_file",
        MagicMock(return_value=fake_entries),
    )
    monkeypatch.setattr("videocaptioner.core.translate.glossary.scan_video_context", mock_scan)
    monkeypatch.setattr(
        "videocaptioner.core.translate.factory.TranslatorFactory.create_translator",
        mock_create_translator,
    )

    ret = subtitle_cmd.run(
        _make_subtitle_args(srt, out, glossary=str(glossary_file), no_auto_glossary=True),
        _make_llm_config(),
    )

    assert ret == EXIT.SUCCESS
    mock_scan.assert_not_called()
    bundle = mock_create_translator.call_args.kwargs["context_bundle"]
    assert bundle is not None
    assert bundle.glossary == fake_entries


def test_subtitle_auto_detects_sibling_info_json(tmp_path, monkeypatch):
    vtt = tmp_path / "source.en-orig.vtt"
    out = tmp_path / "source_zh.srt"
    info_json = tmp_path / "source.info.json"
    vtt.write_text("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nHello world.\n", encoding="utf-8")
    info_json.write_text('{"title": "Wayfinder Demo"}', encoding="utf-8")

    fake_meta = MagicMock(name="meta")
    mock_load_meta = MagicMock(return_value=fake_meta)
    mock_scan = MagicMock(return_value=MagicMock(name="bundle"))
    mock_translator = MagicMock()
    mock_translator.translate_subtitle.return_value = _fake_translated_asr()

    monkeypatch.setattr(
        "videocaptioner.core.split.sentence_grouper.group_words_to_sentences",
        lambda data, **kw: data,
    )
    monkeypatch.setattr("videocaptioner.core.translate.glossary.load_metadata_file", mock_load_meta)
    monkeypatch.setattr("videocaptioner.core.translate.glossary.scan_video_context", mock_scan)
    monkeypatch.setattr(
        "videocaptioner.core.translate.factory.TranslatorFactory.create_translator",
        MagicMock(return_value=mock_translator),
    )

    ret = subtitle_cmd.run(_make_subtitle_args(vtt, out), _make_llm_config())

    assert ret == EXIT.SUCCESS
    mock_load_meta.assert_called_once_with(info_json)
    assert mock_scan.call_args.kwargs["metadata"] is fake_meta


def test_subtitle_display_split_invokes_display_splitter(tmp_path, monkeypatch):
    srt = tmp_path / "talk.srt"
    out = tmp_path / "talk_zh.srt"
    _make_word_srt(srt)

    translated = _fake_translated_asr(
        text="This is a fairly long translated sentence.",
        translated="这是一段比较长的中文翻译句子，应该被切分成两行显示。",
    )
    split_out = ASRData(
        [
            ASRDataSeg(text="This is a fairly long", start_time=0, end_time=500, translated_text="这是一段比较长的中文翻译句子，"),
            ASRDataSeg(text="translated sentence.", start_time=500, end_time=1000, translated_text="应该被切分成两行显示。"),
        ]
    )
    mock_display_split = MagicMock(return_value=split_out)
    mock_translator = MagicMock()
    mock_translator.translate_subtitle.return_value = translated

    monkeypatch.setattr(
        "videocaptioner.core.split.sentence_grouper.group_words_to_sentences",
        lambda data, **kw: data,
    )
    monkeypatch.setattr(
        "videocaptioner.core.split.sentence_grouper.split_translated_sentences_for_display",
        mock_display_split,
    )
    monkeypatch.setattr("videocaptioner.core.translate.glossary.scan_video_context", MagicMock(return_value=None))
    monkeypatch.setattr(
        "videocaptioner.core.translate.factory.TranslatorFactory.create_translator",
        MagicMock(return_value=mock_translator),
    )

    ret = subtitle_cmd.run(
        _make_subtitle_args(srt, out, display_split=True, display_max_cjk=15),
        _make_llm_config(),
    )

    assert ret == EXIT.SUCCESS
    mock_display_split.assert_called_once_with(translated, max_display_cjk=15)


def test_subtitle_legacy_split_falls_back_to_subtitle_splitter(tmp_path, monkeypatch):
    srt = tmp_path / "talk.srt"
    out = tmp_path / "talk_zh.srt"
    _make_word_srt(srt)

    mock_group = MagicMock()
    mock_display_split = MagicMock()
    mock_splitter_inst = MagicMock()
    mock_splitter_inst.split_subtitle.side_effect = lambda data: data
    mock_splitter_cls = MagicMock(return_value=mock_splitter_inst)

    mock_translator = MagicMock()
    mock_translator.translate_subtitle.return_value = _fake_translated_asr()

    monkeypatch.setattr("videocaptioner.core.split.sentence_grouper.group_words_to_sentences", mock_group)
    monkeypatch.setattr(
        "videocaptioner.core.split.sentence_grouper.split_translated_sentences_for_display",
        mock_display_split,
    )
    monkeypatch.setattr("videocaptioner.core.split.split.SubtitleSplitter", mock_splitter_cls)
    monkeypatch.setattr("videocaptioner.core.translate.glossary.scan_video_context", MagicMock(return_value=None))
    monkeypatch.setattr(
        "videocaptioner.core.translate.factory.TranslatorFactory.create_translator",
        MagicMock(return_value=mock_translator),
    )

    ret = subtitle_cmd.run(
        _make_subtitle_args(srt, out, legacy_split=True, display_split=True),
        _make_llm_config(),
    )

    assert ret == EXIT.SUCCESS
    mock_splitter_cls.assert_called_once()
    mock_splitter_inst.split_subtitle.assert_called_once()
    mock_group.assert_not_called()
    mock_display_split.assert_not_called()


def test_subtitle_missing_glossary_context_metadata_return_file_not_found(tmp_path):
    srt = tmp_path / "talk.srt"
    out = tmp_path / "talk_zh.srt"
    _make_word_srt(srt)
    cfg = _make_llm_config()

    assert (
        subtitle_cmd.run(_make_subtitle_args(srt, out, glossary=str(tmp_path / "missing.csv")), cfg)
        == EXIT.FILE_NOT_FOUND
    )
    assert (
        subtitle_cmd.run(_make_subtitle_args(srt, out, context_file=str(tmp_path / "missing.context.json")), cfg)
        == EXIT.FILE_NOT_FOUND
    )
    assert (
        subtitle_cmd.run(_make_subtitle_args(srt, out, metadata_file=str(tmp_path / "missing.info.json")), cfg)
        == EXIT.FILE_NOT_FOUND
    )


def test_process_do_dub_forces_display_split_false_and_autodetects_info_json(tmp_path, monkeypatch):
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"fake-video")
    info_json = tmp_path / "demo.info.json"
    info_json.write_text('{"title": "Demo"}', encoding="utf-8")

    captured: dict = {}

    def fake_transcribe(tr_args, cfg):
        captured["tr_args"] = tr_args
        Path(tr_args.output).write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
        return EXIT.SUCCESS

    def fake_subtitle(sub_args, sub_cfg):
        captured["sub_args"] = sub_args
        captured["sub_cfg"] = sub_cfg
        Path(sub_args.output).write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8")
        return EXIT.SUCCESS

    def fake_dub(dub_args, cfg):
        captured["dub_args"] = dub_args
        return EXIT.SUCCESS

    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda cfg, no_synthesize=False: True)
    monkeypatch.setattr("videocaptioner.cli.validators.validate_dubbing", lambda cfg, **kw: True)
    monkeypatch.setattr("videocaptioner.cli.commands.transcribe.run", fake_transcribe)
    monkeypatch.setattr("videocaptioner.cli.commands.subtitle.run", fake_subtitle)
    monkeypatch.setattr("videocaptioner.cli.commands.dub.run", fake_dub)

    args = Namespace(
        input=str(video),
        output=str(tmp_path),
        verbose=False,
        quiet=True,
        config=None,
        optimize=False,
        no_optimize=False,
        no_translate=False,
        no_split=False,
        no_synthesize=True,
        dub=True,
        dub_only=True,
        display_split=True,
        display_max_cjk=15,
        legacy_split=False,
        asr=None,
        language=None,
        whisper_api_key=None,
        whisper_api_base=None,
        api_key="test-key",
        api_base="http://127.0.0.1:9999/v1",
        model="test-model",
        translator="llm",
        target_language="zh-Hans",
        reflect=False,
        glossary=str(tmp_path / "g.csv"),
        metadata_file=None,
        context_file=str(tmp_path / "c.json"),
        no_auto_glossary=True,
        chapter_minutes=20,
        no_echo_anchoring=True,
        no_targeted_repair=True,
        max_repair_ratio=0.04,
        prompt=None,
        prompt_file=None,
        thread_num=None,
        batch_size=None,
        layout="target-only",
        subtitle_mode=None,
        quality=None,
        dub_preset=None,
        dub_provider=None,
        tts_api_key=None,
        tts_api_base=None,
        tts_model=None,
        voice=None,
        style_prompt=None,
        tts_workers=None,
        timing=None,
        audio_mode=None,
        speaker_voice=[],
        speaker_style=[],
        speaker_clone=[],
        clone_audio=None,
        clone_text=None,
        fit_mode=None,
        max_speed=None,
        rewrite_too_long=False,
        mix_original_audio=False,
    )
    cfg = _make_llm_config(subtitle={"display_split": True})

    ret = process_cmd.run(args, cfg)

    assert ret == EXIT.SUCCESS
    assert captured["tr_args"].word_timestamps is True
    assert captured["sub_args"].display_split is False
    assert captured["sub_cfg"]["subtitle"]["display_split"] is False
    assert captured["sub_args"].metadata_file == str(info_json)
    assert captured["sub_cfg"]["translate"]["metadata_file"] == str(info_json)
    assert captured["sub_args"].glossary == str(tmp_path / "g.csv")
    assert captured["sub_args"].context_file == str(tmp_path / "c.json")
    assert captured["sub_args"].no_auto_glossary is True
    assert captured["sub_args"].chapter_minutes == 20
    assert captured["sub_args"].no_echo_anchoring is True
    assert captured["sub_args"].no_targeted_repair is True
    assert captured["sub_args"].max_repair_ratio == 0.04
    assert captured["sub_args"].display_max_cjk == 15


def test_process_without_dub_keeps_display_split_enabled(tmp_path, monkeypatch):
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"fake-video")
    captured: dict = {}

    def fake_transcribe(tr_args, cfg):
        Path(tr_args.output).write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
        return EXIT.SUCCESS

    def fake_subtitle(sub_args, sub_cfg):
        captured["sub_args"] = sub_args
        captured["sub_cfg"] = sub_cfg
        Path(sub_args.output).write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8")
        return EXIT.SUCCESS

    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda cfg, no_synthesize=False: True)
    monkeypatch.setattr("videocaptioner.cli.commands.transcribe.run", fake_transcribe)
    monkeypatch.setattr("videocaptioner.cli.commands.subtitle.run", fake_subtitle)

    args = Namespace(
        input=str(video),
        output=str(tmp_path),
        verbose=False,
        quiet=True,
        config=None,
        optimize=False,
        no_optimize=False,
        no_translate=False,
        no_split=False,
        no_synthesize=True,
        dub=False,
        dub_only=False,
        display_split=True,
        translator="llm",
        target_language="zh-Hans",
    )
    cfg = _make_llm_config(subtitle={"display_split": True})

    ret = process_cmd.run(args, cfg)

    assert ret == EXIT.SUCCESS
    assert captured["sub_args"].display_split is True
    assert captured["sub_cfg"]["subtitle"]["display_split"] is True


def test_sync_subtitle_to_dubbing_plan_prefers_post_wordboundary_srt_for_monolingual(tmp_path):
    sub_srt = tmp_path / "demo_processed.srt"
    sub_srt.write_text(
        "1\n00:00:00,000 --> 00:00:04,000\n这是一句完整的长中文字幕，应该在配音后按词边界切分成两条。\n",
        encoding="utf-8",
    )
    direct_srt = tmp_path / "demo_dubbed.srt"
    direct_srt.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\n这是一句完整的长中文字幕\n\n"
        "2\n00:00:02,000 --> 00:00:04,000\n应该在配音后按词边界切分成两条\n",
        encoding="utf-8",
    )
    dub_report = tmp_path / "demo_dubbed.dubbing.json"
    dub_report.write_text(
        json.dumps(
            {
                "display_cue_count": 2,
                "segments": [{"dubbed_start_ms": 0, "dubbed_end_ms": 4000}],
            }
        ),
        encoding="utf-8",
    )

    synced = process_cmd._sync_subtitle_to_dubbing_plan(
        str(sub_srt),
        dub_report,
        tmp_path / "demo_dub_synced.srt",
        build_config(),
        Namespace(),
    )
    assert synced == str(direct_srt)


def test_process_word_timestamps_gated_on_subtitle_step(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake-video")

    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda cfg, no_synthesize=False: True)
    monkeypatch.setattr("videocaptioner.cli.validators.validate_dubbing", lambda cfg, **kw: True)

    def _run_case(*, optimize: bool = False, target_language: str | None = None):
        seen: dict = {"subtitle_called": False}

        def fake_transcribe(tr_args, cfg):
            seen["word_timestamps"] = tr_args.word_timestamps
            Path(tr_args.output).write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
            return EXIT.SUCCESS

        def fake_subtitle(sub_args, sub_cfg):
            seen["subtitle_called"] = True
            Path(sub_args.output).write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8")
            return EXIT.SUCCESS

        monkeypatch.setattr("videocaptioner.cli.commands.transcribe.run", fake_transcribe)
        monkeypatch.setattr("videocaptioner.cli.commands.subtitle.run", fake_subtitle)

        args = Namespace(
            input=str(video),
            output=str(tmp_path),
            verbose=False,
            quiet=True,
            config=None,
            optimize=optimize,
            no_optimize=False,
            no_translate=False,
            no_split=False,
            no_synthesize=True,
            dub=False,
            dub_only=False,
            translator=None,
            target_language=target_language,
        )
        ret = process_cmd.run(args, build_config())
        assert ret == EXIT.SUCCESS
        return seen

    # Default V1.3 process (optimize=False, translate=False): Step 2 skipped -> word_timestamps MUST be False
    default_res = _run_case(optimize=False, target_language=None)
    assert default_res["subtitle_called"] is False
    assert default_res["word_timestamps"] is False

    # Translation enabled (--to zh-Hans): Step 2 runs -> word_timestamps MUST be True
    translate_res = _run_case(optimize=False, target_language="zh-Hans")
    assert translate_res["subtitle_called"] is True
    assert translate_res["word_timestamps"] is True

    # Optimize enabled (--optimize): Step 2 runs -> word_timestamps MUST be True
    optimize_res = _run_case(optimize=True, target_language=None)
    assert optimize_res["subtitle_called"] is True
    assert optimize_res["word_timestamps"] is True


def test_process_subtitle_only_delivers_explicit_output_when_step2_skipped(tmp_path, monkeypatch):
    audio = tmp_path / "fixture.wav"
    audio.write_bytes(b"fake-wav")
    explicit_out = tmp_path / "processed.srt"
    observed: dict = {}

    def fake_transcribe(tr_args, cfg):
        observed["word_timestamps"] = tr_args.word_timestamps
        observed["output"] = tr_args.output
        Path(tr_args.output).write_text("1\n00:00:00,000 --> 00:00:01,400\nComplete sentence.\n", encoding="utf-8")
        return EXIT.SUCCESS

    mock_subtitle = MagicMock()
    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda cfg, no_synthesize=False: True)
    monkeypatch.setattr("videocaptioner.cli.commands.transcribe.run", fake_transcribe)
    monkeypatch.setattr("videocaptioner.cli.commands.subtitle.run", mock_subtitle)

    args = Namespace(
        input=str(audio),
        output=str(explicit_out),
        verbose=False,
        quiet=True,
        config=None,
        optimize=False,
        no_optimize=True,
        no_translate=False,
        no_split=False,
        no_synthesize=True,
        dub=False,
        dub_only=False,
        translator=None,
        target_language=None,
    )
    ret = process_cmd.run(args, build_config())

    assert ret == EXIT.SUCCESS
    assert observed["word_timestamps"] is False
    assert observed["output"] == str(explicit_out)
    assert explicit_out.exists()
    assert "Complete sentence." in explicit_out.read_text(encoding="utf-8")
    mock_subtitle.assert_not_called()


def test_process_subtitle_only_delivers_explicit_output_when_step2_runs(tmp_path, monkeypatch):
    audio = tmp_path / "fixture.wav"
    audio.write_bytes(b"fake-wav")
    explicit_out = tmp_path / "fixture.srt"  # deliberately matches default Step 1 name
    captured: dict = {}

    def fake_transcribe(tr_args, cfg):
        captured["tr_output"] = tr_args.output
        captured["word_timestamps"] = tr_args.word_timestamps
        Path(tr_args.output).write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
        return EXIT.SUCCESS

    def fake_subtitle(sub_args, sub_cfg):
        captured["sub_input"] = sub_args.input
        captured["sub_output"] = sub_args.output
        Path(sub_args.output).write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8")
        return EXIT.SUCCESS

    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda cfg, no_synthesize=False: True)
    monkeypatch.setattr("videocaptioner.cli.commands.transcribe.run", fake_transcribe)
    monkeypatch.setattr("videocaptioner.cli.commands.subtitle.run", fake_subtitle)

    args = Namespace(
        input=str(audio),
        output=str(explicit_out),
        verbose=False,
        quiet=True,
        config=None,
        optimize=False,
        no_optimize=False,
        no_translate=False,
        no_split=False,
        no_synthesize=True,
        dub=False,
        dub_only=False,
        translator="llm",
        target_language="zh-Hans",
    )
    ret = process_cmd.run(args, _make_llm_config())

    assert ret == EXIT.SUCCESS
    assert captured["word_timestamps"] is True
    assert captured["tr_output"] != str(explicit_out)
    assert captured["sub_input"] == captured["tr_output"]
    assert captured["sub_output"] == str(explicit_out)
    assert explicit_out.exists()
    assert "你好" in explicit_out.read_text(encoding="utf-8")


def test_process_refuses_to_overwrite_input_file(tmp_path, monkeypatch):
    audio = tmp_path / "fixture.wav"
    audio.write_bytes(b"original-audio-bytes")
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"original-video-bytes")

    mock_transcribe = MagicMock()
    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda cfg, no_synthesize=False: True)
    monkeypatch.setattr("videocaptioner.cli.commands.transcribe.run", mock_transcribe)

    # Subtitle-only mode pointing -o at the input audio file
    audio_args = Namespace(
        input=str(audio),
        output=str(audio),
        verbose=False,
        quiet=True,
        config=None,
        optimize=False,
        no_optimize=True,
        no_translate=False,
        no_split=False,
        no_synthesize=True,
        dub=False,
        dub_only=False,
        translator=None,
        target_language=None,
    )
    assert process_cmd.run(audio_args, build_config()) == EXIT.USAGE_ERROR
    assert audio.read_bytes() == b"original-audio-bytes"

    # Full synthesis mode pointing -o at the input video file
    video_args = Namespace(
        input=str(video),
        output=str(video),
        verbose=False,
        quiet=True,
        config=None,
        optimize=False,
        no_optimize=True,
        no_translate=False,
        no_split=False,
        no_synthesize=False,
        dub=False,
        dub_only=False,
        translator=None,
        target_language=None,
    )
    assert process_cmd.run(video_args, build_config()) == EXIT.USAGE_ERROR
    assert video.read_bytes() == b"original-video-bytes"
    mock_transcribe.assert_not_called()


def test_process_subtitle_only_rejects_invalid_output_extension(tmp_path, monkeypatch):
    audio = tmp_path / "fixture.wav"
    audio.write_bytes(b"fake-wav")
    mock_transcribe = MagicMock()
    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda cfg, no_synthesize=False: True)
    monkeypatch.setattr("videocaptioner.cli.commands.transcribe.run", mock_transcribe)

    args = Namespace(
        input=str(audio),
        output=str(tmp_path / "bad.mp4"),
        verbose=False,
        quiet=True,
        config=None,
        optimize=False,
        no_optimize=True,
        no_translate=False,
        no_split=False,
        no_synthesize=True,
        dub=False,
        dub_only=False,
        translator=None,
        target_language=None,
    )
    assert process_cmd.run(args, build_config()) == EXIT.USAGE_ERROR
    mock_transcribe.assert_not_called()
