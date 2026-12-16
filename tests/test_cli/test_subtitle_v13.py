"""Offline unit tests for V1.3 subtitle & process CLI orchestration."""

import json
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from videocaptioner.cli import exit_codes as EXIT
from videocaptioner.cli.commands import process
from videocaptioner.cli.commands import process as process_cmd
from videocaptioner.cli.commands import subtitle as subtitle_cmd
from videocaptioner.cli.config import build_config
from videocaptioner.cli.main import build_parser, main
from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.sidecar import find_cover_file, preserve_sidecars
from videocaptioner.core.translate.glossary import VideoContextBundle


@pytest.mark.parametrize("name,expected", [
    ("talk.v1.srt", "talk.v1.info.json"),
    ("talk.v1_asr.srt", "talk.v1.info.json"),
    ("talk.v1_processed.srt", "talk.v1.info.json"),
    ("talk.v1.en-orig.vtt", "talk.v1.info.json"),
    ("talk.v1.srt", None),
])
def test_subtitle_metadata_discovery_preserves_multi_dot_stems(tmp_path, name, expected):
    (tmp_path / "talk.info.json").write_text("{}", encoding="utf-8")
    if expected:
        (tmp_path / expected).write_text("{}", encoding="utf-8")
    found = subtitle_cmd._find_auto_metadata_file(tmp_path / name)
    assert found == (tmp_path / expected if expected else None)


def test_subtitle_metadata_discovery_prefers_exact_stem_and_ignores_directories(tmp_path):
    (tmp_path / "talk.info.json").write_text("{}", encoding="utf-8")
    exact = tmp_path / "talk_asr.info.json"
    exact.write_text("{}", encoding="utf-8")
    assert subtitle_cmd._find_auto_metadata_file(tmp_path / "talk_asr.srt") == exact
    exact.unlink()
    exact.mkdir()
    assert subtitle_cmd._find_auto_metadata_file(tmp_path / "talk_asr.srt") == tmp_path / "talk.info.json"


@pytest.mark.parametrize("output_kind", ["directory", "explicit_video", "subtitle", "default"])
def test_process_sidecars_reach_subtitle_context_and_publish(tmp_path, monkeypatch, capsys, output_kind):
    source_dir = tmp_path / "downloads"
    source_dir.mkdir()
    video = source_dir / "talk.v1.mp4"
    video.write_bytes(b"offline-video")
    metadata = video.with_suffix(".info.json")
    metadata.write_text(json.dumps({"title": "Source title", "uploader": "Source author",
                                   "webpage_url": "https://example.invalid/watch?v=1",
                                   "description": "00:00 Introduction", "duration": 1}), encoding="utf-8")
    video.with_suffix(".jpg").write_bytes(b"source-cover")
    output_dir = tmp_path / "out.v2"
    output_dir.mkdir()
    argv = ["process", str(video), "--no-optimize", "--no-split", "--translator", "llm", "-q"]
    expected = output_dir / "talk.v1_captioned.mp4"
    if output_kind == "directory":
        argv += ["-o", str(output_dir) + "/"]
    elif output_kind == "explicit_video":
        expected = output_dir / "renamed.mp4"
        argv += ["-o", str(expected)]
    elif output_kind == "subtitle":
        expected = output_dir / "renamed.srt"
        argv += ["--no-synthesize", "-o", str(expected)]
    else:
        expected = video.with_name("talk.v1_captioned.mp4")

    def transcribe(args, config):
        _make_word_srt(Path(args.output))
        return EXIT.SUCCESS

    def synthesize(args, config):
        Path(args.output).write_bytes(b"captioned-video")
        return EXIT.SUCCESS

    scan = MagicMock(return_value=VideoContextBundle())
    translator = MagicMock()
    translator.translate_subtitle.return_value = _fake_translated_asr()
    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda *a, **kw: True)
    monkeypatch.setattr("videocaptioner.cli.commands.transcribe.run", transcribe)
    monkeypatch.setattr("videocaptioner.cli.commands.synthesize.run", synthesize)
    monkeypatch.setattr("videocaptioner.core.translate.glossary.scan_video_context", scan)
    monkeypatch.setattr("videocaptioner.core.translate.factory.TranslatorFactory.create_translator",
                        MagicMock(return_value=translator))
    assert process_cmd.run(build_parser().parse_args(argv), _make_llm_config()) == EXIT.SUCCESS
    assert scan.call_args.kwargs["metadata"].title == "Source title"
    assert scan.call_args.kwargs["metadata"].chapters == [(0, 1000, "Introduction")]
    assert expected.is_file()
    assert expected.with_suffix(".info.json").read_bytes() == metadata.read_bytes()
    assert expected.with_suffix(".jpg").read_bytes() == b"source-cover"
    assert video.read_bytes() == b"offline-video"
    if output_kind != "subtitle":
        capsys.readouterr()
        assert main(["publish", "init", str(expected)]) == EXIT.SUCCESS
        result = json.loads(capsys.readouterr().out)
        plan_file = Path(result["plan_path"])
        plan = json.loads(plan_file.read_text(encoding="utf-8"))
        assert plan["title"] == "Source title"
        assert plan["copyright"] == 2
        assert (plan_file.parent / plan["cover"]).resolve() == expected.with_suffix(".jpg")


@pytest.mark.parametrize("asset", ["metadata", "cover"])
def test_process_rejects_overwriting_source_sidecars(tmp_path, monkeypatch, asset):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    protected = video.with_suffix(".info.json" if asset == "metadata" else ".jpg")
    protected.write_bytes(b"{}" if asset == "metadata" else b"cover")
    before = protected.read_bytes()
    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda *a, **kw: True)
    args = Namespace(input=str(video), output=str(protected), no_synthesize=True, quiet=True)
    assert process_cmd.run(args, _make_llm_config()) == EXIT.USAGE_ERROR
    assert protected.read_bytes() == before


@pytest.mark.parametrize("existing", [False, True])
def test_process_sidecar_copy_is_optional_and_does_not_overwrite(tmp_path, monkeypatch, capsys, existing):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    video.with_suffix(".info.json").write_text('{"title":"Source"}', encoding="utf-8")
    output_file = tmp_path / "out" / "result.srt"
    output_file.parent.mkdir()
    output_metadata = output_file.with_suffix(".info.json")
    if existing:
        output_metadata.write_text('{"title":"Human edit"}', encoding="utf-8")

    def transcribe(args, config):
        _make_word_srt(Path(args.output))
        return EXIT.SUCCESS

    def fail_copy(original, target):
        target.write(b"partial")
        raise OSError("Offline disk full")

    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda *a, **kw: True)
    monkeypatch.setattr("videocaptioner.cli.commands.transcribe.run", transcribe)
    monkeypatch.setattr("videocaptioner.core.sidecar.shutil.copyfileobj", fail_copy)
    args = Namespace(input=str(video), output=str(output_file), quiet=True, no_synthesize=True,
                     no_optimize=True, no_translate=True, no_split=True)
    assert process_cmd.run(args, _make_llm_config()) == EXIT.SUCCESS
    assert output_file.is_file()
    if existing:
        assert json.loads(output_metadata.read_text(encoding="utf-8"))["title"] == "Human edit"
    else:
        assert not output_metadata.exists()
        assert "sidecars could not be preserved" in capsys.readouterr().err


@pytest.mark.parametrize("extension", [".png", ".webp"])
def test_process_preserves_custom_cover_across_extensions(tmp_path, monkeypatch, capsys, extension):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    video.with_suffix(".jpg").write_bytes(b"source-cover")
    final = tmp_path / "final.mp4"
    custom_cover = final.with_suffix(extension)
    custom_cover.write_bytes(b"human-edited-cover")

    def transcribe(args, config):
        _make_word_srt(Path(args.output))
        return EXIT.SUCCESS

    def synthesize(args, config):
        Path(args.output).write_bytes(b"captioned-video")
        return EXIT.SUCCESS

    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda *a, **kw: True)
    monkeypatch.setattr("videocaptioner.cli.commands.transcribe.run", transcribe)
    monkeypatch.setattr("videocaptioner.cli.commands.synthesize.run", synthesize)
    args = Namespace(input=str(video), output=str(final), quiet=True, no_optimize=True,
                     no_translate=True, no_split=True)
    assert process_cmd.run(args, _make_llm_config()) == EXIT.SUCCESS
    assert custom_cover.read_bytes() == b"human-edited-cover"
    assert not final.with_suffix(".jpg").exists()
    capsys.readouterr()
    assert main(["publish", "init", str(final)]) == EXIT.SUCCESS
    result = json.loads(capsys.readouterr().out)
    plan_file = Path(result["plan_path"])
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    assert (plan_file.parent / plan["cover"]).resolve() == custom_cover


@pytest.mark.parametrize("cleanup", ["normal", "missing", "denied"])
@pytest.mark.parametrize("cover_fails", [False, True])
def test_preserve_sidecars_attempts_cover_and_retains_first_error(tmp_path, monkeypatch, cleanup, cover_fails):
    metadata = tmp_path / "source.info.json"
    metadata.write_bytes(b"metadata")
    cover = tmp_path / "source.jpg"
    cover.write_bytes(b"cover")
    final = tmp_path / "final.mp4"
    metadata_error = OSError("Metadata copy failed")
    cover_error = OSError("Cover copy failed")
    attempted_sources = set()

    def copy(original, target):
        attempted_sources.add(Path(original.name))
        if str(original.name).endswith(".info.json"):
            target.write(b"partial metadata")
            raise metadata_error
        if cover_fails:
            target.write(b"partial cover")
            raise cover_error
        target.write(original.read())

    unlink = Path.unlink

    def cleanup_file(path, missing_ok=False):
        if path == final.with_suffix(".info.json"):
            if cleanup == "denied":
                raise OSError("Cleanup denied")
            if cleanup == "missing":
                unlink(path, missing_ok=True)
        return unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr("videocaptioner.core.sidecar.shutil.copyfileobj", copy)
    monkeypatch.setattr(Path, "unlink", cleanup_file)
    with pytest.raises(OSError) as exc:
        preserve_sidecars(final, metadata, cover)
    assert exc.value is metadata_error
    assert cover in attempted_sources
    if cover_fails:
        assert not final.with_suffix(".jpg").exists()
    else:
        assert final.with_suffix(".jpg").read_bytes() == b"cover"
    assert final.with_suffix(".info.json").exists() is (cleanup == "denied")


def test_process_missing_explicit_metadata_fails_before_transcription(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    transcribe = MagicMock()
    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda *a, **kw: True)
    monkeypatch.setattr("videocaptioner.cli.commands.transcribe.run", transcribe)
    args = Namespace(input=str(video), quiet=True, no_synthesize=True, metadata_file=str(tmp_path / "missing.json"))
    assert process_cmd.run(args, _make_llm_config()) == EXIT.FILE_NOT_FOUND
    transcribe.assert_not_called()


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
        "sentence_first": False,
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


def test_subtitle_v131_default_quality_first_orchestration(tmp_path, monkeypatch):
    """V1.3.1 default: SubtitleSplitter(26/20) -> soft context scan -> SubtitleOptimizer -> Translate."""
    srt = tmp_path / "talk.srt"
    out = tmp_path / "talk_zh.srt"
    _make_word_srt(srt)

    call_order: list[str] = []
    split_asr = ASRData([ASRDataSeg(text="Hello world.", start_time=0, end_time=900)])
    optimized_asr = ASRData([ASRDataSeg(text="Hello, world.", start_time=0, end_time=900)])

    mock_group = MagicMock()
    mock_display_split = MagicMock(side_effect=lambda data, **kw: data)

    mock_splitter_inst = MagicMock()

    def _do_split(data):
        call_order.append("split")
        return split_asr

    mock_splitter_inst.split_subtitle.side_effect = _do_split
    mock_splitter_cls = MagicMock(return_value=mock_splitter_inst)

    fake_bundle = MagicMock(name="context_bundle")

    def _do_scan(*args, **kwargs):
        call_order.append("scan")
        return fake_bundle

    mock_scan = MagicMock(side_effect=_do_scan)
    mock_build_ref = MagicMock(return_value="Video topic: Demo\nReference terms:\n- Wayfinder")

    mock_optimizer_inst = MagicMock()

    def _do_optimize(data):
        call_order.append("optimize")
        return optimized_asr

    mock_optimizer_inst.optimize_subtitle.side_effect = _do_optimize
    mock_optimizer_cls = MagicMock(return_value=mock_optimizer_inst)

    mock_translator = MagicMock()
    seen_source_before_translate: list[str] = []

    def _do_translate(data):
        call_order.append("translate")
        seen_source_before_translate.extend(seg.text for seg in data.segments)
        return _fake_translated_asr(text="Hello, world.", translated="你好，世界。")

    mock_translator.translate_subtitle.side_effect = _do_translate
    mock_create_translator = MagicMock(return_value=mock_translator)

    monkeypatch.setattr("videocaptioner.core.split.sentence_grouper.group_words_to_sentences", mock_group)
    monkeypatch.setattr(
        "videocaptioner.core.split.sentence_grouper.split_translated_sentences_for_display",
        mock_display_split,
    )
    monkeypatch.setattr("videocaptioner.core.split.split.SubtitleSplitter", mock_splitter_cls)
    monkeypatch.setattr("videocaptioner.core.optimize.optimize.SubtitleOptimizer", mock_optimizer_cls)
    monkeypatch.setattr("videocaptioner.core.translate.glossary.scan_video_context", mock_scan)
    monkeypatch.setattr(
        "videocaptioner.core.translate.glossary.build_optimizer_reference_block",
        mock_build_ref,
    )
    monkeypatch.setattr(
        "videocaptioner.core.translate.factory.TranslatorFactory.create_translator",
        mock_create_translator,
    )

    ret = subtitle_cmd.run(
        _make_subtitle_args(srt, out, prompt="Keep casual tone."),
        _make_llm_config(),
    )

    assert ret == EXIT.SUCCESS
    assert out.exists()
    assert call_order == ["split", "scan", "optimize", "translate"]

    # Stage 1: SubtitleSplitter with 26/20 phrase budgets (not sentence_first)
    mock_group.assert_not_called()
    mock_splitter_cls.assert_called_once()
    assert mock_splitter_cls.call_args.kwargs["max_word_count_cjk"] == 26
    assert mock_splitter_cls.call_args.kwargs["max_word_count_english"] == 20

    # Stage 2: soft context scan runs before SubtitleOptimizer
    mock_scan.assert_called_once()
    assert mock_scan.call_args.kwargs["cache_output_path"] == out.with_suffix(".context.json")
    assert mock_scan.call_args.kwargs["chapter_minutes"] == 15

    # Stage 3: SubtitleOptimizer receives combined custom_prompt + soft reference block,
    # and does NOT strip punctuation before Stage 4 translation
    mock_build_ref.assert_called_once_with(fake_bundle)
    mock_optimizer_cls.assert_called_once()
    opt_prompt = mock_optimizer_cls.call_args.kwargs["custom_prompt"]
    assert "Keep casual tone." in opt_prompt
    assert "Reference terms:" in opt_prompt
    assert seen_source_before_translate == ["Hello, world."]

    # Stage 4: Translator receives echo/repair/context and NO speed_trim_* kwargs
    mock_create_translator.assert_called_once()
    t_kwargs = mock_create_translator.call_args.kwargs
    assert t_kwargs["echo_anchoring"] is True
    assert t_kwargs["enable_targeted_repair"] is True
    assert t_kwargs["context_bundle"] is fake_bundle
    assert t_kwargs["max_repair_ratio"] == 0.05
    assert t_kwargs["include_slot_durations"] is True
    assert "speed_trim_threshold" not in t_kwargs
    assert "speed_trim_min_slot_ms" not in t_kwargs

    # Stage 5: display split off by default; visual .srt strips trailing period
    mock_display_split.assert_not_called()
    srt_text = out.read_text(encoding="utf-8")
    assert "你好，世界" in srt_text
    assert "你好，世界。" not in srt_text


@pytest.mark.parametrize("enabled", [True, False])
def test_subtitle_pacing_config_is_forwarded(tmp_path, monkeypatch, enabled):
    srt = tmp_path / "talk.srt"
    _make_word_srt(srt)
    translator = MagicMock()
    translator.translate_subtitle.return_value = _fake_translated_asr()
    create = MagicMock(return_value=translator)
    monkeypatch.setattr("videocaptioner.core.translate.factory.TranslatorFactory.create_translator", create)
    result = subtitle_cmd.run(
        _make_subtitle_args(srt, tmp_path / "out.srt", no_optimize=True, no_split=True, no_auto_glossary=True),
        _make_llm_config(translate={"service": "llm", "pacing_hint": enabled}),
    )
    assert result == EXIT.SUCCESS
    assert create.call_args.kwargs["include_slot_durations"] is enabled


def test_subtitle_opt_in_sentence_first_uses_sentence_grouper(tmp_path, monkeypatch):
    srt = tmp_path / "talk.srt"
    out = tmp_path / "talk_zh.srt"
    _make_word_srt(srt)

    grouped_asr = ASRData([ASRDataSeg(text="Hello world.", start_time=0, end_time=900)])
    mock_group = MagicMock(return_value=grouped_asr)
    mock_splitter_cls = MagicMock()
    mock_translator = MagicMock()
    mock_translator.translate_subtitle.return_value = _fake_translated_asr()

    monkeypatch.setattr("videocaptioner.core.split.sentence_grouper.group_words_to_sentences", mock_group)
    monkeypatch.setattr("videocaptioner.core.split.split.SubtitleSplitter", mock_splitter_cls)
    monkeypatch.setattr("videocaptioner.core.translate.glossary.scan_video_context", MagicMock(return_value=None))
    monkeypatch.setattr(
        "videocaptioner.core.translate.factory.TranslatorFactory.create_translator",
        MagicMock(return_value=mock_translator),
    )

    ret = subtitle_cmd.run(
        _make_subtitle_args(srt, out, sentence_first=True, no_optimize=True),
        _make_llm_config(),
    )

    assert ret == EXIT.SUCCESS
    mock_group.assert_called_once()
    assert mock_group.call_args.kwargs["max_words_en"] == 28
    assert mock_group.call_args.kwargs["max_chars_cjk"] == 42
    assert mock_group.call_args.kwargs["max_duration_ms"] == 10000
    assert mock_group.call_args.kwargs["llm_model"] == "test-model"
    mock_splitter_cls.assert_not_called()


def test_subtitle_json_preserves_spoken_punctuation_while_srt_strips_it(tmp_path, monkeypatch):
    srt = tmp_path / "talk.srt"
    out_json = tmp_path / "talk_zh.json"
    out_srt = tmp_path / "talk_zh.srt"
    _make_word_srt(srt)

    def _run_to(target_out: Path) -> int:
        mock_splitter_inst = MagicMock()
        mock_splitter_inst.split_subtitle.side_effect = lambda data: ASRData(
            [ASRDataSeg(text="This feels wrong.", start_time=0, end_time=1000)]
        )
        mock_translator = MagicMock()
        mock_translator.translate_subtitle.return_value = ASRData(
            [
                ASRDataSeg(
                    text="This feels wrong.",
                    start_time=0,
                    end_time=1000,
                    translated_text="这感觉不太对。",
                )
            ]
        )
        monkeypatch.setattr(
            "videocaptioner.core.split.split.SubtitleSplitter",
            MagicMock(return_value=mock_splitter_inst),
        )
        monkeypatch.setattr(
            "videocaptioner.core.translate.glossary.scan_video_context",
            MagicMock(return_value=None),
        )
        monkeypatch.setattr(
            "videocaptioner.core.translate.factory.TranslatorFactory.create_translator",
            MagicMock(return_value=mock_translator),
        )
        return subtitle_cmd.run(
            _make_subtitle_args(srt, target_out, no_optimize=True),
            _make_llm_config(),
        )

    assert _run_to(out_json) == EXIT.SUCCESS
    json_payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert json_payload["1"]["original_subtitle"] == "This feels wrong."
    assert json_payload["1"]["translated_subtitle"] == "这感觉不太对。"

    assert _run_to(out_srt) == EXIT.SUCCESS
    srt_text = out_srt.read_text(encoding="utf-8")
    assert "这感觉不太对" in srt_text
    assert "这感觉不太对。" not in srt_text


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
        "videocaptioner.core.split.split.SubtitleSplitter",
        MagicMock(return_value=MagicMock(split_subtitle=MagicMock(side_effect=lambda data: data))),
    )
    monkeypatch.setattr("videocaptioner.core.translate.glossary.load_glossary_file", mock_load_glossary)
    monkeypatch.setattr("videocaptioner.core.translate.glossary.load_context_file", mock_load_context)
    monkeypatch.setattr("videocaptioner.core.translate.glossary.scan_video_context", mock_scan)
    monkeypatch.setattr(
        "videocaptioner.core.translate.factory.TranslatorFactory.create_translator",
        mock_create_translator,
    )

    ret = subtitle_cmd.run(
        _make_subtitle_args(srt, out, context_file=str(ctx_file), glossary=str(glossary_file), no_optimize=True),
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
        "videocaptioner.core.split.split.SubtitleSplitter",
        MagicMock(return_value=MagicMock(split_subtitle=MagicMock(side_effect=lambda data: data))),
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
        _make_subtitle_args(srt, out, glossary=str(glossary_file), no_auto_glossary=True, no_optimize=True),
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

    monkeypatch.setattr("videocaptioner.core.translate.glossary.load_metadata_file", mock_load_meta)
    monkeypatch.setattr("videocaptioner.core.translate.glossary.scan_video_context", mock_scan)
    monkeypatch.setattr(
        "videocaptioner.core.translate.factory.TranslatorFactory.create_translator",
        MagicMock(return_value=mock_translator),
    )

    ret = subtitle_cmd.run(_make_subtitle_args(vtt, out, no_optimize=True), _make_llm_config())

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
        "videocaptioner.core.split.split.SubtitleSplitter",
        MagicMock(return_value=MagicMock(split_subtitle=MagicMock(side_effect=lambda data: data))),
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
        _make_subtitle_args(srt, out, display_split=True, display_max_cjk=15, no_optimize=True),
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
        _make_subtitle_args(srt, out, sentence_first=True, legacy_split=True, no_optimize=True),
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
        Path(sub_args.output).write_text(
            json.dumps(
                {
                    "1": {
                        "start_time": 0,
                        "end_time": 1000,
                        "original_subtitle": "Hello world.",
                        "translated_subtitle": "你好世界。",
                    }
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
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
    assert captured["sub_args"].format == "json"
    assert captured["sub_cfg"]["output"]["format"] == "json"
    assert captured["sub_args"].output.endswith("demo_processed.json")
    assert captured["dub_args"].subtitle == captured["sub_args"].output
    assert captured["dub_args"].text_track == "target"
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
        Path(sub_args.output).write_text(
            json.dumps(
                {
                    "1": {
                        "start_time": 0,
                        "end_time": 1000,
                        "original_subtitle": "Hello world.",
                        "translated_subtitle": "你好世界。",
                    }
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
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


def test_sync_subtitle_to_dubbing_plan_handles_json_monolingual_and_bilingual(tmp_path):
    sub_json = tmp_path / "demo_processed.json"
    sub_json.write_text(
        json.dumps(
            {
                "1": {
                    "start_time": 0,
                    "end_time": 4000,
                    "original_subtitle": "This feels wrong.",
                    "translated_subtitle": "这感觉不太对。",
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    direct_srt = tmp_path / "demo_dubbed.srt"
    direct_srt.write_text("1\n00:00:00,100 --> 00:00:03,800\n这感觉不太对\n", encoding="utf-8")
    dub_report = tmp_path / "demo_dubbed.dubbing.json"
    dub_report.write_text(
        json.dumps(
            {
                "display_cue_count": 1,
                "segments": [{"dubbed_start_ms": 100, "dubbed_end_ms": 3800}],
            }
        ),
        encoding="utf-8",
    )

    # Monolingual target-only layout prefers DubbingPipeline's post-WordBoundary SRT
    mono_synced = process_cmd._sync_subtitle_to_dubbing_plan(
        str(sub_json),
        dub_report,
        tmp_path / "demo_dub_synced_mono.srt",
        build_config(),
        Namespace(layout="target-only"),
    )
    assert mono_synced == str(direct_srt)

    # The rendering boundary retains explicit source/target identity in JSON.
    bi_out = tmp_path / "demo_dub_synced_bi.srt"
    bi_synced = process_cmd._sync_subtitle_to_dubbing_plan(
        str(sub_json),
        dub_report,
        bi_out,
        build_config(),
        Namespace(layout="target-above"),
    )
    assert bi_synced == str(bi_out.with_suffix(".json"))
    cue = json.loads(Path(bi_synced).read_text(encoding="utf-8"))["1"]
    assert cue["start_time"] == 0
    assert cue["end_time"] == 4000
    assert cue["translated_subtitle"] == "这感觉不太对"
    assert cue["original_subtitle"] == "This feels wrong."


def test_process_word_timestamps_gated_on_subtitle_step(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake-video")

    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda cfg, no_synthesize=False: True)
    monkeypatch.setattr("videocaptioner.cli.validators.validate_dubbing", lambda cfg, **kw: True)

    def _run_case(
        *,
        optimize: bool = False,
        no_optimize: bool = False,
        target_language: str | None = None,
    ):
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
            no_optimize=no_optimize,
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

    # Step 2 skipped (--no-optimize, no translate): word_timestamps MUST be False
    skipped_res = _run_case(no_optimize=True, target_language=None)
    assert skipped_res["subtitle_called"] is False
    assert skipped_res["word_timestamps"] is False

    # Default V1.3.1 process (optimize=True by default): Step 2 runs -> word_timestamps MUST be True
    default_res = _run_case(optimize=False, no_optimize=False, target_language=None)
    assert default_res["subtitle_called"] is True
    assert default_res["word_timestamps"] is True

    # Translation enabled (--no-optimize --to zh-Hans): Step 2 runs -> word_timestamps MUST be True
    translate_res = _run_case(no_optimize=True, target_language="zh-Hans")
    assert translate_res["subtitle_called"] is True
    assert translate_res["word_timestamps"] is True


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


@pytest.mark.parametrize("filename,processing,format_name,fallback", [
    ("clip.json", False, "json", 'clip_source.json'),
    ("clip_processed.json", True, "json", 'clip_localized.json'),
])
def test_asr_derived_outputs_protect_explicit_metadata(offline_process, filename, processing, format_name, fallback):
    video, calls = offline_process
    metadata = video.parent / filename
    metadata.write_text('{"title":"Protected metadata"}', encoding="utf-8")
    before = metadata.read_bytes()
    args = Namespace(input=str(video), quiet=True, no_optimize=not processing, no_translate=True,
                     no_synthesize=True,
                     metadata_file=str(metadata))
    result = process.run(args, {"subtitle": {"optimize": processing}, "output": {"format": format_name}})
    assert result == EXIT.SUCCESS
    assert metadata.read_bytes() == before
    assert Path(calls[-1].output).name == fallback
    assert (video.parent / fallback).is_file()


@pytest.mark.parametrize('filename', ['clip.caption-selection.json', 'clip_captioned.mp4'])
def test_asr_unavoidable_output_collision_is_rejected(offline_process, filename):
    video, calls = offline_process
    metadata = video.parent / filename
    metadata.write_text('{}', encoding='utf-8')
    args = Namespace(input=str(video), quiet=True, no_optimize=True, no_translate=True,
                     no_synthesize=filename != 'clip_captioned.mp4', metadata_file=str(metadata))
    assert process.run(args, {}) == EXIT.USAGE_ERROR
    assert metadata.read_bytes() == b'{}'
    assert calls == []


@pytest.mark.parametrize('filename,stage', [
    ('clip_processed.context.json', 'subtitle'),
    ('clip_dubbed.wav', 'dub'), ('clip_dubbed.mp4', 'dub'),
    ('clip_dubbed.dubbing.json', 'dub'),
    ('clip_dub_synced.srt', 'dub'), ('clip_dub_synced.json', 'dub'),
])
@pytest.mark.parametrize('asset', ['metadata', 'reviewed_subtitle'])
def test_process_protects_stage_outputs_before_transcribing(offline_process, monkeypatch, filename, stage, asset):
    from videocaptioner.core.caption_source import CaptionSource

    video, calls = offline_process
    protected = video.parent / filename
    protected.write_text('{}', encoding='utf-8')
    if asset == 'reviewed_subtitle':
        monkeypatch.setattr('videocaptioner.core.caption_source.select_caption_source',
                            lambda *a, **kw: CaptionSource('author', protected))
    args = Namespace(input=str(video), quiet=True, no_optimize=stage != 'subtitle',
                     no_translate=True, no_synthesize=False, dub=stage == 'dub',
                     metadata_file=str(protected) if asset == 'metadata' else None)
    assert process.run(args, {}) == EXIT.USAGE_ERROR
    assert protected.read_bytes() == b'{}'
    assert calls == []


@pytest.mark.parametrize('explicit', [False, True])
def test_process_clears_whitespace_metadata_for_real_subtitle(tmp_path, monkeypatch, mock_llm_client, explicit):
    video = tmp_path / 'clip.mp4'
    video.write_bytes(b'video')
    real_subtitle = subtitle_cmd.run
    captured = {}

    def transcribe(args, config):
        Path(args.output).write_text('1\n00:00:00,000 --> 00:00:01,000\nHello.\n', encoding='utf-8')
        return EXIT.SUCCESS

    def run_subtitle(args, config):
        captured.update(config['translate'])
        return real_subtitle(args, config)

    monkeypatch.setattr(subtitle_cmd, 'run', run_subtitle)
    monkeypatch.setattr('videocaptioner.cli.commands.transcribe.run', transcribe)
    monkeypatch.setattr('videocaptioner.cli.validators.validate_process', lambda *a, **kw: True)
    args = Namespace(input=str(video), quiet=True, no_translate=True, no_synthesize=True,
                     metadata_file='   ' if explicit else None)
    config = {'translate': {'metadata_file': '   '}, 'subtitle': {'split': False},
              'llm': {'api_key': 'offline-test-key', 'base_url': 'http://offline.invalid/v1', 'model': 'offline-model'}}
    assert process.run(args, config) == EXIT.SUCCESS
    assert captured['metadata_file'] == ''
    assert config['translate']['metadata_file'] == '   '


@pytest.mark.parametrize('explicit', [False, True])
@pytest.mark.parametrize('value', ['   ', '  ~/metadata.json  '])
def test_real_subtitle_normalizes_metadata_paths(tmp_path, monkeypatch, mock_llm_client, explicit, value):
    source = tmp_path / 'clip.srt'
    source.write_text('1\n00:00:00,000 --> 00:00:01,000\nHello.\n', encoding='utf-8')
    (tmp_path / 'metadata.json').write_text('{"title":"Source"}', encoding='utf-8')
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('USERPROFILE', str(tmp_path))
    args = _make_subtitle_args(source, tmp_path / 'output.srt', no_translate=True,
                               metadata_file=value if explicit else None)
    config = {'subtitle': {'split': False}, 'translate': {'metadata_file': '' if explicit else value},
              'llm': {'api_key': 'offline-test-key', 'base_url': 'http://offline.invalid/v1', 'model': 'offline-model'}}
    assert subtitle_cmd.run(args, config) == EXIT.SUCCESS
    assert (tmp_path / 'output.srt').is_file()


def test_process_unlistable_directory_preserves_metadata(offline_process, monkeypatch):
    video, _ = offline_process
    metadata = video.with_suffix('.info.json')
    metadata.write_text('{}', encoding='utf-8')

    def denied(path):
        raise PermissionError('Offline listing denied')

    monkeypatch.setattr(Path, 'iterdir', denied)
    final = video.parent / 'output.srt'
    args = Namespace(input=str(video), output=str(final), quiet=True, no_optimize=True,
                     no_translate=True, no_synthesize=True)
    assert process.run(args, {}) == EXIT.SUCCESS
    assert final.with_suffix('.info.json').read_bytes() == metadata.read_bytes()



@pytest.mark.parametrize("subtitle_only", [False, True])
@pytest.mark.parametrize("asset", ["metadata", "cover"])
def test_resolved_output_paths_protect_all_assets(offline_process, monkeypatch, subtitle_only, asset):
    video, calls = offline_process
    protected = video.with_suffix(".json" if asset == "metadata" else ".PNG")
    protected.write_bytes(b"protected")
    if subtitle_only:
        monkeypatch.setattr(process, "_resolve_explicit_subtitle_output", lambda out: protected)
    else:
        monkeypatch.setattr(process, "_resolve_final_output_path", lambda *a: str(protected))
    args = Namespace(input=str(video), output=str(video.parent / "safe.srt"), quiet=True,
                     no_optimize=True, no_translate=True, no_synthesize=subtitle_only,
                     metadata_file=str(protected) if asset == "metadata" else None)
    assert process.run(args, {}) == EXIT.USAGE_ERROR
    assert protected.read_bytes() == b"protected"
    assert not calls



def test_process_metadata_expands_home_and_trims_whitespace(offline_process, monkeypatch):
    video, _ = offline_process
    monkeypatch.setenv("USERPROFILE", str(video.parent))
    monkeypatch.setenv("HOME", str(video.parent))
    metadata = video.parent / "metadata.json"
    metadata.write_text('{"title":"Explicit"}', encoding="utf-8")
    args = Namespace(input=str(video), quiet=True, output=str(video.parent / "result.srt"),
                     metadata_file="  ~/metadata.json  ", no_optimize=True, no_translate=True, no_synthesize=True)
    assert process.run(args, {}) == EXIT.SUCCESS
    assert (video.parent / "result.info.json").read_bytes() == metadata.read_bytes()



@pytest.mark.parametrize("exists", [False, True])
def test_process_ignores_stale_config_metadata_when_subtitle_stage_is_disabled(offline_process, exists):
    video, _ = offline_process
    stale = video.parent / "unrelated.json"
    if exists:
        stale.write_text('{"title":"Unrelated video"}', encoding="utf-8")
    final = video.parent / "result.srt"
    args = Namespace(input=str(video), output=str(final), quiet=True, no_optimize=True,
                     no_translate=True, no_synthesize=True)
    assert process.run(args, {"translate": {"metadata_file": str(stale)}}) == EXIT.SUCCESS
    assert not final.with_suffix(".info.json").exists()



@pytest.mark.parametrize("dub_only", [False, True])
def test_process_new_dot_directory_and_dub_only_preserve_sidecars(offline_process, dub_only):
    video, _ = offline_process
    video.with_suffix(".info.json").write_text('{"title":"Source"}', encoding="utf-8")
    video.with_suffix(".jpg").write_bytes(b"cover")
    destination = video.parent / "new.v2"
    args = Namespace(input=str(video), output=str(destination) + "/", quiet=True, no_optimize=True,
                     no_translate=True, dub_only=dub_only)
    assert process.run(args, {}) == EXIT.SUCCESS
    final = destination / ("clip_dubbed.mp4" if dub_only else "clip_captioned.mp4")
    assert final.is_file()
    assert final.with_suffix(".info.json").read_bytes() == video.with_suffix(".info.json").read_bytes()
    assert final.with_suffix(".jpg").read_bytes() == b"cover"



@pytest.mark.parametrize("extension", [".PNG", ".JPG", ".WEBP"])
def test_preserve_sidecars_and_process_keep_custom_uppercase_cover(offline_process, case_sensitive_covers, extension):
    video, _ = offline_process
    source_cover = video.with_suffix(".jpg")
    source_cover.write_bytes(b"source-cover")
    final = video.parent / "final.mp4"
    custom = final.with_suffix(extension)
    custom.write_bytes(b"custom-cover")
    preserve_sidecars(final, None, source_cover)
    args = Namespace(input=str(video), output=str(final), quiet=True, no_optimize=True, no_translate=True)
    assert process.run(args, {}) == EXIT.SUCCESS
    assert custom.read_bytes() == b"custom-cover"
    assert find_cover_file(final).name == custom.name
    assert {p.name for p in video.parent.iterdir() if p.stem == "final"} == {"final.mp4", custom.name}
