import json
import shutil
import sys
from argparse import Namespace
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

from videocaptioner.cli import exit_codes as EXIT
from videocaptioner.cli.commands import download
from videocaptioner.cli.main import main
from videocaptioner.core.sidecar import find_cover_file


def _mock_ytdl(monkeypatch):
    monkeypatch.setattr(download.shutil, "which", lambda name: None)
    mock_ytdl = Mock()
    mock_instance = MagicMock()
    mock_instance.__enter__.return_value = mock_instance
    mock_ytdl.YoutubeDL.return_value = mock_instance
    monkeypatch.setitem(sys.modules, "yt_dlp", mock_ytdl)
    return mock_ytdl


@pytest.mark.parametrize("no_metadata,no_thumbnail", [(False, False), (True, False), (False, True), (True, True)])
def test_download_sidecar_options_survive_manual_retry(monkeypatch, tmp_path, no_metadata, no_thumbnail):
    mock = _mock_ytdl(monkeypatch)
    instance = mock.YoutubeDL.return_value.__enter__.return_value
    instance.extract_info.return_value = {"language": "en", "subtitles": {"en": [{"ext": "vtt"}]}}
    instance.download.side_effect = [RuntimeError("Unable to download video subtitles"), None]
    result = download.run(Namespace(url="https://example.invalid/video", output=str(tmp_path),
                                    quiet=True, manual_subtitles=True, no_metadata=no_metadata,
                                    no_thumbnail=no_thumbnail), {})
    assert result == EXIT.SUCCESS
    options = mock.YoutubeDL.call_args.args[0]
    assert options["writeinfojson"] is (not no_metadata)
    assert options["writethumbnail"] is (not no_thumbnail)
    assert options["clean_infojson"] is True
    assert instance.download.call_count == 2


@pytest.fixture
def offline_ytdlp(monkeypatch):
    """Run yt-dlp's real file writers and postprocessors with in-memory HTTP responses."""
    import yt_dlp
    from PIL import Image
    from yt_dlp.networking import Response
    from yt_dlp.networking.exceptions import TransportError

    thumbnail = BytesIO()
    Image.new("RGB", (16, 9), "blue").save(thumbnail, format="WEBP")
    info = {
        "id": "fixture-id", "title": "talk.v1", "ext": "mp4",
        "url": "https://fixture.invalid/video.mp4?token=private",
        "webpage_url": "https://example.invalid/watch?v=fixture-id",
        "original_url": "https://example.invalid/original",
        "uploader": "Example author", "channel": "Example channel",
        "channel_url": "https://example.invalid/@author", "upload_date": "20261215",
        "duration": 2.0, "description": "00:00 Introduction", "tags": ["AI", "Video"],
        "license": "Creative Commons Attribution",
        "chapters": [{"start_time": 0, "end_time": 2, "title": "Introduction",
                      "http_headers": {"Cookie": "secret-chapter"}}],
        "http_headers": {"Cookie": "secret-cookie", "Authorization": "Bearer secret"},
        "cookies": "secret-cookie", "__private": "secret-private",
        "thumbnail": "https://fixture.invalid/cover.webp",
    }
    state = {"fail_thumbnail": False}

    def extract(self, url, download=True, **kwargs):
        return self.process_ie_result(deepcopy(info), download=download)

    def urlopen(self, request):
        if request.url.endswith(".webp"):
            if state["fail_thumbnail"]:
                raise TransportError("Offline thumbnail unavailable")
            body = thumbnail.getvalue()
        elif request.url.endswith(".vtt"):
            raise TransportError("Offline manual subtitle unavailable")
        else:
            body = b"offline-video-bytes"
        return Response(BytesIO(body), request.url, {"Content-Length": str(len(body))})

    monkeypatch.setattr(yt_dlp.YoutubeDL, "extract_info", extract)
    monkeypatch.setattr(yt_dlp.YoutubeDL, "urlopen", urlopen)
    return info, state


@pytest.mark.parametrize("no_metadata,no_thumbnail", [(False, False), (True, False), (False, True), (True, True)])
def test_download_real_sidecars_are_private_free_and_exact_stem(monkeypatch, tmp_path, offline_ytdlp,
                                                              no_metadata, no_thumbnail):
    monkeypatch.setattr(download.shutil, "which", lambda name: None)
    info, _ = offline_ytdlp
    assert download.run(Namespace(url="https://example.invalid/video", output=str(tmp_path), quiet=True,
                                  no_metadata=no_metadata, no_thumbnail=no_thumbnail), {}) == EXIT.SUCCESS
    video = tmp_path / "talk.v1.mp4"
    assert video.read_bytes() == b"offline-video-bytes"
    metadata = video.with_suffix(".info.json")
    assert metadata.exists() is (not no_metadata)
    if not no_metadata:
        text = metadata.read_text(encoding="utf-8")
        assert "secret" not in text
        assert "private" not in text
        saved = json.loads(text)
        for field in ("id", "title", "uploader", "channel", "channel_url", "webpage_url",
                      "original_url", "upload_date", "duration", "description", "tags", "license"):
            assert saved[field] == info[field]
        assert saved["chapters"] == [{"start_time": 0, "end_time": 2, "title": "Introduction"}]
        from videocaptioner.core.translate.glossary import load_metadata_file
        context = load_metadata_file(metadata)
        assert context.title == "talk.v1"
        assert context.chapters == [(0, 2000, "Introduction")]
    assert video.with_suffix(".webp").exists() is (not no_thumbnail)


def test_download_thumbnail_fetch_failure_keeps_video_and_metadata(monkeypatch, tmp_path, offline_ytdlp):
    monkeypatch.setattr(download.shutil, "which", lambda name: None)
    _, state = offline_ytdlp
    state["fail_thumbnail"] = True
    assert download.run(Namespace(url="https://example.invalid/video", output=str(tmp_path), quiet=True), {}) == EXIT.SUCCESS
    assert (tmp_path / "talk.v1.mp4").is_file()
    assert (tmp_path / "talk.v1.info.json").is_file()
    assert not (tmp_path / "talk.v1.webp").exists()


def test_download_to_publish_never_serializes_url_credentials(monkeypatch, tmp_path, capsys, offline_ytdlp):
    monkeypatch.setattr(download.shutil, "which", lambda name: None)
    info, _ = offline_ytdlp
    dirty = "https://user:pass@example.invalid/watch?v=public&token=secret&auth=xyz&sig=123"
    info.update(webpage_url=dirty, original_url=dirty, channel_url=dirty)
    assert main(["download", "https://example.invalid/video", "-o", str(tmp_path), "-q"]) == EXIT.SUCCESS
    video = tmp_path / "talk.v1.mp4"
    text = video.with_suffix(".info.json").read_text(encoding="utf-8")
    metadata = json.loads(text)
    for field in ("webpage_url", "original_url", "channel_url"):
        assert metadata[field] == "https://example.invalid/watch?v=public"
    capsys.readouterr()
    assert main(["publish", "init", str(video)]) == EXIT.SUCCESS
    result = json.loads(capsys.readouterr().out)
    plan_text = Path(result["plan_path"]).read_text(encoding="utf-8")
    assert json.loads(plan_text)["source"] == "https://example.invalid/watch?v=public"
    for private in ("user:pass", "secret", "auth=", "sig="):
        assert private not in text
        assert private not in plan_text


@pytest.mark.parametrize("conversion_fails", [False, True])
def test_download_real_thumbnail_converter_is_optional(monkeypatch, tmp_path, offline_ytdlp, conversion_fails):
    from PIL import Image
    from yt_dlp.postprocessor.ffmpeg import FFmpegThumbnailsConvertorPP
    from yt_dlp.utils import PostProcessingError

    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg is required to verify JPEG conversion")
    if conversion_fails:
        def fail(*args, **kwargs):
            raise PostProcessingError("Offline conversion failure")
        monkeypatch.setattr(FFmpegThumbnailsConvertorPP, "convert_thumbnail", fail)
    assert download.run(Namespace(url="https://example.invalid/video", output=str(tmp_path), quiet=True), {}) == EXIT.SUCCESS
    assert (tmp_path / "talk.v1.mp4").is_file()
    cover = tmp_path / ("talk.v1.webp" if conversion_fails else "talk.v1.jpg")
    with Image.open(cover) as image:
        assert image.format == ("WEBP" if conversion_fails else "JPEG")


def test_real_manual_subtitle_retry_preserves_sidecars(monkeypatch, tmp_path, offline_ytdlp):
    monkeypatch.setattr(download.shutil, "which", lambda name: None)
    info, _ = offline_ytdlp
    info.update(language="en", subtitles={"en": [{"ext": "vtt", "url": "https://fixture.invalid/en.vtt"}]})
    assert download.run(Namespace(url="https://example.invalid/video", output=str(tmp_path), quiet=True,
                                  manual_subtitles=True), {}) == EXIT.SUCCESS
    assert (tmp_path / "talk.v1.mp4").is_file()
    assert (tmp_path / "talk.v1.info.json").is_file()
    assert (tmp_path / "talk.v1.webp").is_file()


def test_download_process_publish_sidecars_end_to_end(monkeypatch, tmp_path, capsys, offline_ytdlp):
    from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
    from videocaptioner.core.translate.glossary import VideoContextBundle

    monkeypatch.setattr(download.shutil, "which", lambda name: None)
    downloads = tmp_path / "downloads"
    assert main(["download", "https://example.invalid/video", "-o", str(downloads), "-q"]) == EXIT.SUCCESS
    video = downloads / "talk.v1.mp4"
    final = tmp_path / "release" / "localized.mp4"
    final.parent.mkdir()

    def transcribe(args, config):
        Path(args.output).write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
        return EXIT.SUCCESS

    def synthesize(args, config):
        Path(args.output).write_bytes(b"captioned-video")
        return EXIT.SUCCESS

    scan = Mock(return_value=VideoContextBundle())
    translator = Mock()
    translator.translate_subtitle.return_value = ASRData([
        ASRDataSeg(text="Hello", start_time=0, end_time=1000, translated_text="你好")
    ])
    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda *a, **kw: True)
    monkeypatch.setattr("videocaptioner.cli.commands.transcribe.run", transcribe)
    monkeypatch.setattr("videocaptioner.cli.commands.synthesize.run", synthesize)
    monkeypatch.setattr("videocaptioner.core.translate.glossary.scan_video_context", scan)
    monkeypatch.setattr("videocaptioner.core.translate.factory.TranslatorFactory.create_translator",
                        Mock(return_value=translator))
    assert main(["process", str(video), "-o", str(final), "--no-optimize", "--no-split",
                 "--translator", "llm", "--api-key", "offline-key", "--model", "offline-model", "-q"]) == EXIT.SUCCESS
    assert scan.call_args.kwargs["metadata"].title == "talk.v1"
    assert scan.call_args.kwargs["metadata"].uploader == "Example author"
    assert final.with_suffix(".info.json").read_bytes() == video.with_suffix(".info.json").read_bytes()
    capsys.readouterr()
    assert main(["publish", "init", str(final), "-o", str(tmp_path / "publish")]) == EXIT.SUCCESS
    result = json.loads(capsys.readouterr().out)
    plan_path = Path(result["plan_path"])
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["title"] == "talk.v1"
    assert plan["copyright"] == 2
    assert plan["source"] == "https://example.invalid/watch?v=fixture-id"
    cover = (plan_path.parent / plan["cover"]).resolve()
    assert cover == final.with_suffix(".webp")
    assert cover.read_bytes() == video.with_suffix(".webp").read_bytes()


def test_download_passes_cookies_from_browser_to_ytdlp(monkeypatch) -> None:
    mock_ytdl = _mock_ytdl(monkeypatch)

    result = download.run(
        Namespace(
            url="https://example.com/video",
            output="downloads",
            quiet=True,
            cookies_from_browser="firefox",
            format=None,
            proxy=None,
        ),
        {},
    )

    assert result == EXIT.SUCCESS
    ydl_opts = mock_ytdl.YoutubeDL.call_args[0][0]
    assert "cookiesfrombrowser" in ydl_opts
    assert ydl_opts["cookiesfrombrowser"][0] == "firefox"


def test_download_passes_custom_format_to_ytdlp(monkeypatch) -> None:
    mock_ytdl = _mock_ytdl(monkeypatch)

    result = download.run(
        Namespace(
            url="https://example.com/video",
            output="downloads",
            quiet=True,
            cookies_from_browser=None,
            format="18/best[height<=360]",
            proxy=None,
        ),
        {},
    )

    assert result == EXIT.SUCCESS
    ydl_opts = mock_ytdl.YoutubeDL.call_args[0][0]
    assert ydl_opts["format"] == "18/best[height<=360]"


def test_download_omits_cookies_and_proxy_when_not_set(monkeypatch) -> None:
    mock_ytdl = _mock_ytdl(monkeypatch)

    result = download.run(
        Namespace(
            url="https://example.com/video",
            output="downloads",
            quiet=True,
            cookies_from_browser=None,
            format=None,
            proxy=None,
        ),
        {},
    )

    assert result == EXIT.SUCCESS
    ydl_opts = mock_ytdl.YoutubeDL.call_args[0][0]
    assert "cookiesfrombrowser" not in ydl_opts
    assert "proxy" not in ydl_opts


def test_download_passes_proxy_to_ytdlp(monkeypatch) -> None:
    mock_ytdl = _mock_ytdl(monkeypatch)

    result = download.run(
        Namespace(
            url="https://example.com/video",
            output="downloads",
            quiet=True,
            cookies_from_browser=None,
            format=None,
            proxy="http://127.0.0.1:7897",
        ),
        {},
    )

    assert result == EXIT.SUCCESS
    ydl_opts = mock_ytdl.YoutubeDL.call_args[0][0]
    assert ydl_opts["proxy"] == "http://127.0.0.1:7897"


def test_download_manual_candidates_exclude_auto_tracks(monkeypatch, tmp_path) -> None:
    mock_ytdl = _mock_ytdl(monkeypatch)
    instance = mock_ytdl.YoutubeDL.return_value.__enter__.return_value
    instance.extract_info.return_value = {
        "language": "en-US", "subtitles": {"en": [{"ext": "vtt"}]},
        "automatic_captions": {"en-orig": [{"ext": "vtt"}]},
    }
    assert download.run(Namespace(url="https://example.invalid/video", output=str(tmp_path),
                                  quiet=True, manual_subtitles=True), {}) == EXIT.SUCCESS
    initial = mock_ytdl.YoutubeDL.call_args[0][0]
    assert initial["writeautomaticsub"] is False
    selected = instance.params.update.call_args[0][0]
    assert selected["writeautomaticsub"] is False
    assert selected["writesubtitles"] is True
    assert selected["subtitleslangs"] == ["en"]


def test_unavailable_manual_candidate_does_not_block_media(monkeypatch, tmp_path) -> None:
    mock_ytdl = _mock_ytdl(monkeypatch)
    instance = mock_ytdl.YoutubeDL.return_value.__enter__.return_value
    instance.extract_info.return_value = {"language": "en", "subtitles": {"en": [{"ext": "vtt"}]}}
    instance.download.side_effect = [RuntimeError("Unable to download video subtitles for 'en': HTTP 403"), None]
    assert download.run(Namespace(url="https://example.invalid/video", output=str(tmp_path),
                                  quiet=True, manual_subtitles=True), {}) == EXIT.SUCCESS
    assert instance.download.call_count == 2
    assert instance.params.update.call_args[0][0] == {"writesubtitles": False, "writeautomaticsub": False}


def test_download_hints_for_outdated_ytdlp(monkeypatch, capsys) -> None:
    mock_ytdl = _mock_ytdl(monkeypatch)
    mock_instance = mock_ytdl.YoutubeDL.return_value.__enter__.return_value
    mock_instance.download.side_effect = Exception("ERROR: yt-dlp is older than 90 days")

    result = download.run(
        Namespace(
            url="https://example.com/video",
            output="downloads",
            quiet=True,
            cookies_from_browser=None,
            format=None,
            proxy=None,
        ),
        {},
    )

    assert result == EXIT.RUNTIME_ERROR
    err = capsys.readouterr().err
    assert "Update yt-dlp: pip install -U yt-dlp" in err


def test_download_hints_for_youtube_bot_check(monkeypatch, capsys) -> None:
    mock_ytdl = _mock_ytdl(monkeypatch)
    mock_instance = mock_ytdl.YoutubeDL.return_value.__enter__.return_value
    mock_instance.download.side_effect = Exception("Sign in to confirm you are not a bot")

    result = download.run(
        Namespace(
            url="https://example.com/video",
            output="downloads",
            quiet=True,
            cookies_from_browser=None,
            format=None,
            proxy=None,
        ),
        {},
    )

    assert result == EXIT.RUNTIME_ERROR
    err = capsys.readouterr().err
    assert "YouTube bot-check: retry with --cookies-from-browser firefox" in err


def test_download_hints_for_youtube_429(monkeypatch, capsys) -> None:
    mock_ytdl = _mock_ytdl(monkeypatch)
    mock_instance = mock_ytdl.YoutubeDL.return_value.__enter__.return_value
    mock_instance.download.side_effect = Exception("HTTP Error 429: Too Many Requests")

    result = download.run(
        Namespace(
            url="https://example.com/video",
            output="downloads",
            quiet=True,
            cookies_from_browser=None,
            format=None,
            proxy=None,
        ),
        {},
    )

    assert result == EXIT.RUNTIME_ERROR
    err = capsys.readouterr().err
    assert "YouTube rate-limited the current exit IP" in err


def test_public_metadata_none():
    assert download._public_metadata(None) is None


@pytest.mark.parametrize('url', ['user:pass@example.com/watch?v=1', 'file:///private', 'https://user:pass@'])
def test_public_metadata_omits_invalid_urls(url):
    assert download._public_metadata({'webpage_url': url, 'original_url': url, 'channel_url': url}) == {}


@pytest.mark.parametrize('raw_name', ['talk.jpg', 'talk.webp', 'talk.png', 'talk.'])
@pytest.mark.parametrize('partial', [b'', b'truncated-jpeg'])
@pytest.mark.parametrize('error_type', ['postprocessing', 'os'])
def test_real_thumbnail_failure_retains_raw_cover(tmp_path, monkeypatch, raw_name, partial, error_type):
    from yt_dlp import YoutubeDL
    from yt_dlp.postprocessor.ffmpeg import FFmpegPostProcessorError
    from yt_dlp.utils import replace_extension

    raw = tmp_path / raw_name
    raw_bytes = b'RIFF' + b'\x00' * 4 + b'WEBP' + b'raw-cover'
    raw.write_bytes(raw_bytes if raw.suffix == '.jpg' else b'raw-cover')
    after_fixup = raw.with_suffix('.webp') if raw.suffix == '.jpg' else raw
    target = Path(replace_extension(str(after_fixup), 'jpg'))
    with YoutubeDL({'quiet': True}) as ydl:
        processors = []
        monkeypatch.setattr(ydl, 'add_post_processor', lambda processor, **kw: processors.append(processor))
        download._add_thumbnail_converter(ydl)
        converter = processors[0]

        def fail(inputs, outputs, **kwargs):
            assert Path(inputs[0][0]) == after_fixup
            assert Path(outputs[0][0]) == target
            target.write_bytes(partial)
            raise (FFmpegPostProcessorError if error_type == 'postprocessing' else OSError)('Offline conversion failure')

        monkeypatch.setattr(converter, 'real_run_ffmpeg', fail)
        info = {'thumbnails': [{'filepath': str(raw)}], '__files_to_move': {str(raw): str(raw)}}
        assert converter.run(info) == ([], info)
        assert not target.exists()
        assert after_fixup.read_bytes() == (raw_bytes if raw.suffix == '.jpg' else b'raw-cover')
        assert info['thumbnails'][0]['filepath'] == str(after_fixup)
        assert info['__files_to_move'] == {str(after_fixup): str(after_fixup)}
        if raw.suffix in {'.jpg', '.webp', '.png'}:
            assert find_cover_file(tmp_path / 'talk.mp4') == after_fixup


@pytest.mark.parametrize('preexisting', [False, True])
@pytest.mark.parametrize('cleanup_denied', [False, True])
def test_real_thumbnail_failure_preserves_successful_targets(tmp_path, monkeypatch, preexisting, cleanup_denied):
    from yt_dlp import YoutubeDL

    raw_covers = [tmp_path / f'talk{number}.webp' for number in range(2)]
    targets = [raw.with_suffix('.jpg') for raw in raw_covers]
    for raw in raw_covers:
        raw.write_bytes(b'raw-cover')
    if preexisting:
        targets[1].write_bytes(b'existing-cover')
    unlink = Path.unlink

    def denied(path, *args, **kwargs):
        if cleanup_denied and path == targets[1]:
            raise OSError('Offline cleanup denied')
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'unlink', denied)
    with YoutubeDL({'quiet': True}) as ydl:
        processors = []
        monkeypatch.setattr(ydl, 'add_post_processor', lambda processor, **kw: processors.append(processor))
        download._add_thumbnail_converter(ydl)

        def convert(inputs, outputs, **kwargs):
            target = Path(outputs[0][0])
            if target == targets[0]:
                target.write_bytes(b'converted-cover')
                return
            if not preexisting:
                target.write_bytes(b'partial')
            raise OSError('Offline second conversion failure')

        monkeypatch.setattr(processors[0], 'real_run_ffmpeg', convert)
        info = {'thumbnails': [{'filepath': str(raw)} for raw in raw_covers],
                '__files_to_move': {str(raw): str(raw) for raw in raw_covers}}
        assert processors[0].run(info) == ([], info)
        assert targets[0].read_bytes() == b'converted-cover'
        assert info['thumbnails'][0]['filepath'] == str(targets[0])
        assert info['__files_to_move'][str(targets[0])] == str(targets[0])
        assert info['thumbnails'][1]['filepath'] == str(raw_covers[1])
        assert targets[1].exists() is (preexisting or cleanup_denied)
        if preexisting:
            assert targets[1].read_bytes() == b'existing-cover'
        assert all(raw.read_bytes() == b'raw-cover' for raw in raw_covers)



@pytest.mark.parametrize("invalid", [True, False, float("nan"), float("inf"), -float("inf")])
def test_public_metadata_rejects_invalid_scalars(invalid):
    saved = download._public_metadata({
        "id": invalid, "duration": invalid, "title": "Public title",
        "chapters": [{"title": 12, "start_time": invalid, "end_time": invalid}],
    })
    assert saved == {"title": "Public title", "chapters": [{}]}
    json.dumps(saved, allow_nan=False)



@pytest.mark.parametrize("host", ["example.invalid:8443", "[2001:db8::1]:8443"])
def test_download_public_urls_preserve_host_and_public_params(host):
    url = f"https://user:pass@{host}/watch?v=public&token=secret&auth=xyz&sig=123"
    saved = download._public_metadata(dict.fromkeys(["webpage_url", "original_url", "channel_url"], url))
    assert saved == dict.fromkeys(["webpage_url", "original_url", "channel_url"],
                                 f"https://{host}/watch?v=public")
