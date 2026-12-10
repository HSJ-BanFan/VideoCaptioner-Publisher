"""Offline GUI boundaries: stale captions cannot bypass configured ASR."""
import pytest

from videocaptioner.core import caption_source
from videocaptioner.core.entities import TranscribeConfig, TranscribeTask
from videocaptioner.ui.thread.transcript_thread import TranscriptThread
from videocaptioner.ui.thread.video_download_thread import VideoDownloadThread


@pytest.mark.parametrize("qualified", [False, True])
def test_gui_transcript_source_gate(tmp_path, monkeypatch, qapp, qualified):
    media = tmp_path / "video.mp4"
    media.write_bytes(b"media")
    folder = tmp_path / "subtitle"
    folder.mkdir()
    sub = folder / "【下载字幕】en.srt"
    sub.write_text("1\n00:00:00,000 --> 00:00:02,000\nSpoken lesson.\n", encoding="utf-8")
    monkeypatch.setattr(caption_source, "media_duration_ms", lambda _: 3000)
    if qualified:
        caption_source.write_author_review(media, sub, language="en", authorship_evidence="author file",
                                           quality_evidence="full speech comparison")
    task = TranscribeTask(file_path=str(media), output_path=str(tmp_path / "asr.srt"),
                          transcribe_config=TranscribeConfig(), need_next_task=True)
    thread = TranscriptThread(task)
    called = []
    monkeypatch.setattr(thread, "_perform_transcription", lambda: called.append(True))
    thread.run()
    assert bool(called) is not qualified
    if qualified:
        assert task.output_path == str(sub)


def test_gui_rejects_review_in_different_requested_language(tmp_path, monkeypatch, qapp):
    media = tmp_path / "video.mp4"
    media.write_bytes(b"media")
    sub = tmp_path / "author.srt"
    sub.write_text("1\n00:00:00,000 --> 00:00:02,000\nSpoken lesson.\n", encoding="utf-8")
    monkeypatch.setattr(caption_source, "media_duration_ms", lambda _: 3000)
    caption_source.write_author_review(media, sub, language="en", authorship_evidence="author",
                                       quality_evidence="checked")
    task = TranscribeTask(file_path=str(media), output_path=str(tmp_path / "asr.srt"),
                          transcribe_config=TranscribeConfig(transcribe_language="ja"), need_next_task=True)
    thread = TranscriptThread(task)
    called = []
    monkeypatch.setattr(thread, "_perform_transcription", lambda: called.append(True))
    thread.run()
    assert called == [True]


@pytest.mark.parametrize("manual_failure", [False, True])
def test_gui_downloader_never_requests_automatic_captions(tmp_path, monkeypatch, qapp, manual_failure):
    from videocaptioner.ui.thread import video_download_thread as module
    info = {"title": "test", "language": "en-US", "automatic_captions": {"en": [{"ext": "vtt"}]}}
    if manual_failure:
        info["subtitles"] = {"en": [{"ext": "vtt"}]}
    media = tmp_path / "test.mp4"
    media.write_bytes(b"media")
    instances = []

    class Downloader:
        def __init__(self, options):
            self.params = dict(options)
            instances.append(self)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def extract_info(self, *args, **kwargs):
            return info
        def process_subtitles(self, video_id, manual, automatic):
            assert automatic == {}
            return None
        def process_info(self, data):
            assert not self.params["writeautomaticsub"]
            if manual_failure and self.params["writesubtitles"]:
                raise RuntimeError("Unable to download video subtitles for 'en': HTTP 403")
            assert not self.params["writesubtitles"]
        def prepare_filename(self, data):
            return str(media)

    monkeypatch.setattr(module.yt_dlp, "YoutubeDL", Downloader)
    result = VideoDownloadThread("https://example.invalid/video", str(tmp_path)).download()
    assert result[1] is None
    assert instances[0].params["writeautomaticsub"] is False
