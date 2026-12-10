"""Offline source selection at the production and download boundaries."""
import json
from argparse import Namespace

import pytest

from videocaptioner.cli.commands import process
from videocaptioner.core import caption_source


def test_automatic_tracks_are_not_manual_candidates():
    options = caption_source.manual_caption_options({
        "language": "en-US", "automatic_captions": {"en": [{"ext": "vtt"}]},
    })
    assert options["writeautomaticsub"] is False
    assert options["writesubtitles"] is False
    assert options["subtitleslangs"] == []


def test_manual_track_is_only_a_candidate():
    options = caption_source.manual_caption_options({
        "language": "en-US", "subtitles": {"en": [{"ext": "vtt"}]},
        "automatic_captions": {"en-orig": [{"ext": "vtt"}]},
    })
    assert options["subtitleslangs"] == ["en"]
    assert options["writesubtitles"] is True
    assert options["writeautomaticsub"] is False


@pytest.fixture
def reviewed_source(tmp_path, monkeypatch):
    media = tmp_path / "video.mp4"
    media.write_bytes(b"offline-media")
    subtitle = tmp_path / "author.srt"
    subtitle.write_text("1\n00:00:00,000 --> 00:00:02,000\nGenuine spoken lesson.\n", encoding="utf-8")
    monkeypatch.setattr(caption_source, "media_duration_ms", lambda _: 3000)
    review = caption_source.write_author_review(
        media, subtitle, language="en",
        authorship_evidence="Author supplied this original-language file.",
        quality_evidence="Compared full lesson text and source speech; complete and accurate.",
    )
    return media, subtitle, review


def test_qualified_author_subtitle_is_selected(reviewed_source):
    media, subtitle, review = reviewed_source
    result = caption_source.select_caption_source(media, review)
    assert result.kind == "author_subtitle"
    assert result.subtitle == subtitle


@pytest.mark.parametrize("failure", ["tampered_subtitle", "tampered_media", "unverified", "automatic"])
def test_invalid_review_uses_asr(reviewed_source, failure):
    media, subtitle, review = reviewed_source
    if failure == "tampered_subtitle":
        subtitle.write_text("changed", encoding="utf-8")
    elif failure == "tampered_media":
        media.write_bytes(b"changed")
    else:
        data = json.loads(review.read_text(encoding="utf-8"))
        if failure == "automatic":
            data["source_type"] = "youtube_automatic"
        else:
            data["authorship_evidence"] = ""
        review.write_text(json.dumps(data), encoding="utf-8")
    assert caption_source.select_caption_source(media, review).kind == "asr"


def test_unreviewed_old_subtitle_does_not_skip_asr(tmp_path):
    media = tmp_path / "video.mp4"
    media.write_bytes(b"offline")
    folder = tmp_path / "subtitle"
    folder.mkdir()
    (folder / "【下载字幕】en.vtt").write_text("WEBVTT\n", encoding="utf-8")
    assert caption_source.select_caption_source(media).kind == "asr"


def test_out_of_video_cues_cannot_be_approved(reviewed_source):
    media, subtitle, _ = reviewed_source
    subtitle.write_text("1\n00:00:02,000 --> 00:00:04,000\nLesson.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="video duration"):
        caption_source.write_author_review(media, subtitle, language="en",
                                           authorship_evidence="author file", quality_evidence="checked")


def test_process_uses_verified_author_without_transcription(reviewed_source, monkeypatch, tmp_path):
    media, _, review = reviewed_source
    from videocaptioner.cli.commands import transcribe
    monkeypatch.setattr(transcribe, "run", lambda *a: pytest.fail("ASR must not run for verified author input"))
    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda *a, **k: True)
    out = tmp_path / "result.srt"
    result = process.run(Namespace(input=str(media), output=str(out), source_review=str(review),
                                   quiet=True, no_synthesize=True, no_optimize=True, no_translate=True),
                         {"subtitle": {"optimize": False, "translate": False}})
    assert result == 0
    assert "Genuine spoken lesson." in out.read_text(encoding="utf-8")


@pytest.mark.parametrize("content", [
    "1\n00:00:00,000 --> 00:00:01,000\nValid.\n\n2\nbad timestamp\nSpoken content.\n",
    "1\n00:00:02,000 --> 00:00:03,000\nSecond.\n\n2\n00:00:00,000 --> 00:00:01,000\nFirst.\n",
])
def test_review_rejects_lossy_or_reordered_cues(reviewed_source, content):
    media, subtitle, _ = reviewed_source
    subtitle.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        caption_source.write_author_review(media, subtitle, language="en",
                                           authorship_evidence="author", quality_evidence="checked")


def test_process_default_output_preserves_reviewed_source(reviewed_source, monkeypatch):
    media, subtitle, review = reviewed_source
    adjacent = media.with_suffix(".srt")
    subtitle.rename(adjacent)
    # New review is bound to the adjacent source containing noncanonical numbering.
    adjacent.write_text("17\n00:00:00,000 --> 00:00:02,000\nSource remains intact.\n", encoding="utf-8")
    review.unlink()
    caption_source.write_author_review(media, adjacent, language="en",
                                       authorship_evidence="author", quality_evidence="checked")
    before = adjacent.read_bytes()
    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda *a, **k: True)
    result = process.run(Namespace(input=str(media), quiet=True, no_synthesize=True,
                                   no_optimize=True, no_translate=True),
                         {"subtitle": {"optimize": False, "translate": False}})
    assert result == 0
    assert adjacent.read_bytes() == before
    assert caption_source.select_caption_source(media).kind == "author_subtitle"


def test_process_rejects_explicit_output_over_author_source(reviewed_source, monkeypatch):
    media, subtitle, review = reviewed_source
    before = subtitle.read_bytes()
    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda *a, **k: True)
    assert process.run(Namespace(input=str(media), output=str(subtitle), source_review=str(review),
                                 quiet=True, no_synthesize=True, no_optimize=True, no_translate=True),
                       {"subtitle": {"optimize": False, "translate": False}}) == 2
    assert subtitle.read_bytes() == before


def test_normal_author_vtt_with_metadata_and_tags_is_accepted(tmp_path, monkeypatch):
    media = tmp_path / "video.mp4"
    media.write_bytes(b"media")
    subtitle = tmp_path / "author.vtt"
    subtitle.write_text("WEBVTT\n\nNOTE source note\n\nintro\n00:00.000 --> 00:02.000 align:start\n<b>Spoken lesson.</b>\n", encoding="utf-8")
    monkeypatch.setattr(caption_source, "media_duration_ms", lambda _: 3000)
    review = caption_source.write_author_review(media, subtitle, language="en",
                                               authorship_evidence="author file", quality_evidence="checked")
    assert caption_source.select_caption_source(media, review).kind == "author_subtitle"


def test_process_asr_failure_does_not_reuse_old_caption(tmp_path, monkeypatch):
    from videocaptioner.cli.commands import transcribe
    media = tmp_path / "video.mp4"
    media.write_bytes(b"offline")
    media.with_suffix(".srt").write_text("Old automatic caption", encoding="utf-8")
    monkeypatch.setattr(transcribe, "run", lambda *a: 5)
    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda *a, **k: True)
    result = process.run(Namespace(input=str(media), output=str(tmp_path / "out.srt"),
                                   quiet=True, no_synthesize=True, no_optimize=True, no_translate=True),
                         {"subtitle": {"optimize": False, "translate": False}})
    assert result == 5
    assert not (tmp_path / "out.srt").exists()
