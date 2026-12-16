"""download command — download online video via yt-dlp."""

import math
import shutil
from argparse import Namespace
from pathlib import Path
from typing import Any

from videocaptioner.cli import exit_codes as EXIT
from videocaptioner.cli import output
from videocaptioner.core.source_url import clean_public_url

_PUBLIC_METADATA_FIELDS = (
    "id", "title", "uploader", "channel", "channel_url", "webpage_url",
    "original_url", "upload_date", "duration", "description", "license",
)


def _public_metadata(info: dict[str, Any] | None, remove_private_keys: bool = False) -> dict[str, Any] | None:
    """Serialize public context only; yt-dlp's clean_infojson retains HTTP headers."""
    if info is None:
        return None
    result: dict[str, Any] = {}
    for key in _PUBLIC_METADATA_FIELDS:
        value = info.get(key)
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            continue
        if isinstance(value, float) and not math.isfinite(value):
            continue
        if key.endswith("_url"):
            if not isinstance(value, str):
                continue
            value = clean_public_url(value)
            if not value:
                continue
        result[key] = value
    if isinstance(info.get("tags"), list):
        result["tags"] = [tag for tag in info["tags"] if isinstance(tag, str)]
    if isinstance(info.get("chapters"), list):
        chapters = []
        for chapter in info["chapters"]:
            if not isinstance(chapter, dict):
                continue
            public_chapter: dict[str, Any] = {}
            if isinstance(chapter.get("title"), str):
                public_chapter["title"] = chapter["title"]
            for key in ("start_time", "end_time"):
                value = chapter.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    if not isinstance(value, float) or math.isfinite(value):
                        public_chapter[key] = value
            chapters.append(public_chapter)
        result["chapters"] = chapters
    return result


def _add_thumbnail_converter(ydl: Any) -> None:
    from yt_dlp.postprocessor.ffmpeg import FFmpegThumbnailsConvertorPP
    from yt_dlp.utils import PostProcessingError, replace_extension

    converter = FFmpegThumbnailsConvertorPP(ydl, format="jpg")
    convert = converter.run
    convert_thumbnail = converter.convert_thumbnail

    def convert_thumbnail_safely(thumbnail_filename: str, target_ext: str):
        target = Path(replace_extension(thumbnail_filename, target_ext))
        existed = target.exists()
        try:
            return convert_thumbnail(thumbnail_filename, target_ext)
        except (PostProcessingError, OSError):
            if not existed:
                try:
                    target.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

    def convert_optional(info: dict[str, Any]):
        try:
            return convert(info)
        except (PostProcessingError, OSError) as exc:
            output.warn(f"Thumbnail conversion failed; keeping the raw cover: {exc}")
            return [], info

    converter.convert_thumbnail = convert_thumbnail_safely
    converter.run = convert_optional
    ydl.add_post_processor(converter, when="before_dl")


def _emit_recovery_hints(error_text: str) -> None:
    """Print contextual hints based on known yt-dlp error patterns."""
    lower = error_text.lower()
    if "older than 90 days" in lower:
        output.hint("Update yt-dlp: pip install -U yt-dlp")
    if "sign in to confirm" in lower and "bot" in lower:
        output.hint("YouTube bot-check: retry with --cookies-from-browser firefox and switch proxy node/network exit")
    if "http error 429" in lower or "too many requests" in lower:
        output.hint("YouTube rate-limited the current exit IP; switch proxy node or retry later")


def run(args: Namespace, config: dict) -> int:
    url = args.url
    out_dir = getattr(args, "output", None) or "."
    quiet = getattr(args, "quiet", False)
    download_format = getattr(args, "format", None) or "bestvideo+bestaudio/best"
    cookies_from_browser = getattr(args, "cookies_from_browser", None)
    proxy = getattr(args, "proxy", None)

    try:
        import yt_dlp
    except ImportError:
        output.error("yt-dlp is not available")
        output.hint("Install the official package with: pip install videocaptioner")
        return EXIT.DEPENDENCY_MISSING

    Path(out_dir).mkdir(parents=True, exist_ok=True)

    progress = None if quiet else output.ProgressLine(f"Downloading {url}").start()

    try:
        ydl_opts: dict[str, Any] = {
            "format": download_format,
            "outtmpl": f"{out_dir}/%(title)s.%(ext)s",
            "noplaylist": True,
            "quiet": quiet,
            "no_warnings": quiet,
            "writeautomaticsub": False,
            "writesubtitles": False,
            "writeinfojson": not getattr(args, "no_metadata", False),
            "clean_infojson": True,
            "writethumbnail": not getattr(args, "no_thumbnail", False),
        }
        if cookies_from_browser:
            ydl_opts["cookiesfrombrowser"] = (cookies_from_browser, None, None, None)
        if proxy:
            ydl_opts["proxy"] = proxy

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:  # type: ignore[arg-type]
            setattr(ydl, "sanitize_info", _public_metadata)
            if ydl_opts["writethumbnail"] and shutil.which("ffmpeg"):
                _add_thumbnail_converter(ydl)
            if getattr(args, "manual_subtitles", False):
                from videocaptioner.core.caption_source import manual_caption_options
                info = ydl.extract_info(url, download=False)
                if not info:
                    raise ValueError("No download metadata returned")
                ydl.params.update(manual_caption_options(info))  # type: ignore[arg-type]
            try:
                ydl.download([url])
            except Exception as exc:
                if not getattr(args, "manual_subtitles", False) or "Unable to download video subtitles" not in str(exc):
                    raise
                output.warn("Manual caption candidate unavailable; downloading media for ASR instead")
                ydl.params.update({"writesubtitles": False, "writeautomaticsub": False})
                ydl.download([url])

        if progress:
            progress.finish(f"Downloaded to {out_dir}/")
        return EXIT.SUCCESS

    except Exception as e:
        msg = str(e)
        if progress:
            progress.fail(msg)
        else:
            output.error(msg)
        _emit_recovery_hints(msg)
        return EXIT.RUNTIME_ERROR
