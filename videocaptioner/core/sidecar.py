"""Exact-stem metadata and cover sidecars for local media."""

import re
import shutil
from pathlib import Path

COVER_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")
_SUBTITLE_SUFFIX = re.compile(
    r"(?:_(?:asr|source|processed|localized|dub_synced)|\.[a-z]{2,3}(?:-[a-zA-Z0-9]+)*)$"
)


def find_metadata_file(path: Path, *, subtitle: bool = False) -> Path | None:
    """Prefer the exact stem, then recognized subtitle or language suffixes."""
    candidate = path.with_suffix(".info.json")
    if candidate.is_file():
        return candidate
    if subtitle:
        base = _SUBTITLE_SUFFIX.sub("", path.stem)
        if base != path.stem:
            candidate = path.parent / f"{base}.info.json"
            if candidate.is_file():
                return candidate
    return None


def find_cover_file(path: Path) -> Path | None:
    """Select only a same-stem image, preferring JPEG."""
    return next((path.with_suffix(ext) for ext in COVER_SUFFIXES
                 if path.with_suffix(ext).is_file()), None)


def preserve_sidecars(output_path: Path, metadata: Path | None, cover: Path | None) -> None:
    """Copy source sidecars to an output stem without overwriting existing assets."""
    if cover is not None and find_cover_file(output_path) is not None:
        cover = None
    first_error: OSError | None = None
    for source, suffix in ((metadata, ".info.json"), (cover, cover.suffix if cover else "")):
        if source is None:
            continue
        destination = output_path.with_suffix(suffix)
        try:
            if destination.resolve() == source.resolve() or destination.exists():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as original:
                target = destination.open("xb")
                try:
                    with target:
                        shutil.copyfileobj(original, target)
                except OSError:
                    try:
                        destination.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise
        except OSError as exc:
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error
