"""Exact-stem metadata and cover sidecars for local media."""

import re
import shutil
import stat
from pathlib import Path

COVER_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")
_LANGUAGE_CODES = (
    "aa|ab|ae|af|ak|am|an|ar|as|av|ay|az|ba|be|bg|bh|bi|bm|bn|bo|br|bs|ca|ce|ch|co|cr|cs|cu|cv|cy|"
    "da|de|dv|dz|ee|el|en|eo|es|et|eu|fa|ff|fi|fj|fo|fr|fy|ga|gd|gl|gn|gu|gv|ha|he|hi|ho|hr|ht|hu|hy|hz|"
    "ia|id|ie|ig|ii|ik|io|is|it|iu|ja|jv|ka|kg|ki|kj|kk|kl|km|kn|ko|kr|ks|ku|kv|kw|ky|la|lb|lg|li|ln|lo|lt|lu|lv|"
    "mg|mh|mi|mk|ml|mn|mr|ms|mt|my|na|nb|nd|ne|ng|nl|nn|no|nr|nv|ny|oc|oj|om|or|os|pa|pi|pl|ps|pt|"
    "qu|rm|rn|ro|ru|rw|sa|sc|sd|se|sg|si|sk|sl|sm|sn|so|sq|sr|ss|st|su|sv|sw|ta|te|tg|th|ti|tk|tl|tn|to|tr|ts|tt|tw|ty|"
    "ug|uk|ur|uz|ve|vi|vo|wa|wo|xh|yi|yo|za|zh|zu|yue|fil"
)
_SUBTITLE_SUFFIX = re.compile(
    r"(?:_(?:asr|source|processed|localized|dub_synced|optimized|"
    r"zh-Hans|zh-Hant|en|en-US|en-GB|ja|ko|yue|th|vi|id|ms|tl|fr|de|es|es-419|ru|"
    r"pt|pt-BR|pt-PT|it|nl|pl|tr|el|cs|sv|da|fi|nb|hu|ro|bg|uk|ar|he|fa)|"
    rf"[.](?:{_LANGUAGE_CODES})(?:[-_](?:[a-z]{{4}}|[a-z]{{2}}|[0-9]{{3}})){{0,2}})$",
    re.IGNORECASE,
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
    try:
        matches = [
            candidate for candidate in path.parent.iterdir()
            if candidate.stem == path.stem
            and candidate.suffix.lower() in COVER_SUFFIXES and candidate.is_file()
        ]
    except OSError:
        matches = []
        for suffix in COVER_SUFFIXES:
            for variant in (suffix, suffix.upper()):
                candidate = path.with_suffix(variant)
                try:
                    if stat.S_ISREG(candidate.stat().st_mode):
                        matches.append(candidate)
                except OSError:
                    pass
    return min(matches, key=lambda candidate: (
        COVER_SUFFIXES.index(candidate.suffix.lower()),
        candidate.suffix != candidate.suffix.lower(),
        candidate.name,
    ), default=None)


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
