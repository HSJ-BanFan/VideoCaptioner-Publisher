"""Font discovery and loading utilities"""

import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Union

from fontTools.ttLib import TTCollection, TTFont
from PIL import ImageFont

from videocaptioner.config import FONTS_PATH
from videocaptioner.core.utils.logger import setup_logger

FontType = Union[ImageFont.FreeTypeFont, ImageFont.ImageFont]

logger = setup_logger("subtitle.font")


@dataclass(frozen=True)
class FontFace:
    path: str
    index: int
    names: tuple[str, ...]
    bold: bool
    italic: bool


class ConservativeFont(ImageFont.ImageFont):
    """Measurement fallback when no usable font exists; never a 10px placeholder."""

    def __init__(self, size: int):
        self.size = size

    def getbbox(self, text, *args, **kwargs):
        return (0, 0, math.ceil(len(text) * self.size * 1.2), self.size)


def _name_key(name: str) -> str:
    return "".join(c for c in name.casefold() if c.isalnum())


@lru_cache(maxsize=1024)
def _font_faces(path: str) -> tuple[FontFace, ...]:
    try:
        if Path(path).suffix.lower() in {".ttc", ".otc"}:
            with TTCollection(path, lazy=True) as collection:
                count = len(collection.fonts)
        else:
            count = 1
        faces = []
        for index in range(count):
            with TTFont(path, fontNumber=index, lazy=True) as font:
                names = tuple(dict.fromkeys(
                    r.toUnicode() for r in font["name"].names if r.nameID in {1, 4, 6, 16}
                ))
                os2 = font["OS/2"]
                faces.append(FontFace(path, index, names, getattr(os2, "usWeightClass") >= 600, bool(getattr(os2, "fsSelection") & 1)))
        return tuple(faces)
    except Exception as exc:
        logger.debug("Cannot inspect font %s: %s", path, exc)
        return ()


@lru_cache(maxsize=1)
def _system_font_faces() -> tuple[FontFace, ...]:
    if os.name == "nt":
        folders = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"]
        local = os.environ.get("LOCALAPPDATA")
        if local:
            folders.append(Path(local) / "Microsoft/Windows/Fonts")
    else:
        folders = [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), Path.home() / ".fonts",
                   Path("/System/Library/Fonts"), Path("/Library/Fonts"), Path.home() / "Library/Fonts"]
    return tuple(face for folder in folders if folder.exists() for path in sorted(folder.rglob("*"))
                 if path.suffix.lower() in {".ttf", ".otf", ".ttc", ".otc"}
                 for face in _font_faces(str(path)))


@lru_cache(maxsize=128)
def resolve_font(font_name: str, bold: bool = False, italic: bool = False) -> Optional[FontFace]:
    """Resolve family/style to a concrete file and collection face used by both metrics APIs."""
    key = _name_key(font_name)
    if font_name and Path(font_name).is_file():
        candidates = _font_faces(font_name)
    else:
        builtin = tuple(face for item in get_builtin_fonts() for face in _font_faces(item["path"]))
        candidates = tuple(f for f in builtin if key in {_name_key(n) for n in f.names})
        if not candidates:
            candidates = tuple(f for f in _system_font_faces() if key in {_name_key(n) for n in f.names})
    if candidates:
        return min(candidates, key=lambda f: (f.bold != bold, f.italic != italic, f.index))
    # PIL accepts real filenames on other platforms; resolve the loaded path before measuring.
    if font_name:
        try:
            loaded = ImageFont.truetype(font_name, 20)
            faces = _font_faces(str(loaded.path))
            if faces:
                return faces[loaded.index]
        except (OSError, ValueError):
            pass
    fallback = get_builtin_fonts()
    if fallback:
        faces = _font_faces(fallback[0]["path"])
        if faces:
            logger.warning("Cannot resolve font '%s'; measuring with %s", font_name, faces[0].path)
            return faces[0]
    logger.warning("Cannot resolve font '%s'; using conservative width bounds", font_name)
    return None


@lru_cache(maxsize=128)
def font_coverage(font_name: str, bold: bool = False, italic: bool = False) -> frozenset[int]:
    face = resolve_font(font_name, bold, italic)
    if face:
        try:
            with TTFont(face.path, fontNumber=face.index, lazy=True) as font:
                return frozenset(font.getBestCmap() or {})
        except Exception as exc:
            logger.warning("Cannot read glyph coverage for %s: %s", face.path, exc)
    return frozenset()


def _get_font_family_name(font_path: Path, font_index: int = 0) -> Optional[str]:
    """Extract font family name from font file (cross-platform)"""
    try:
        font = TTFont(str(font_path), fontNumber=font_index)
        name_table = font.get("name")
        if not name_table:
            return None

        # nameID 16: Typographic Family (preferred)
        # nameID 1: Font Family (fallback)
        for name_id in [16, 1]:
            for record in name_table.names:
                if record.nameID == name_id and record.platformID == 3:
                    try:
                        family_name = record.toUnicode()
                        return family_name.split(",")[0].strip()
                    except Exception:
                        continue

        for name_id in [16, 1]:
            for record in name_table.names:
                if record.nameID == name_id:
                    try:
                        family_name = record.toUnicode()
                        return family_name.split(",")[0].strip()
                    except Exception:
                        continue

        return None
    except Exception as e:
        logger.debug(f"Failed to parse font {font_path.name} (index={font_index}): {e}")
        return None


@lru_cache(maxsize=1)
def get_builtin_fonts() -> tuple[Dict[str, str], ...]:
    """Get built-in fonts list with actual family names"""
    builtin_fonts = []

    if FONTS_PATH.exists():
        for font_file in sorted(FONTS_PATH.iterdir()):
            if font_file.suffix.lower() not in {".ttf", ".otf", ".ttc", ".otc"}:
                continue
            family_name = _get_font_family_name(font_file)
            if family_name:
                builtin_fonts.append({"name": family_name, "path": str(font_file)})
                logger.debug(f"Built-in font: {font_file.name} -> {family_name}")
            else:
                display_name = font_file.stem
                builtin_fonts.append({"name": display_name, "path": str(font_file)})
                logger.debug(
                    f"Cannot get family name for {font_file.name}, using filename"
                )

    return tuple(builtin_fonts)


@lru_cache(maxsize=64)
def get_font(size: int, font_name: str = "", bold: bool = False, italic: bool = False) -> FontType:
    """Load the resolved face at the requested size, or provide conservative measurements."""
    face = resolve_font(font_name, bold, italic)
    if face:
        try:
            return ImageFont.truetype(face.path, max(1, size), index=face.index)
        except OSError as exc:
            logger.warning("Cannot load %s: %s; using conservative width bounds", face.path, exc)
    return ConservativeFont(max(1, size))


@lru_cache(maxsize=128)
def get_ass_to_pil_ratio(font_name: str, bold: bool = False, italic: bool = False) -> float:
    """
    Get ASS to PIL font size conversion ratio

    ASS uses Windows line height (usWinAscent + usWinDescent),
    PIL uses em square (unitsPerEm).

    For Noto Sans SC: ratio = 1.448
    This means: PIL_size = ASS_size / 1.448

    Returns:
        Conversion ratio (typically 1.4-1.5 for CJK fonts)
    """
    face = resolve_font(font_name, bold, italic)
    if face is None:
        return 1.0
    try:
        with TTFont(face.path, fontNumber=face.index) as font:
            ratio = (getattr(font["OS/2"], "usWinAscent") + getattr(font["OS/2"], "usWinDescent")) / getattr(font["head"], "unitsPerEm")
            return ratio if ratio > 0 else 1.0
    except Exception as e:
        logger.warning(f"Failed to read font metrics for {font_name}: {e}")
        return 1.0


def clear_font_cache():
    """Clear font cache"""
    get_builtin_fonts.cache_clear()
    get_font.cache_clear()
    get_ass_to_pil_ratio.cache_clear()
    resolve_font.cache_clear()
    _system_font_faces.cache_clear()
    _font_faces.cache_clear()
    font_coverage.cache_clear()
    logger.debug("Font cache cleared")
