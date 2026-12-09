import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageFont

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.entities import SubtitleLayoutEnum
from videocaptioner.core.subtitle import font_utils
from videocaptioner.core.subtitle.ass_renderer import _scale_ass_style
from videocaptioner.core.subtitle.ass_utils import auto_wrap_ass_file, wrap_ass_text
from videocaptioner.core.subtitle.font_utils import get_ass_to_pil_ratio, get_font
from videocaptioner.core.subtitle.style_manager import load_style


@pytest.fixture(autouse=True)
def use_qapp():
    yield


@pytest.mark.skipif(os.name != "nt", reason="Windows system font contract")
def test_windows_bold_font_and_ratio_use_the_same_face():
    font = get_font(50, "Microsoft YaHei", bold=True)
    assert isinstance(font, ImageFont.FreeTypeFont) and isinstance(font.path, str)
    assert Path(font.path).name.lower() == "msyhbd.ttc"
    assert font.index == 0
    assert get_ass_to_pil_ratio("Microsoft YaHei", bold=True) == pytest.approx(1.31982421875)
    secondary = get_font(50, "Segoe UI", bold=True)
    assert isinstance(secondary, ImageFont.FreeTypeFont) and isinstance(secondary.path, str)
    assert Path(secondary.path).name.lower() == "segoeuib.ttf"


def test_existing_breaks_are_rechecked_and_inline_tags_are_preserved():
    text = r"{\b1}处于阴影中、距离镜头更远的花朵需要显得更柔和一些。\N你当然可以尝试用现有的调色盘"
    result = wrap_ass_text(text, 450, "Microsoft YaHei", 66, bold=True)
    assert result.count(r"\N") > 1
    assert r"{\b1}" in result
    assert re.sub(r"\{[^}]*\}|\\N", "", result) == re.sub(r"\{[^}]*\}|\\N", "", text)


def test_english_wraps_on_word_boundaries():
    text = "that are in the dark further away from the camera need to be a little bit more muted"
    result = wrap_ass_text(text, 650, "Segoe UI", 56, bold=True)
    assert r"\N" in result
    assert result.replace(r"\N", " ").split() == text.split()


def test_missing_fonts_use_requested_size_conservative_bounds(monkeypatch):
    monkeypatch.setattr(font_utils, "resolve_font", lambda *a: None)
    font_utils.get_font.cache_clear()
    font = font_utils.get_font(66, "missing-font")
    assert isinstance(font, font_utils.ConservativeFont)
    assert font.getbbox("花" * 39)[2] >= 66 * 39
    assert font.size == 66
    font_utils.get_font.cache_clear()


@pytest.mark.parametrize("chinese,english", [
    ("把 Unity 的输出分辨率设置为 640×360，对吧？我把游戏的输出锁定在了一张尺寸仅为",
     "and set the resolution of the output in Unity to 640×360, right? I'm locking the game's output to a texture that's only as"),
    ("并且进行游戏测试时，我实际上是以 1080p 运行的，对吧？我们的屏幕上有那么多的像素",
     "and play testing it, what I actually do is run it in 1080p, right? We've got lots of pixels in our screens"),
    ("处于阴影中、距离镜头更远的花朵需要显得更柔和一些。你当然可以尝试用现有的调色盘",
     "that are in the dark further away from the camera need to be a little bit more muted you can always try to do something creative with your"),
    (r"{\b1\fscx120}第一行\N" + "花朵需要显得更柔和一些" * 4, "a short source sentence"),
])
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="libass requires FFmpeg")
def test_actual_libass_pixels_stay_inside_safe_frame(chinese, english, tmp_path):
    style = load_style("bilingual-clean")
    assert style is not None
    data = ASRData([ASRDataSeg(english, 0, 1000, translated_text=chinese)])
    ass = tmp_path / "wrapped.ass"
    ass.write_text(data.to_ass(style_str=_scale_ass_style(style.to_ass_string(), 1.5),
                              layout=SubtitleLayoutEnum.TRANSLATE_ON_TOP,
                              video_width=1920, video_height=1080), encoding="utf-8")
    auto_wrap_ass_file(str(ass))
    vf = "ass='" + ass.as_posix().replace(":", r"\:") + "'"
    result = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=1920x1080",
                             "-vf", vf, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                            capture_output=True, check=True, timeout=15)
    image = Image.frombytes("RGB", (1920, 1080), result.stdout)
    channels = image.split()
    mask = ImageChops.lighter(ImageChops.lighter(channels[0], channels[1]), channels[2]).point([0] * 81 + [255] * 175)
    bbox = mask.getbbox()
    assert bbox is not None
    assert bbox[0] >= 60 and bbox[2] <= 1860
    assert bbox[1] > 0 and bbox[3] < 1080
