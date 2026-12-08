"""Valid ASS columns, independent track typography, and legacy style compatibility."""

import pytest

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.entities import SubtitleLayoutEnum
from videocaptioner.core.subtitle.ass_renderer import _scale_ass_style
from videocaptioner.core.subtitle.ass_utils import parse_ass_info
from videocaptioner.core.subtitle.style_manager import (
    SubtitleStyle,
    _ass_color_to_hex,
    _hex_to_ass,
    load_style,
)


@pytest.mark.parametrize("name", ["default", "anime", "bilingual-clean", "bilingual-bar"])
def test_valid_23_column_styles(name):
    style = load_style(name, mode="ass")
    assert style is not None
    ass = style.to_ass_string()
    for line in ass.splitlines():
        if line.startswith(("Style:", "Format:")):
            assert len(line.split(",")) == 23
    assert "\\q1" not in ass
    assert SubtitleStyle.from_json(style.to_json_dict()).to_ass_string() == ass


def test_rounded_default_compatibility():
    style = load_style("default", mode="rounded")
    assert style is not None
    assert style.to_rounded_dict()["font_size"] == 28
    assert style.to_rounded_dict()["bg_color"] == "#0de3ffe5"


def test_independent_secondary_style_and_margins():
    style = SubtitleStyle.from_json({"shadow": 1.5, "border_style": 3, "back_color": "#88000000",
                                     "margin_l": 40, "margin_r": 45, "margin_v": 30, "WrapStyle": 2,
                                     "bold": True, "secondary": {"font_name": "Segoe UI", "font_size": 37,
                                     "bold": False, "color": "#D5DFE8", "outline_color": "#112233",
                                     "outline_width": 1.4, "shadow": 1.2, "spacing": 0.3, "margin_v": 20}})
    ass = style.to_ass_string()
    assert "WrapStyle: 2" in ass
    secondary = next(line.split(",") for line in ass.splitlines() if line.startswith("Style: Secondary"))
    assert secondary[1:4] == ["Segoe UI", "37", "&H00E8DFD5"]
    assert secondary[6:8] == ["&H88000000", "0"]
    assert secondary[15:23] == ["3", "1.4", "1.2", "2", "40", "45", "20", "1"]


def test_approved_clean_proportions_at_1080p():
    style = load_style("bilingual-clean")
    assert style is not None
    scaled = _scale_ass_style(style.to_ass_string(), 1.5)
    primary, secondary = [line.split(",") for line in scaled.splitlines() if line.startswith("Style:")]
    assert primary[1:3] == ["Microsoft YaHei", "66"]
    assert secondary[1:4] == ["Segoe UI", "56", "&H00E8DFD5"]
    assert float(primary[16]) == pytest.approx(2.6)
    assert float(primary[17]) == pytest.approx(2.2)
    assert float(secondary[16]) == pytest.approx(2.0)
    assert float(secondary[17]) == pytest.approx(1.8)
    assert primary[19:22] == ["60", "60", "45"]
    data = ASRData([ASRDataSeg("English below", 0, 1000, "中文在上")])
    ass = data.to_ass(style_str=scaled, layout=SubtitleLayoutEnum.TRANSLATE_ON_TOP,
                      video_width=1920, video_height=1080)
    assert "WrapStyle: 1" in ass.split("[V4+ Styles]")[0]
    assert "Secondary,,0,0,0,,English below" in ass
    assert "Default,,0,0,0,,中文在上" in ass
    parsed = parse_ass_info(ass)
    assert parsed.styles["Default"].font_name == "Microsoft YaHei"
    assert parsed.styles["Secondary"].font_size == 56


def test_dark_bar_preset():
    style = load_style("bilingual-bar")
    assert style is not None
    assert style.border_style == 3
    assert style.back_color == "#681C1410"
    assert style.secondary is not None
    assert style.secondary.bold is True


def test_legacy_ass_translucent_colors_round_trip(tmp_path):
    style = load_style("bilingual-bar")
    assert style is not None
    legacy = tmp_path / "legacy.txt"
    legacy.write_text(_scale_ass_style(style.to_ass_string(), 1.5), encoding="utf-8")
    imported = SubtitleStyle.from_file(legacy)
    assert imported.back_color == "#681C1410"
    assert imported.outline_color == "#681C1410"
    assert imported.secondary is not None
    assert imported.secondary.outline_color == "#681C1410"
    rows = [line.split(",") for line in imported.to_ass_string().splitlines() if line.startswith("Style:")]
    assert all(row[5:7] == ["&H6810141C", "&H6810141C"] for row in rows)
    assert _ass_color_to_hex("&H00E8DFD5") == "#D5DFE8"
    assert _hex_to_ass(_ass_color_to_hex("&H6810141C")) == "&H6810141C"


def test_scaled_fields_are_clean_and_margins_round():
    clean = load_style("bilingual-clean")
    bar = load_style("bilingual-bar")
    assert clean is not None and bar is not None
    rows = [line.split(",") for line in _scale_ass_style(clean.to_ass_string(), 1.5).splitlines() if line.startswith("Style:")]
    assert rows[0][13] == "1.4"
    assert rows[0][16:18] == ["2.6", "2.2"]
    assert rows[1][16:18] == ["2", "1.8"]
    rows = [line.split(",") for line in _scale_ass_style(bar.to_ass_string(), 1.5).splitlines() if line.startswith("Style:")]
    assert rows[0][16] == "8" and rows[1][16] == "6"
    clean.margin_l = 41
    clean.margin_r = 43
    clean.margin_bottom = 31
    row = next(line.split(",") for line in _scale_ass_style(clean.to_ass_string(), 1.5).splitlines() if line.startswith("Style:"))
    assert row[19:22] == ["62", "64", "46"]
