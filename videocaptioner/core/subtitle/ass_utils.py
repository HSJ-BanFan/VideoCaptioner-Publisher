"""ASS subtitle utilities with accurate text width calculation"""

import math
import re
from dataclasses import dataclass
from typing import Optional

from videocaptioner.core.utils.logger import setup_logger

from .font_utils import font_coverage, get_ass_to_pil_ratio, get_font, resolve_font

logger = setup_logger("subtitle.wrap")


@dataclass
class AssStyle:
    """ASS style information"""

    name: str  # Style name
    font_name: str  # Font family
    font_size: int  # Font size
    primary_color: str = "&H00FFFFFF"  # Primary text color
    secondary_color: str = "&H000000FF"  # Secondary text color
    outline_color: str = "&H00000000"  # Outline color
    back_color: str = "&H00000000"  # Shadow color
    bold: int = 0  # Bold (-1 or 0)
    italic: int = 0  # Italic (-1 or 0)
    border_style: int = 1  # Border style (1 or 3)
    outline: float = 2.0  # Outline width
    shadow: float = 0.0  # Shadow depth
    alignment: int = 2  # Subtitle alignment (1-9)
    margin_l: int = 10  # Left margin
    margin_r: int = 10  # Right margin
    margin_v: int = 10  # Vertical margin
    spacing: float = 0.0  # Character spacing
    scale_x: float = 100.0


@dataclass
class AssInfo:
    """ASS file information"""

    video_width: int  # PlayResX
    video_height: int  # PlayResY
    styles: dict[str, AssStyle]  # {style_name: AssStyle}

    def get_style(self, style_name: str) -> AssStyle:
        """Get style by name, fallback to Default"""
        default_style = AssStyle(
            name="Default",
            font_name="Arial",
            font_size=40,
        )
        return self.styles.get(style_name, self.styles.get("Default", default_style))


def parse_ass_info(ass_content: str) -> AssInfo:
    """
    Parse ASS file information including video resolution and styles

    Returns:
        AssInfo with video dimensions and all style definitions
    """
    video_width = 1280
    video_height = 720
    styles = {}

    # 提取视频分辨率
    res_x_match = re.search(r"PlayResX:\s*(\d+)", ass_content)
    if res_x_match:
        video_width = int(res_x_match.group(1))

    res_y_match = re.search(r"PlayResY:\s*(\d+)", ass_content)
    if res_y_match:
        video_height = int(res_y_match.group(1))

    # 提取样式区块 [V4+ Styles]
    style_section = re.search(r"\[V4\+ Styles\].*?\[", ass_content, re.DOTALL)
    if style_section:
        style_content = style_section.group(0)

        # 解析 Format 行，建立字段名到索引的映射
        format_match = re.search(r"Format:(.*?)$", style_content, re.MULTILINE)

        if format_match:
            fields = [f.strip() for f in format_match.group(1).split(",")]
            field_map = {field: idx for idx, field in enumerate(fields)}

            # 逐行解析 Style 定义
            for style_line in re.finditer(r"Style:(.*?)$", style_content, re.MULTILINE):
                parts = [p.strip() for p in style_line.group(1).split(",")]

                try:
                    style = AssStyle(
                        name=parts[field_map["Name"]],
                        font_name=parts[field_map["Fontname"]],
                        font_size=round(float(parts[field_map["Fontsize"]])),
                        primary_color=(
                            parts[field_map.get("PrimaryColour", -1)]
                            if "PrimaryColour" in field_map
                            else "&H00FFFFFF"
                        ),
                        secondary_color=(
                            parts[field_map.get("SecondaryColour", -1)]
                            if "SecondaryColour" in field_map
                            else "&H000000FF"
                        ),
                        outline_color=(
                            parts[field_map.get("OutlineColour", -1)]
                            if "OutlineColour" in field_map
                            else "&H00000000"
                        ),
                        back_color=(
                            parts[field_map.get("BackColour", -1)]
                            if "BackColour" in field_map
                            else "&H00000000"
                        ),
                        bold=(
                            int(parts[field_map.get("Bold", -1)])
                            if "Bold" in field_map
                            else 0
                        ),
                        italic=(
                            int(parts[field_map.get("Italic", -1)])
                            if "Italic" in field_map
                            else 0
                        ),
                        border_style=(
                            int(parts[field_map.get("BorderStyle", -1)])
                            if "BorderStyle" in field_map
                            else 1
                        ),
                        outline=(
                            float(parts[field_map.get("Outline", -1)])
                            if "Outline" in field_map
                            else 2.0
                        ),
                        shadow=(
                            float(parts[field_map.get("Shadow", -1)])
                            if "Shadow" in field_map
                            else 0.0
                        ),
                        alignment=(
                            int(parts[field_map.get("Alignment", -1)])
                            if "Alignment" in field_map
                            else 2
                        ),
                        margin_l=(
                            int(parts[field_map.get("MarginL", -1)])
                            if "MarginL" in field_map
                            else 10
                        ),
                        margin_r=(
                            int(parts[field_map.get("MarginR", -1)])
                            if "MarginR" in field_map
                            else 10
                        ),
                        margin_v=(
                            int(parts[field_map.get("MarginV", -1)])
                            if "MarginV" in field_map
                            else 10
                        ),
                        spacing=(
                            float(parts[field_map.get("Spacing", -1)])
                            if "Spacing" in field_map
                            else 0.0
                        ),
                    )
                    style.scale_x = float(parts[field_map["ScaleX"]]) if "ScaleX" in field_map else 100.0
                    styles[style.name] = style
                except (ValueError, IndexError, KeyError):
                    pass

    # 确保至少有一个 Default 样式
    if "Default" not in styles:
        styles["Default"] = AssStyle(
            name="Default",
            font_name="Arial",
            font_size=40,
        )

    return AssInfo(video_width, video_height, styles)


def wrap_ass_text(
    text: str, max_width: int, font_name: str, font_size: int, spacing: float = 0.0,
    bold: bool = False, scale_x: float = 100.0, italic: bool = False,
) -> str:
    """Fit every line with resolved metrics, preserving tags and intact Latin tokens."""
    if not text:
        return text
    if max_width <= 0 or scale_x <= 0:
        raise ValueError("ASS text needs a positive display width and ScaleX")
    defaults = (font_name, float(font_size), bold, italic, spacing, scale_x)
    name, size, weight, slant, gap, stretch = defaults
    pending = ""
    glyphs: list[tuple[str, str, float]] = []
    lines = []

    def flush():
        nonlocal glyphs
        lines.extend(_wrap_ass_glyphs(glyphs, max_width, stretch))
        glyphs = []

    for token in re.findall(r"\{[^}]*\}|\\[Nnh]|.", text, re.DOTALL):
        if token.startswith("{"):
            pending += token
            for key, value in re.findall(r"\\(fscx|fsp|fn|fs|b|i|r)([^\\}]*)", token):
                if key == "r":
                    name, size, weight, slant, gap, stretch = defaults
                elif key == "fn":
                    name = value or defaults[0]
                else:
                    try:
                        number = float(value)
                    except ValueError:
                        continue
                    if key == "fs":
                        size = max(1.0, number)
                    elif key == "b":
                        weight = number != 0
                    elif key == "i":
                        slant = number != 0
                    elif key == "fsp":
                        gap = number
                    elif key == "fscx":
                        stretch = max(1.0, number)
            continue
        if token in {r"\N", r"\n", "\n"}:
            flush()
            continue
        char = "\u00a0" if token == r"\h" else token
        ratio = get_ass_to_pil_ratio(name, weight, slant)
        font = get_font(math.ceil(size / ratio), name, weight, slant)
        box = font.getbbox(char)
        width = float(box[2] - box[0])
        if ord(char) not in font_coverage(name, weight, slant):
            # libass may select another font for this glyph. A full ASS-size em
            # bound avoids using the narrow .notdef glyph from the measuring font.
            width = max(width, size * 1.2)
        face = resolve_font(name, weight, slant)
        if face and (weight != face.bold or slant != face.italic):
            width *= 1.08
        glyphs.append((pending + token, char, max(0.0, (width + gap) * stretch / 100)))
        pending = ""
    flush()
    return r"\N".join(lines) + pending


def _wrap_ass_glyphs(glyphs: list[tuple[str, str, float]], width: int, scale_x: float) -> list[str]:
    if not glyphs:
        return [""]
    lines = []
    start = 0
    closing = "，。！？；：、,.!?;:）)]】》」』"
    opening = "（([【《「『"
    latin = re.compile(r"[A-Za-z0-9_×.+\-/'’%]")
    while start < len(glyphs):
        end = start
        used = 0.0
        while end < len(glyphs) and used + glyphs[end][2] <= width:
            used += glyphs[end][2]
            end += 1
        if end == len(glyphs):
            lines.append("".join(g[0] for g in glyphs[start:end]))
            break
        candidates = [c for c in range(start + 1, end + 1)
                      if glyphs[c][1] not in closing and glyphs[c - 1][1] not in opening
                      and "\u00a0" not in {glyphs[c][1], glyphs[c - 1][1]}
                      and not (latin.fullmatch(glyphs[c - 1][1]) and latin.fullmatch(glyphs[c][1]))]
        punct = [c for c in candidates if c - start >= (end - start) * 0.55 and glyphs[c - 1][1] in closing]
        spaces = [c for c in candidates if glyphs[c - 1][1].isspace() and glyphs[c - 1][1] != "\u00a0"]
        cut = (punct or spaces or candidates)[-1] if (punct or spaces or candidates) else start
        if cut == start:
            cut = max(start + 1, end)
            while cut < len(glyphs) and latin.fullmatch(glyphs[cut - 1][1]) and latin.fullmatch(glyphs[cut][1]):
                cut += 1
            token_width = sum(g[2] for g in glyphs[start:cut])
            fitted = scale_x * min(1.0, width / max(1.0, token_width)) * 0.97
            logger.warning("Overwide ASS token scaled to %.1f%% to fit %dpx", fitted, width)
            value = "".join(g[0] for g in glyphs[start:cut])
            factor = min(1.0, width / max(1.0, token_width)) * 0.97
            value = re.sub(r"\\fscx(\d+(?:\.\d+)?)",
                           lambda m: r"\fscx" + f"{float(m[1]) * factor:.2f}", value)
            lines.append(r"{\fscx" + f"{fitted:.2f}" + "}" + value + r"{\fscx" + f"{scale_x:.2f}" + "}")
        else:
            lines.append("".join(g[0] for g in glyphs[start:cut]))
        start = cut
    return lines


def auto_wrap_ass_file(
    input_file: str,
    output_file: Optional[str] = None,
    video_width: Optional[int] = None,
    video_height: Optional[int] = None,
) -> str:
    """
    Auto-wrap text in ASS file using accurate font rendering

    Args:
        input_file: Input ASS file path
        output_file: Output file path (overwrites input if None)
        video_width: Video width (overrides ASS settings if provided)
        video_height: Video height (not used, kept for compatibility)

    Returns:
        Output file path
    """
    if output_file is None:
        output_file = input_file

    with open(input_file, "r", encoding="utf-8") as f:
        ass_content = f.read()

    # 解析 ASS 文件信息
    ass_info = parse_ass_info(ass_content)

    if video_width is None:
        video_width = ass_info.video_width


    def process_dialogue_line(match):
        """处理每一行对话"""
        full_line = match.group(0)

        # 提取样式名称（Dialogue 行的第4个字段）
        style_pattern = r"Dialogue:[^,]*,[^,]*,[^,]*,([^,]*),"
        style_match = re.search(style_pattern, full_line)
        style_name = style_match.group(1).strip() if style_match else "Default"

        # 获取该样式对应的字体信息
        style = ass_info.get_style(style_name)
        text_part = match.group(1)
        fields = full_line.split(",", 9)
        left = int(fields[5] or 0) or style.margin_l
        right = int(fields[6] or 0) or style.margin_r
        safety = math.ceil(2 * style.outline + abs(style.shadow) + 8)
        max_text_width = video_width - left - right - safety

        # 使用实际字体渲染进行换行（考虑字符间距）
        wrapped_text = wrap_ass_text(
            text_part, max_text_width, style.font_name, style.font_size, style.spacing,
            bold=style.bold != 0, scale_x=style.scale_x, italic=style.italic != 0,
        )

        return ",".join(fields[:9]) + "," + wrapped_text

    # 匹配All对话行的文本部分（第10个字段）
    # Dialogue: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
    pattern = r"Dialogue:[^,]*(?:,[^,]*){8},(.*?)$"
    processed_content = re.sub(
        pattern, process_dialogue_line, ass_content, flags=re.MULTILINE
    )

    # 写入处理后的文件
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(processed_content)

    return output_file
