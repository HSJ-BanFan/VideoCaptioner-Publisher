"""synthesize command -- burn subtitles into video."""

import json
import math
from argparse import Namespace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Optional

from videocaptioner.cli import exit_codes as EXIT
from videocaptioner.cli import output
from videocaptioner.cli.config import get
from videocaptioner.cli.validators import validate_synthesize
from videocaptioner.core.subtitle.style_manager import (
    StyleMode,
    SubtitleStyle,
    available_style_names,
    load_style,
)

if TYPE_CHECKING:
    from videocaptioner.core.asr.asr_data import ASRData

EncodePreset = Literal[
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
]

# Quality presets: name -> (crf, ffmpeg preset)
_QUALITY_MAP: dict[str, tuple[int, EncodePreset]] = {
    "ultra": (18, "slow"),
    "high": (23, "medium"),
    "medium": (28, "medium"),
    "low": (32, "fast"),
}

def _resolve_style(config: dict, verbose: bool) -> tuple:
    """Resolve style settings from config.

    Returns (render_mode, ass_style_str, rounded_style_dict, font_file, style_obj).
    """
    render_mode = get(config, "synthesize.render_mode", "ass")
    style_name = get(config, "synthesize.style", "default")
    style_override_str = get(config, "synthesize.style_override", None)
    font_file = get(config, "synthesize.font_file", None)

    # Validate font_file
    if font_file and not Path(font_file).exists():
        output.error(f"Font file not found: {font_file}")
        return None, None, None, None, None

    # Parse --style-override JSON
    override_dict: dict = {}
    if style_override_str:
        try:
            override_dict = json.loads(style_override_str)
            if not isinstance(override_dict, dict):
                output.error("--style-override must be a JSON object, e.g. '{\"font_size\": 48}'")
                return None, None, None, None, None
        except json.JSONDecodeError as e:
            output.error(f"Invalid --style-override JSON: {e}")
            output.hint('Example: --style-override \'{"outline_color": "#ff0000", "font_size": 48}\'')
            return None, None, None, None, None

    # Load base style from preset
    style = load_style(style_name, mode=render_mode)
    if style is None:
        names = available_style_names()
        output.error(f"Style preset not found: '{style_name}'")
        if names:
            output.hint(f"Available presets: {', '.join(names)}")
        output.hint("Run 'videocaptioner style' to see all options")
        return None, None, None, None, None

    # Mode mismatch
    if render_mode == "rounded" and style.mode == StyleMode.ASS:
        output.warn(f"'{style.name}' is an ASS preset. Switching to default rounded style.")
        style = load_style("default", mode="rounded") or style
    elif render_mode == "ass" and style.mode == StyleMode.ROUNDED:
        output.warn(f"'{style.name}' is a rounded preset. Switching to default ASS style.")
        style = load_style("default", mode="ass") or style

    # Apply --style-override on top of base style
    if override_dict:
        # Auto-detect mode from override fields
        if any(k in override_dict for k in ("bg_color", "text_color", "corner_radius")):
            if render_mode == "ass":
                render_mode = "rounded"
                # Reload with rounded base if currently ASS
                if style.mode == StyleMode.ASS:
                    style = load_style("default", mode="rounded") or style
        base = style.to_json_dict()
        base.update(override_dict)
        style = SubtitleStyle.from_json(base)

    # Print final style config
    if verbose:
        final = style.to_json_dict()
        output.info(f"Render mode: {render_mode}")
        output.info(f"Style config: {json.dumps(final, ensure_ascii=False)}")

    # Build output
    if render_mode == "rounded":
        rounded_dict = style.to_rounded_dict()
        if font_file:
            rounded_dict["font_name"] = _get_font_family_name(font_file)
        return render_mode, "", rounded_dict, font_file, style

    # ASS mode
    ass_style = style.to_ass_string()
    if font_file:
        ass_style = _override_ass_font(ass_style, font_file, None)
    return render_mode, ass_style, None, font_file, style


def _get_font_family_name(font_path: str) -> str:
    """Read the font family name from a TTF/OTF file's name table."""
    try:
        from fontTools.ttLib import TTFont
        font = TTFont(font_path)
        name_table = font["name"]
        # nameID 1 = Font Family Name
        for record in name_table.names:
            if record.nameID == 1 and record.platformID in (0, 3):
                return str(record)
        # Fallback to any nameID 1
        for record in name_table.names:
            if record.nameID == 1:
                return str(record)
    except Exception:
        pass
    # Last resort: use filename without extension
    return Path(font_path).stem


def _override_ass_font(ass_style: str, font_file: Optional[str], font_size: Optional[int]) -> str:
    """Override font name/size in ASS style string."""
    font_name = _get_font_family_name(font_file) if font_file else None
    lines = ass_style.splitlines()
    result = []
    for line in lines:
        if line.startswith("Style:"):
            parts = line.split(",")
            if font_name and len(parts) > 1:
                parts[1] = font_name
            if font_size and len(parts) > 2:
                parts[2] = str(font_size)
            line = ",".join(parts)
        result.append(line)
    return "\n".join(result)


def _is_hwaccel_failure(error: Exception) -> bool:
    """Check whether *error* is related to hardware-accelerated encoding."""
    text = str(error).lower()
    return bool(getattr(error, "hardware", False)) or any(
        token in text for token in ("cuda", "hwaccel", "hardware", "nvenc")
    )


def _validate_subtitle_timeline(data: "ASRData") -> None:
    for index, cue in enumerate(data.segments, 1):
        start, end = cue.start_time, cue.end_time
        try:
            if not (math.isfinite(start) and math.isfinite(end)):
                raise ValueError("timestamps must be finite")
            if not 0 <= start < end:
                raise ValueError("expected 0 <= start < end")
        except (TypeError, ValueError, OverflowError) as e:
            raise ValueError(
                f"Invalid subtitle cue {index} (start={start!r}, end={end!r} ms): {e}"
            ) from e


def run(args: Namespace, config: dict) -> int:
    from videocaptioner.cli.config import _deep_merge
    from videocaptioner.cli.main import _build_cli_overrides

    config = _deep_merge(config, _build_cli_overrides(args))
    video_path = Path(args.video)
    subtitle_path = Path(args.subtitle)

    if not video_path.exists():
        output.error(f"Video file not found: {video_path}")
        return EXIT.FILE_NOT_FOUND
    if not subtitle_path.exists():
        output.error(f"Subtitle file not found: {subtitle_path}")
        return EXIT.FILE_NOT_FOUND

    from videocaptioner.cli.validators import validate_video_input
    err = validate_video_input(video_path)
    if err is not None:
        return err

    if not validate_synthesize(config):
        return EXIT.DEPENDENCY_MISSING

    subtitle_mode = get(config, "synthesize.subtitle_mode", "soft")
    quality = get(config, "synthesize.quality", "medium")
    quiet = getattr(args, "quiet", False)
    verbose = getattr(args, "verbose", False)
    use_hwaccel = not getattr(args, "no_hwaccel", False) and not get(
        config, "synthesize.no_hwaccel", False
    )

    crf, preset = _QUALITY_MAP.get(quality, (28, "medium"))
    soft = subtitle_mode == "soft"

    # Warn if user explicitly passed style options with soft mode
    style_arg = getattr(args, "style", None)
    override_arg = getattr(args, "style_override", None)
    render_arg = getattr(args, "render_mode", None)
    if soft and any([style_arg, override_arg, render_arg]):
        output.warn("Style options are ignored in soft subtitle mode (player controls rendering)")

    # Output path
    if args.output:
        output_path = args.output
    else:
        stem = video_path.stem
        suffix = "_captioned" if not soft else "_subtitled"
        output_path = str(video_path.with_stem(stem + suffix))

    # Check input != output
    if Path(output_path).resolve() == video_path.resolve():
        output.error("Output path is the same as input video. Use -o to specify a different output.")
        return EXIT.USAGE_ERROR

    try:
        from videocaptioner.core.asr.asr_data import ASRData

        asr_data = ASRData.from_subtitle_file(str(subtitle_path))
        _validate_subtitle_timeline(asr_data)
    except Exception as e:
        output.error(str(e))
        if verbose:
            import traceback
            traceback.print_exc()
        return EXIT.RUNTIME_ERROR

    # Create output parent directory if needed
    output_parent = Path(output_path).parent
    if str(output_parent) not in (".", ""):
        output_parent.mkdir(parents=True, exist_ok=True)

    if verbose:
        output.info(f"Mode: {'soft (embedded track)' if soft else 'hard (burned in)'}")
        output.info(f"Quality: {quality} (CRF={crf}, preset={preset})")

    progress = None if quiet else output.ProgressLine(f"Synthesizing video [{subtitle_mode}]").start()

    def progress_callback(*cb_args) -> None:
        if progress and cb_args:
            try:
                progress.update(int(float(cb_args[0])), f"Encoding [{subtitle_mode}]")
            except (ValueError, TypeError):
                pass

    try:
        if soft:
            # Soft subtitle: embed as track (no style control)
            import tempfile

            from videocaptioner.core.utils.video_utils import add_subtitles

            with tempfile.TemporaryDirectory() as temp_dir:
                soft_path = subtitle_path
                if subtitle_path.suffix.lower() == ".json":
                    from videocaptioner.cli.validators import resolve_layout

                    soft_path = Path(temp_dir) / "subtitle.srt"
                    asr_data.save(
                        str(soft_path), layout=resolve_layout(get(config, "synthesize.layout", "target-above"))
                    )
                add_subtitles(
                    input_file=str(video_path), subtitle_file=str(soft_path), output=output_path,
                    crf=crf, preset=preset, soft_subtitle=True, progress_callback=progress_callback,
                )
        else:
            # Hard subtitle: resolve style and render
            resolved = _resolve_style(config, verbose)
            mode, ass_style, rounded_style, font_file, _ = resolved
            if mode is None:
                if progress:
                    progress.fail("Style configuration error")
                return EXIT.USAGE_ERROR

            from videocaptioner.cli.validators import resolve_layout
            layout_str = get(config, "synthesize.layout", "target-above")
            layout = resolve_layout(layout_str)

            if mode == "rounded":
                from videocaptioner.core.subtitle.rounded_renderer import render_rounded_video
                render_rounded_video(
                    video_path=str(video_path),
                    asr_data=asr_data,
                    output_path=output_path,
                    rounded_style=rounded_style,
                    layout=layout,
                    crf=crf,
                    preset=preset,
                    progress_callback=progress_callback,
                )
            else:
                from videocaptioner.core.subtitle.ass_renderer import render_ass_video

                # Register custom font if provided
                if font_file:
                    _register_font(font_file)

                render_kwargs = {
                    "video_path": str(video_path),
                    "asr_data": asr_data,
                    "output_path": output_path,
                    "style_str": ass_style,
                    "layout": layout,
                    "crf": crf,
                    "preset": preset,
                    "progress_callback": progress_callback,
                    "use_hwaccel": use_hwaccel,
                }

                try:
                    render_ass_video(**render_kwargs)
                except Exception as e:
                    if use_hwaccel and _is_hwaccel_failure(e):
                        if verbose:
                            output.warn("Hardware acceleration failed; retrying on CPU")
                        render_kwargs["use_hwaccel"] = False
                        render_ass_video(**render_kwargs)
                    else:
                        raise

        if progress:
            progress.finish(f"Done -> {output_path}")
        if quiet:
            print(output_path)
        return EXIT.SUCCESS

    except Exception as e:
        msg = output.clean_error(str(e))
        if progress:
            progress.fail(msg)
        else:
            output.error(msg)
        if verbose:
            import traceback
            traceback.print_exc()
        return EXIT.RUNTIME_ERROR


def _register_font(font_file: str) -> None:
    """Copy custom font file to FONTS_PATH so FFmpeg can find it."""
    import shutil

    from videocaptioner.config import FONTS_PATH
    FONTS_PATH.mkdir(parents=True, exist_ok=True)
    dest = FONTS_PATH / Path(font_file).name
    if not dest.exists():
        shutil.copy(font_file, dest)
