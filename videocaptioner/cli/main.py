"""VideoCaptioner CLI — AI-powered video captioning from the command line.

Usage:
    videocaptioner <command> [options]

Commands:
    gui          Launch the desktop app
    transcribe   Transcribe audio/video to subtitles
    subtitle     Optimize and/or translate subtitle files
    dub          Generate dubbed audio/video from subtitles
    synthesize   Burn subtitles into video
    process      Full pipeline (transcribe → optimize → translate → synthesize)
    download     Download online video (YouTube, Bilibili, etc.)
    publish      Prepare, validate, upload, and reconcile Bilibili releases
    config       Manage configuration
"""

import argparse
import importlib
import sys
from pathlib import Path
from typing import List, Optional

from videocaptioner.cli import exit_codes as EXIT


def _configure_stdio() -> None:
    """Prefer UTF-8 CLI output, and never crash on legacy Windows encodings."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _add_llm_options(parser: argparse.ArgumentParser) -> None:
    """Add LLM-related options shared across commands."""
    group = parser.add_argument_group("LLM options")
    group.add_argument("--api-key", metavar="KEY",
                       help="LLM API key (or set OPENAI_API_KEY env var)")
    group.add_argument("--api-base", metavar="URL",
                       help="LLM API base URL (or set OPENAI_BASE_URL env var)")
    group.add_argument("--model", metavar="NAME", help="LLM model name (e.g. gpt-4o-mini)")


def _add_hidden_llm_options(parser: argparse.ArgumentParser) -> None:
    """Keep script-compatible LLM overrides without showing them in task-first help."""
    parser.add_argument("--api-key", metavar="KEY", help=argparse.SUPPRESS)
    parser.add_argument("--api-base", metavar="URL", help=argparse.SUPPRESS)
    parser.add_argument("--model", metavar="NAME", help=argparse.SUPPRESS)


def _add_output_options(parser: argparse.ArgumentParser) -> None:
    """Add output-related options."""
    group = parser.add_argument_group("Output options")
    group.add_argument("-o", "--output", metavar="PATH", help="Output file or directory path")
    group.add_argument(
        "--format",
        choices=["srt", "ass", "txt", "json"],
        help="Output subtitle format (default: srt)",
    )


def _add_style_options(parser: argparse.ArgumentParser) -> None:
    """Add subtitle style options (for hard subtitle mode)."""
    grp = parser.add_argument_group(
        "Subtitle style (--subtitle-mode hard only)",
        description="Style options only take effect with hard subtitles. "
                    "Soft subtitles are rendered by the video player.\n"
                    "Use 'videocaptioner style' to see available presets.",
    )
    grp.add_argument(
        "--render-mode",
        choices=["ass", "rounded"],
        help="Rendering mode (default: ass)\n"
             "  ass:     Traditional subtitle with outline/shadow (supports presets)\n"
             "  rounded: Modern rounded background boxes (customizable colors/size)",
    )
    grp.add_argument(
        "--style",
        metavar="NAME",
        help="Style preset name (default: default). "
             "Run 'videocaptioner style' to see options",
    )
    grp.add_argument(
        "--style-override",
        metavar="JSON",
        help='Inline JSON to override style fields, e.g. \'{"outline_color": "#ff0000", "font_size": 48}\'. '
             "Run 'videocaptioner style' to see available fields.",
    )
    grp.add_argument("--font-file", metavar="PATH", help="Custom font file (.ttf/.otf), overrides style font")


def _add_common_options(parser: argparse.ArgumentParser) -> None:
    """Add options common to all commands."""
    parser.add_argument("--config", metavar="FILE", help="Path to config file")
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    verbosity.add_argument("-q", "--quiet", action="store_true", help="Quiet mode (only output result path)")


def _add_audio_mix_options(parser) -> None:
    from videocaptioner.core.dubbing.models import AUDIO_MIX_PRESET_ALIASES, AUDIO_MIX_PRESETS
    parser.add_argument(
        "--audio-mix-preset", choices=sorted(AUDIO_MIX_PRESETS.keys() | AUDIO_MIX_PRESET_ALIASES.keys()),
        help="Audio balance: wilderness, balanced, subtle, clean, clean-tech (approved preview). Duck compresses the full original "
             "track; wilderness/balanced/subtle add an 1800 Hz vocal-presence dip, "
             "clean-tech uses the approved limiter recipe; no stem separation",
    )


def _add_parakeet_options(parser) -> None:
    group = parser.add_argument_group("Parakeet v3 (optional local ONNX backend)")
    group.add_argument("--parakeet-model-dir", metavar="DIR", help="Pinned community Parakeet v3 model directory")
    group.add_argument("--parakeet-device", choices=["cuda", "cpu"], help="Explicit execution device; no silent fallback")
    group.add_argument("--parakeet-cuda-lib-dir", metavar="DIR", help="Optional CUDA 12/cuDNN 9 DLL directory")
    group.add_argument("--parakeet-vad", action=argparse.BooleanOptionalAction, default=None,
                       help="Silero pause boundaries; retains all audio samples (default: enabled)")
    group.add_argument("--parakeet-vad-model", metavar="FILE", help="Local Silero VAD ONNX model")
    for option in ("vad-threshold", "vad-negative-threshold", "max-chunk-seconds", "min-chunk-seconds", "search-window-seconds"):
        group.add_argument("--parakeet-" + option, type=float)
    for option in ("min-silence-ms", "speech-padding-ms", "word-tail-ms", "cpu-threads"):
        group.add_argument("--parakeet-" + option, type=int)
    group.add_argument("--parakeet-report", metavar="FILE", help="Raw chunks/VAD/timing evidence JSON (default: beside output)")
    group.add_argument("--parakeet-profile", action="store_true", default=None, help="Record actual ONNX execution profiles")


def _build_transcribe_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "transcribe",
        help="Transcribe audio/video to subtitles",
        description="Convert audio or video files to subtitle files using ASR (Automatic Speech Recognition).",
    )
    p.add_argument("input", help="Audio or video file path")
    _add_common_options(p)
    _add_output_options(p)

    asr = p.add_argument_group("ASR options")
    asr.add_argument(
        "--asr",
        choices=["bijian", "jianying", "whisper-api", "whisper-cpp", "parakeet-v3"],
        help="ASR engine (default: bijian). "
             "bijian/jianying: free, no setup, Chinese & English only. "
             "For other languages use whisper-api or whisper-cpp",
    )
    asr.add_argument("--language", metavar="CODE",
                     help="Source language as ISO 639-1 code, or 'auto' (default: auto)")
    asr.add_argument("--word-timestamps", action="store_true",
                     help="Include word-level timestamps (for subtitle splitting)")
    asr.add_argument("--whisper-api-key", metavar="KEY",
                     help="Whisper API key (for --asr whisper-api)")
    asr.add_argument("--whisper-api-base", metavar="URL",
                     help="Whisper API base URL")

    asr.add_argument("--whisper-model", metavar="NAME",
                     help="Model name for whisper-api (default: whisper-1) "
                          "or whisper-cpp (default: large-v2)")

    # Advanced options (configurable via 'config set', hidden from --help)
    for arg in ["--fw-model", "--fw-device", "--fw-vad-method", "--fw-prompt", "--whisper-prompt"]:
        p.add_argument(arg, help=argparse.SUPPRESS)
    p.add_argument("--fw-vad-threshold", type=float, help=argparse.SUPPRESS)
    p.add_argument("--fw-voice-extraction", action="store_true", help=argparse.SUPPRESS)
    _add_parakeet_options(p)

    p.set_defaults(func=_run_transcribe)


def _build_gui_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "gui",
        help="Launch the desktop app",
        description="Launch the VideoCaptioner desktop app.",
    )
    p.set_defaults(func=_run_gui)


def _build_subtitle_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "subtitle",
        help="Optimize and/or translate subtitles",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Process subtitle files with up to 3 steps:\n"
            "  1. Split — Segment word timestamps into natural spoken phrases\n"
            "  2. Optimize — Fix ASR errors, punctuation, formatting (LLM, enabled by default)\n"
            "  3. Translate — Translate to another language (LLM, Bing, or Google)\n\n"
            "By default, semantic phrase splitting and LLM optimization are enabled while translation is disabled.\n"
            "Use --no-optimize to skip LLM polish, and --translator or --target-language to enable translation.\n"
            "Bing and Google translators are free, LLM requires an API key."
        ),
    )
    p.add_argument("input", help="Subtitle file path (.srt, .ass, .vtt)")
    _add_common_options(p)

    llm = p.add_argument_group("LLM options")
    llm.add_argument("--api-key", metavar="KEY",
                     help="LLM API key (or set OPENAI_API_KEY env var)")
    llm.add_argument("--api-base", metavar="URL",
                     help="LLM API base URL (or set OPENAI_BASE_URL env var)")
    llm.add_argument("--model", metavar="NAME", help="LLM model name (e.g. gpt-4o-mini)")

    _add_output_options(p)

    proc = p.add_argument_group("Processing options")
    proc.add_argument("--optimize", action="store_true", help="Enable LLM subtitle optimization (enabled by default)")
    proc.add_argument("--no-optimize", action="store_true", help="Skip LLM subtitle optimization")
    proc.add_argument("--no-translate", action="store_true", help="Skip translation")
    proc.add_argument("--no-pacing-hint", action="store_true", help=argparse.SUPPRESS)
    proc.add_argument("--no-split", action="store_true", help="Skip subtitle re-segmentation")
    proc.add_argument("--display-split", action="store_true",
                      help="Split long translated sentences for display (for subtitle-only export without dubbing)")
    proc.add_argument("--decouple-utterance-display", action="store_true",
                      help="Opt-in L3+L4 decoupled semantic utterances and conserved bilingual display cues (schema_version=2 JSON)")

    trans = p.add_argument_group("Translation options")
    trans.add_argument(
        "--translator",
        choices=["llm", "bing", "google"],
        help="Translation service (default: bing). bing and google are free",
    )
    trans.add_argument(
        "--target-language",
        metavar="CODE",
        help="Target language as BCP 47 code, e.g. zh-Hans, en, ja (default: zh-Hans)",
    )
    trans.add_argument("--reflect", action="store_true",
                       help="Enable reflective translation (LLM only, higher quality)")
    trans.add_argument("--glossary", metavar="FILE",
                       help="Persistent domain glossary file (.csv, .txt, .json, .toml)")
    trans.add_argument("--metadata-file", metavar="FILE",
                       help="Video metadata JSON file (e.g. yt-dlp .info.json) for title/description/chapters")
    trans.add_argument("--context-file", metavar="FILE",
                       help="Pre-generated video context bundle (.context.json); skips automatic chapter scan")
    trans.add_argument("--no-auto-glossary", action="store_true",
                       help="Disable automatic chapter context and glossary scan")

    sub = p.add_argument_group("Subtitle options")
    sub.add_argument("--max-cjk", type=int, metavar="N", help="Max characters per line for CJK text (default: 26)")
    sub.add_argument("--max-english", type=int, metavar="N", help="Max words per line for English text (default: 20)")
    sub.add_argument("--prompt", metavar="TEXT", help="Custom prompt for LLM optimization/translation")
    sub.add_argument("--thread-num", type=int, metavar="N", help="Number of concurrent threads (default: 4)")
    sub.add_argument("--batch-size", type=int, metavar="N", help="Batch size for processing (default: 20)")

    layout = p.add_argument_group("Layout options")
    layout.add_argument(
        "--layout",
        choices=["target-above", "source-above", "target-only", "source-only"],
        help="Subtitle layout for bilingual output (default: target-above)",
    )

    # Hidden: --prompt-file (use --prompt instead) and advanced V1.3 tuning flags
    p.add_argument("--prompt-file", metavar="FILE", help=argparse.SUPPRESS)
    p.add_argument("--sentence-first", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--legacy-split", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--chapter-minutes", type=int, metavar="N", help=argparse.SUPPRESS)
    p.add_argument("--no-echo-anchoring", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--no-targeted-repair", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--max-repair-ratio", type=float, metavar="R", help=argparse.SUPPRESS)
    p.add_argument("--display-max-cjk", type=int, metavar="N", help=argparse.SUPPRESS)

    p.set_defaults(func=_run_subtitle)


def _build_synthesize_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "synthesize",
        help="Burn subtitles into video",
        description="Combine a video file with a subtitle file — either as soft subtitles (embedded track) or hard subtitles (burned in).",
    )
    p.add_argument("video", help="Input video file path")
    _add_common_options(p)

    req = p.add_argument_group("Required")
    req.add_argument("-s", "--subtitle", required=True, metavar="FILE", help="Subtitle file path (.srt, .ass, .json)")

    opt = p.add_argument_group("Synthesis options")
    opt.add_argument(
        "--subtitle-mode",
        choices=["soft", "hard"],
        help="Subtitle embedding mode (default: soft)\n"
             "  soft: Embedded as a selectable subtitle track\n"
             "  hard: Burned into video frames permanently",
    )
    opt.add_argument(
        "--quality",
        choices=["ultra", "high", "medium", "low"],
        help="Video quality (default: medium)\n"
             "  ultra:  CRF 18, slow preset — best quality, largest file\n"
             "  high:   CRF 23, medium preset\n"
             "  medium: CRF 28, medium preset — balanced\n"
             "  low:    CRF 32, fast preset — smallest file",
    )
    opt.add_argument(
        "--no-hwaccel",
        action="store_true",
        help="Disable hardware acceleration and render on CPU",
    )
    opt.add_argument(
        "--layout",
        choices=["target-above", "source-above", "target-only", "source-only"],
        help="Subtitle layout for bilingual output (default: target-above)",
    )

    _add_style_options(p)
    p.add_argument("-o", "--output", metavar="PATH", help="Output video file path")

    p.set_defaults(func=_run_synthesize)


def _build_dub_parser(subparsers) -> None:
    from videocaptioner.core.dubbing.presets import available_dubbing_presets

    p = subparsers.add_parser(
        "dub",
        help="Generate dubbed audio or video from subtitles",
        description=(
            "Generate a timed dubbing track from SRT/ASS/VTT/JSON subtitles. "
            "Speaker labels may be embedded as '[Alice] text' or 'Alice: text'."
        ),
    )
    p.add_argument("subtitle", help="Subtitle file path (.srt, .ass, .vtt, .json)")
    _add_common_options(p)

    p.add_argument("--video", metavar="FILE", help="Optional video file to mux with dubbed audio")
    p.add_argument("-o", "--output", metavar="PATH", help="Output audio/video path")
    p.add_argument("--audio-output", metavar="PATH", help="Output dubbed audio path")

    tts = p.add_argument_group("Dubbing options")
    tts.add_argument("--preset", dest="dub_preset", choices=available_dubbing_presets(), help="Voice preset")
    p.add_argument("--dub-preset", dest="dub_preset", choices=available_dubbing_presets(), help=argparse.SUPPRESS)
    tts.add_argument("--tts-api-key", metavar="KEY", help="TTS API key for SiliconFlow/Gemini. Edge does not need one")
    tts.add_argument("--voice", metavar="VOICE", help="Default voice, e.g. anna, Kore, xiaoxiao")
    tts.add_argument("--speak", dest="text_track", choices=["auto", "first", "second"], help="Subtitle line to speak for bilingual subtitles")
    p.add_argument("--text-track", dest="text_track", choices=["auto", "first", "second", "source", "target", "original", "translated"], help=argparse.SUPPRESS)
    tts.add_argument("--timing", choices=["balanced", "strict", "natural", "none"], help="Timing strategy")
    tts.add_argument("--scheduler", choices=["legacy", "global_qp"], help="Timing scheduler (default: legacy)")
    pilot_group = tts.add_mutually_exclusive_group()
    pilot_group.add_argument(
        "--pilot-speed-calibration",
        dest="pilot_speed_calibration",
        action="store_true",
        help="Calibrate base TTS speed from a deterministic pilot sample",
    )
    pilot_group.add_argument(
        "--no-pilot-speed-calibration",
        dest="pilot_speed_calibration",
        action="store_false",
        help="Disable pilot base-speed calibration",
    )
    p.set_defaults(pilot_speed_calibration=None)
    pause_group = tts.add_mutually_exclusive_group()
    pause_group.add_argument(
        "--pause-aware-grouping",
        dest="pause_aware_grouping",
        action="store_true",
        help="Refine source silence and barrier phrase groups using acoustic pauses",
    )
    pause_group.add_argument(
        "--no-pause-aware-grouping",
        dest="pause_aware_grouping",
        action="store_false",
        help="Disable pause-aware source timing and grouping",
    )
    p.set_defaults(pause_aware_grouping=None)
    tts.add_argument(
        "--pause-vad-model",
        metavar="FILE",
        help="Optional Silero VAD ONNX model for pause-aware timing",
    )
    tts.add_argument(
        "--source-audio",
        metavar="FILE",
        help="Read-only source audio/video for pause-aware VAD without muxing",
    )
    tts.add_argument(
        "--soft-max-speed",
        type=float,
        metavar="N",
        help="Soft QP speed ceiling; rare outliers may use the hard max speed",
    )
    tts.add_argument("--adapt-length", dest="rewrite_too_long", action="store_true", help="Shorten lines that are too long for their subtitle slot")
    p.add_argument("--rewrite-too-long", dest="rewrite_too_long", action="store_true", help=argparse.SUPPRESS)
    tts.add_argument("--audio-mode", choices=["replace", "mix", "duck"], help="How to handle original video audio")
    _add_audio_mix_options(tts)

    speaker = p.add_argument_group("Speaker options")
    speaker.add_argument(
        "--speaker-voice",
        action="append",
        default=[],
        metavar="NAME=VOICE",
        help="Map subtitle speaker to a voice; repeatable",
    )
    speaker.add_argument(
        "--speaker-style",
        action="append",
        default=[],
        metavar="NAME=PROMPT",
        help=argparse.SUPPRESS,
    )
    speaker.add_argument(
        "--speaker-clone",
        action="append",
        default=[],
        metavar="NAME=AUDIO|TEXT",
        help="Map speaker to SiliconFlow clone reference audio and exact transcript; repeatable",
    )
    speaker.add_argument("--clone-audio", metavar="FILE", help="Default speaker clone reference audio")
    speaker.add_argument("--clone-text", metavar="TEXT", help="Exact transcript for --clone-audio")

    # Hidden advanced/provider options. They remain available for scripts and debugging.
    p.add_argument("--provider", choices=["siliconflow", "gemini", "edge"], help=argparse.SUPPRESS)
    p.add_argument("--tts-api-base", metavar="URL", help=argparse.SUPPRESS)
    p.add_argument("--tts-model", metavar="NAME", help=argparse.SUPPRESS)
    p.add_argument("--style-prompt", metavar="TEXT", help=argparse.SUPPRESS)
    p.add_argument("--tts-workers", type=int, metavar="N", help=argparse.SUPPRESS)
    p.add_argument("--sample-rate", type=int, metavar="HZ", help=argparse.SUPPRESS)
    p.add_argument("--speed", type=float, metavar="N", help=argparse.SUPPRESS)
    p.add_argument("--gain", type=float, metavar="DB", help=argparse.SUPPRESS)
    p.add_argument("--fit-mode", choices=["tempo", "none"], help=argparse.SUPPRESS)
    p.add_argument("--max-speed", type=float, metavar="N", help=argparse.SUPPRESS)
    p.add_argument("--target-padding-ms", type=int, metavar="MS", help=argparse.SUPPRESS)
    p.add_argument("--rewrite-threshold", type=float, metavar="N", help=argparse.SUPPRESS)
    p.add_argument("--mix-original-audio", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--original-volume", "--original-audio-volume", dest="original_audio_volume", type=float,
                   metavar="N", help="Explicit original gain; overrides the audio mix preset weight")
    p.add_argument("--dubbed-volume", "--dubbed-audio-volume", dest="dubbed_audio_volume", type=float,
                   metavar="N", help="Explicit dub gain; overrides the audio mix preset weight")
    p.add_argument("--display-max-cjk", type=int, metavar="N", help=argparse.SUPPRESS)

    _add_hidden_llm_options(p)
    p.set_defaults(func=_run_dub)
    p.add_argument("--no-native-rate", action="store_true", help=argparse.SUPPRESS)


def _build_process_parser(subparsers) -> None:
    from videocaptioner.core.dubbing.presets import available_dubbing_presets
    from videocaptioner.core.production.modes import available_production_modes

    p = subparsers.add_parser(
        "process",
        help="Full pipeline: transcribe → optimize → translate → synthesize",
        description="Run the complete captioning pipeline on a video or audio file. "
                    "Equivalent to running transcribe, subtitle, and synthesize in sequence.",
    )
    p.add_argument("input", help="Video or audio file path")
    _add_common_options(p)
    _add_llm_options(p)
    _add_output_options(p)

    pipe = p.add_argument_group("Pipeline options")
    pipe.add_argument("--mode", choices=available_production_modes(),
                      help="Opt-in production recipe; explicit flags override recipe defaults")
    _add_audio_mix_options(pipe)
    pipe.add_argument("--optimize", action="store_true", help="Enable AI subtitle polish (enabled by default)")
    pipe.add_argument("--no-optimize", action="store_true", help="Skip AI subtitle polish")
    pipe.add_argument("--no-translate", action="store_true", help="Skip translation")
    pipe.add_argument("--no-pacing-hint", action="store_true", help=argparse.SUPPRESS)
    pipe.add_argument("--no-split", action="store_true", help="Skip subtitle re-segmentation")
    pipe.add_argument("--display-split", action="store_true",
                      help="Split long translated sentences for display (ignored when --dub is active)")
    pipe.add_argument("--decouple-utterance-display", action="store_true",
                      help="Opt-in L3+L4 decoupled semantic utterances and conserved bilingual display cues (schema_version=2 JSON)")
    pipe.add_argument("--no-synthesize", action="store_true", help="Skip video synthesis (output subtitles only)")
    pipe.add_argument("--dub", action="store_true", help="Generate dubbed audio/video after subtitle processing")
    pipe.add_argument("--dub-only", action="store_true", help="Output only the dubbed result, skipping subtitle burn/embedding")

    pipe.add_argument("--source-review", metavar="FILE",
                      help="Verified author-caption review JSON; otherwise use configured ASR")
    pipe.add_argument("--asr", choices=["bijian", "jianying", "whisper-api", "whisper-cpp", "parakeet-v3"],
                      help="ASR engine (default: bijian)")
    pipe.add_argument("--language", metavar="CODE",
                      help="Source language as ISO 639-1 code, or 'auto' (default: auto)")
    _add_parakeet_options(p)
    pipe.add_argument("--whisper-api-key", metavar="KEY", help="Whisper API key (for --asr whisper-api)")
    pipe.add_argument("--translator", choices=["llm", "bing", "google"],
                      help="Translation service (default: bing). bing and google are free")
    pipe.add_argument("--to", dest="target_language", metavar="CODE", help="Target language BCP 47 code")
    p.add_argument("--target-language", dest="target_language", metavar="CODE", help=argparse.SUPPRESS)
    pipe.add_argument("--reflect", action="store_true", help="Reflective translation (LLM only)")
    pipe.add_argument("--glossary", metavar="FILE",
                      help="Persistent domain glossary file (.csv, .txt, .json, .toml)")
    pipe.add_argument("--metadata-file", metavar="FILE",
                      help="Video metadata JSON file (e.g. yt-dlp .info.json)")
    pipe.add_argument("--context-file", metavar="FILE",
                      help="Pre-generated video context bundle (.context.json); skips automatic chapter scan")
    pipe.add_argument("--no-auto-glossary", action="store_true",
                      help="Disable automatic chapter context and glossary scan")
    pipe.add_argument("--quality", choices=["ultra", "high", "medium", "low"], help="Video quality (default: medium)")
    pipe.add_argument("--subtitle-mode", choices=["soft", "hard"], help="Subtitle mode (default: soft)")
    pipe.add_argument("--layout", choices=["target-above", "source-above", "target-only", "source-only"],
                      help="Subtitle layout (default: target-above)")
    pipe.add_argument("--preset", dest="dub_preset", choices=available_dubbing_presets(), help="Dubbing voice preset")
    p.add_argument("--dub-preset", dest="dub_preset", choices=available_dubbing_presets(), help=argparse.SUPPRESS)
    pipe.add_argument("--tts-api-key", metavar="KEY", help="Dubbing TTS API key for SiliconFlow/Gemini")
    pipe.add_argument("--voice", metavar="VOICE", help="Default dubbing voice")
    pipe.add_argument("--timing", choices=["balanced", "strict", "natural", "none"], help="Dubbing timing strategy")
    pipe.add_argument("--adapt-length", dest="rewrite_too_long", action="store_true", help="Shorten lines that are too long for their subtitle slot")
    pipe.add_argument("--audio-mode", choices=["replace", "mix", "duck"], help="How to handle original video audio")
    pipe.add_argument("--speaker-voice", action="append", default=[], metavar="NAME=VOICE",
                      help="Map subtitle speaker to a voice; repeatable")
    pipe.add_argument("--speaker-clone", action="append", default=[], metavar="NAME=AUDIO|TEXT",
                      help="Map speaker to clone reference audio and transcript; repeatable")
    pipe.add_argument("--clone-audio", metavar="FILE", help="Default speaker clone reference audio")
    pipe.add_argument("--clone-text", metavar="TEXT", help="Exact transcript for --clone-audio")
    # Hidden options
    p.add_argument("--prompt-file", metavar="FILE", help=argparse.SUPPRESS)
    p.add_argument("--prompt", metavar="TEXT", help=argparse.SUPPRESS)
    p.add_argument("--thread-num", type=int, metavar="N", help=argparse.SUPPRESS)
    p.add_argument("--batch-size", type=int, metavar="N", help=argparse.SUPPRESS)
    p.add_argument("--whisper-api-base", help=argparse.SUPPRESS)
    p.add_argument("--whisper-model", help=argparse.SUPPRESS)
    p.add_argument("--dub-provider", choices=["siliconflow", "gemini", "edge"], help=argparse.SUPPRESS)
    p.add_argument("--tts-api-base", metavar="URL", help=argparse.SUPPRESS)
    p.add_argument("--tts-model", metavar="NAME", help=argparse.SUPPRESS)
    p.add_argument("--style-prompt", metavar="TEXT", help=argparse.SUPPRESS)
    p.add_argument("--tts-workers", type=int, metavar="N", help=argparse.SUPPRESS)
    p.add_argument("--speaker-style", action="append", default=[], metavar="NAME=PROMPT", help=argparse.SUPPRESS)
    p.add_argument("--fit-mode", choices=["tempo", "none"], help=argparse.SUPPRESS)
    p.add_argument("--max-speed", type=float, metavar="N", help=argparse.SUPPRESS)
    p.add_argument("--mix-original-audio", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--rewrite-too-long", dest="rewrite_too_long", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--sentence-first", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--legacy-split", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--chapter-minutes", type=int, metavar="N", help=argparse.SUPPRESS)
    p.add_argument("--no-echo-anchoring", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--no-targeted-repair", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--max-repair-ratio", type=float, metavar="R", help=argparse.SUPPRESS)
    p.add_argument("--display-max-cjk", type=int, metavar="N", help=argparse.SUPPRESS)

    _add_style_options(p)

    p.set_defaults(func=_run_process)
    p.add_argument("--no-native-rate", action="store_true", help=argparse.SUPPRESS)


def _build_style_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "style",
        help="List subtitle style presets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Show all available subtitle style presets with their configurations.\n\n"
                    "Two rendering modes are supported:\n"
                    "  ass:     Traditional subtitle with outline/shadow\n"
                    "  rounded: Modern rounded background boxes\n\n"
                    "Use --style <name> in synthesize/process to apply a preset.\n"
                    "Use --style-override '{...}' to customize fields inline.",
    )
    p.set_defaults(func=_run_style, style_action="list")
    actions = p.add_subparsers(dest="style_action")
    actions.add_parser("list", help="List built-in styles")
    show = actions.add_parser("show", help="Show one style as JSON")
    show.add_argument("name", help="Style name, e.g. bilingual-clean or bilingual-bar")


def _build_download_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "download",
        help="Download online video (YouTube, Bilibili, etc.)",
        description="Download video with public metadata and a cover thumbnail from sites supported by yt-dlp.",
    )
    p.add_argument("url", help="Video URL")
    _add_common_options(p)
    p.add_argument("-o", "--output", metavar="DIR", help="Output directory (default: current directory)")
    p.add_argument("-f", "--format", metavar="FORMAT", help="yt-dlp format selector (default: bestvideo+bestaudio/best)")
    p.add_argument("--cookies-from-browser", metavar="BROWSER", help="Pass browser cookies to yt-dlp (e.g. firefox, chrome, edge)")
    p.add_argument("--proxy", metavar="URL", help="Proxy URL passed to yt-dlp, e.g. http://127.0.0.1:7897")
    p.add_argument("--manual-subtitles", action="store_true",
                   help="Download original-language manual candidates only; review required before production")
    p.set_defaults(func=_run_download)
    p.add_argument("--no-metadata", action="store_true", help="Skip the same-stem .info.json metadata sidecar")
    p.add_argument("--no-thumbnail", action="store_true", help="Skip the cover thumbnail (JPEG with FFmpeg; raw image otherwise)")


def _build_caption_source_parser(subparsers) -> None:
    p = subparsers.add_parser("caption-source", help="Review/select production captions (author or ASR)")
    actions = p.add_subparsers(dest="source_action", required=True)
    review = actions.add_parser("review", help="Record a completed author-caption quality review")
    review.add_argument("media")
    review.add_argument("subtitle")
    review.add_argument("--language", required=True)
    review.add_argument("--authorship-evidence", required=True)
    review.add_argument("--quality-evidence", required=True)
    review.add_argument("-o", "--output")
    select = actions.add_parser("select", help="Validate review; select author subtitle or ASR")
    select.add_argument("media")
    select.add_argument("--source-review")
    select.add_argument("--language")
    p.set_defaults(func=_run_caption_source)


def _run_caption_source(args) -> int:
    import json

    from videocaptioner.core.caption_source import select_caption_source, write_author_review
    if args.source_action == "review":
        path = write_author_review(
            Path(args.media), Path(args.subtitle), language=args.language,
            authorship_evidence=args.authorship_evidence, quality_evidence=args.quality_evidence,
            output=Path(args.output) if args.output else None,
        )
        print(json.dumps({"review": str(path)}, ensure_ascii=False))
    else:
        source = select_caption_source(Path(args.media),
                                       Path(args.source_review) if args.source_review else None,
                                       language=args.language)
        print(json.dumps({"source_type": source.kind,
                          "subtitle": str(source.subtitle) if source.subtitle else None,
                          "reason": source.reason}, ensure_ascii=False))
    return EXIT.SUCCESS


def _build_config_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "config",
        help="Manage configuration",
        description="View, edit, and manage VideoCaptioner configuration.",
    )
    config_sub = p.add_subparsers(dest="config_action", metavar="action")

    config_sub.add_parser("show", help="Display current configuration")
    config_sub.add_parser("path", help="Show config file path")
    init_p = config_sub.add_parser(
        "init",
        help="Create an onboarding config file",
        description=(
            "Create a VideoCaptioner config file. By default this starts an interactive setup. "
            "Use --non-interactive for Agent/CI-friendly setup."
        ),
    )
    init_p.add_argument("--non-interactive", action="store_true", help="Write config without prompts")
    init_p.add_argument("--force", action="store_true", help="Overwrite existing config file")
    init_p.add_argument("--print-template", action="store_true", help="Print a commented template instead of writing")
    init_p.add_argument("--profile", choices=["basic", "dubbing"], default="basic", help="Configuration profile")
    init_p.add_argument("--llm-api-key", metavar="KEY", help="LLM API key")
    init_p.add_argument("--llm-api-base", metavar="URL", help="LLM API base URL")
    init_p.add_argument("--llm-model", metavar="NAME", help="LLM model")
    init_p.add_argument("--asr", choices=["bijian", "jianying", "whisper-api", "whisper-cpp", "parakeet-v3"], help="Default ASR engine")
    init_p.add_argument("--translator", choices=["llm", "bing", "google"], help="Default translation service")
    init_p.add_argument("--target-language", "--to", dest="target_language", metavar="CODE", help=argparse.SUPPRESS)
    init_p.add_argument("--no-optimize", action="store_true", help="Disable AI subtitle polish by default")
    init_p.add_argument("--no-split", action="store_true", help="Disable subtitle re-segmentation by default")
    init_p.add_argument("--tts-api-key", metavar="KEY", help="Dubbing TTS API key for SiliconFlow/Gemini")
    init_p.add_argument("--dub-preset", "--preset", dest="dub_preset", help="Dubbing voice preset")
    init_p.add_argument("--voice", metavar="VOICE", help="Default dubbing voice")
    init_p.add_argument("--timing", choices=["balanced", "strict", "natural", "none"], help="Dubbing timing strategy")
    init_p.add_argument("--audio-mode", choices=["replace", "mix", "duck"], help="Original audio handling for dubbing")
    config_sub.add_parser("edit", help="Open config file in $EDITOR")

    set_p = config_sub.add_parser("set", help="Set a configuration value")
    set_p.add_argument("key", help="Config key in dotted notation (e.g. llm.api_key)")
    set_p.add_argument("value", help="Value to set")

    get_p = config_sub.add_parser("get", help="Get a configuration value")
    get_p.add_argument("key", help="Config key in dotted notation")

    p.set_defaults(func=_run_config)


def _build_doctor_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "doctor",
        help="Diagnose dependencies and configuration",
        description="Check local tools, config, and common workflow readiness.",
    )
    _add_common_options(p)
    p.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p.add_argument("--check-api", action="store_true", help="Also perform lightweight provider API checks")
    p.set_defaults(func=_run_doctor)


def _build_publish_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "publish",
        help="Prepare, validate, upload, and reconcile Bilibili releases",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "CLI-only, agent-first Bilibili publishing workflow.\n\n"
            "All publish subcommands emit machine-readable JSON on stdout and diagnostics on stderr.\n"
            "Uploads default to dry-run; pass --exec for a private upload (is_only_self=1) and\n"
            "separately pass --confirm-public for public visibility (is_only_self=0)."
        ),
    )
    pub_sub = p.add_subparsers(dest="publish_action", metavar="action")

    init_p = pub_sub.add_parser(
        "init",
        help="Create an editable publish_plan.json from a finished video",
        description="Scaffold publish_plan.json directly from a local video file and optional metadata JSON.",
    )
    init_p.add_argument("video", help="Finished local video file (.mp4, .mkv, .flv, .mov, .webm)")
    _add_common_options(init_p)
    init_p.add_argument("-o", "--output", metavar="DIR", help="Release workspace directory")
    init_p.add_argument("--plan", metavar="FILE", help="Explicit output path for publish_plan.json")
    init_p.add_argument("--metadata-file", metavar="FILE", help="Metadata JSON; defaults to the video's exact-stem .info.json")
    init_p.add_argument("--cover", metavar="FILE", help="Cover image; defaults to the video's exact-stem .jpg/.jpeg/.png/.webp")
    init_p.add_argument("--title", metavar="TEXT", help="Override release title (max 80 chars)")
    init_p.add_argument("--desc", metavar="TEXT", help="Override release description (max 2000 chars)")
    init_p.add_argument("--source", metavar="URL", help="Source URL for reprints (copyright=2)")
    init_p.add_argument("--copyright", type=int, choices=[1, 2], help="1=original, 2=reprint")
    init_p.add_argument("--tid", type=int, metavar="ID", help="Bilibili partition tid (default: 171)")
    init_p.add_argument("--tags", metavar="CSV", help="Comma-separated tags (1-10 tags)")
    init_p.add_argument("--force", action="store_true", help="Overwrite existing publish_plan.json")
    init_p.add_argument("--json", action="store_true", help="Emit JSON on stdout (default for publish)")

    val_p = pub_sub.add_parser(
        "validate",
        help="Validate publish_plan.json and local media offline",
        description="Run deterministic offline checks on publish_plan.json, media assets, and receipt state.",
    )
    val_p.add_argument("target", help="Path to publish_plan.json or release workspace directory")
    _add_common_options(val_p)
    val_p.add_argument("--allowed-tids", metavar="CSV", help="Optional comma-separated allowlist of permitted tid values")
    val_p.add_argument("--json", action="store_true", help="Emit JSON on stdout (default for publish)")

    up_p = pub_sub.add_parser(
        "upload",
        help="Dry-run or execute a gated Bilibili upload via biliup-cli",
        description=(
            "Validate and dry-run a Bilibili upload by default. Pass --exec to perform a live private upload "
            "(is_only_self=1), and separately pass --confirm-public for public visibility (is_only_self=0)."
        ),
    )
    up_p.add_argument("target", help="Path to publish_plan.json or release workspace directory")
    _add_common_options(up_p)
    up_p.add_argument("--cookie-file", metavar="FILE", help="External biliup cookie JSON file (never read or printed)")
    up_p.add_argument("--exec", action="store_true", help="Authorize executing the remote biliup upload")
    up_p.add_argument("--confirm-public", action="store_true", help="Authorize public visibility (is_only_self=0)")
    up_p.add_argument(
        "--allow-retry",
        action="store_true",
        help="Explicitly authorize retrying after an uncertain receipt (only after confirming in Creator Center)",
    )
    up_p.add_argument("--line", metavar="LINE", help="Optional biliup upload line")
    up_p.add_argument("--limit", type=int, metavar="N", help="Optional biliup upload concurrency limit")
    up_p.add_argument("--proxy", metavar="URL", help="Optional proxy URL passed to biliup")
    up_p.add_argument("--biliup-bin", metavar="PATH", help="Path to biliup executable (default: biliup)")
    up_p.add_argument("--allowed-tids", metavar="CSV", help="Optional comma-separated allowlist of permitted tid values")
    up_p.add_argument("--json", action="store_true", help="Emit JSON on stdout (default for publish)")

    rec_p = pub_sub.add_parser(
        "reconcile",
        help="Reconcile an uncertain upload receipt against Bilibili remote readback",
        description="Query biliup list/show using the original attempt metadata recorded in publish_receipt.json.",
    )
    rec_p.add_argument("target", help="Path to publish_plan.json or release workspace directory")
    _add_common_options(rec_p)
    rec_p.add_argument("--cookie-file", metavar="FILE", help="External biliup cookie JSON file")
    rec_p.add_argument("--dry-run", action="store_true", help="Show the reconciliation query without calling biliup")
    rec_p.add_argument(
        "--force-account",
        action="store_true",
        help="Allow reconciling when the cookie file path differs from the original attempt reference",
    )
    rec_p.add_argument("--proxy", metavar="URL", help="Optional proxy URL passed to biliup")
    rec_p.add_argument("--biliup-bin", metavar="PATH", help="Path to biliup executable (default: biliup)")
    rec_p.add_argument("--json", action="store_true", help="Emit JSON on stdout (default for publish)")

    st_p = pub_sub.add_parser(
        "status",
        help="Inspect local publish plan and receipt state offline",
        description="Show plan digest, video SHA-256, and receipt status without network or credential access.",
    )
    st_p.add_argument("target", help="Path to publish_plan.json or release workspace directory")
    _add_common_options(st_p)
    st_p.add_argument("--json", action="store_true", help="Emit JSON on stdout (default for publish)")

    follow_p = pub_sub.add_parser("followup", help="Verify public archive and an optional pinned directory in one bounded tick")
    follow_p.add_argument("target", help="Publish plan or release workspace directory")
    _add_common_options(follow_p)
    follow_p.add_argument("--cookie-file", metavar="FILE", help="Original upload account reference")
    follow_p.add_argument("--exec", action="store_true", help="Execute authorized followup; defaults to offline dry-run")
    follow_p.add_argument("--confirm-public", action="store_true", help="Authorize public comment writes")
    follow_p.add_argument("--once", action="store_true", help="One bounded tick (always the default)")
    follow_p.add_argument("--budget-seconds", type=float, default=30, help="Total call budget, at most 60 seconds")
    follow_p.add_argument("--json", action="store_true", help="Emit JSON (default)")

    p.set_defaults(func=_run_publish)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="videocaptioner",
        description="AI-powered video captioning — transcribe speech, optimize and translate subtitles, "
                    "then burn them into video with customizable styles (ASS or rounded background).",
        epilog="Run 'videocaptioner <command> --help' for details on each command.",
    )
    parser.add_argument("--version", action="version", version=_get_version())

    subparsers = parser.add_subparsers(dest="command", metavar="command")

    _build_transcribe_parser(subparsers)
    _build_gui_parser(subparsers)
    _build_subtitle_parser(subparsers)
    _build_dub_parser(subparsers)
    _build_synthesize_parser(subparsers)
    _build_process_parser(subparsers)
    _build_download_parser(subparsers)
    _build_caption_source_parser(subparsers)
    _build_publish_parser(subparsers)
    _build_config_parser(subparsers)
    _build_doctor_parser(subparsers)
    _build_style_parser(subparsers)

    return parser


def _get_version() -> str:
    # Read version without importing config.py (avoids side effects)
    try:
        import importlib.metadata
        return f"videocaptioner {importlib.metadata.version('videocaptioner')}"
    except Exception:
        return "videocaptioner (version unknown)"


# ── Command runners ──────────────────────────────────────────────────────────


def _build_cli_overrides(args: argparse.Namespace) -> dict:
    """Extract CLI arguments into a config override dict."""
    overrides: dict = {}

    def _set(key: str, value) -> None:
        if value is not None:
            from videocaptioner.cli.config import _set_nested
            _set_nested(overrides, key, value)

    # LLM
    _set("llm.api_key", getattr(args, "api_key", None))
    _set("llm.api_base", getattr(args, "api_base", None))
    _set("llm.model", getattr(args, "model", None))

    # Whisper API
    _set("whisper_api.api_key", getattr(args, "whisper_api_key", None))
    _set("whisper_api.api_base", getattr(args, "whisper_api_base", None))
    _set("whisper_api.model", getattr(args, "whisper_model", None))

    # Transcribe
    _set("transcribe.asr", getattr(args, "asr", None))
    _set("transcribe.language", getattr(args, "language", None))
    for field in ("model_dir", "device", "cuda_lib_dir", "vad_threshold", "vad_negative_threshold",
                  "max_chunk_seconds", "min_chunk_seconds", "search_window_seconds", "min_silence_ms",
                  "speech_padding_ms", "word_tail_ms", "cpu_threads", "profile"):
        _set("transcribe.parakeet." + field, getattr(args, "parakeet_" + field, None))
    _set("transcribe.parakeet.vad_enabled", getattr(args, "parakeet_vad", None))
    _set("transcribe.parakeet.vad_model_path", getattr(args, "parakeet_vad_model", None))
    _set("transcribe.parakeet.report_path", getattr(args, "parakeet_report", None))

    # FasterWhisper
    _set("transcribe.faster_whisper.model", getattr(args, "fw_model", None))
    _set("transcribe.faster_whisper.device", getattr(args, "fw_device", None))
    _set("transcribe.faster_whisper.vad_method", getattr(args, "fw_vad_method", None))
    _set("transcribe.faster_whisper.vad_threshold", getattr(args, "fw_vad_threshold", None))
    if getattr(args, "fw_voice_extraction", False):
        _set("transcribe.faster_whisper.voice_extraction", True)
    _set("transcribe.faster_whisper.prompt", getattr(args, "fw_prompt", None))

    # Whisper prompt
    _set("whisper_api.prompt", getattr(args, "whisper_prompt", None))

    # Subtitle
    if getattr(args, "optimize", False):
        _set("subtitle.optimize", True)
    if getattr(args, "no_optimize", False):
        _set("subtitle.optimize", False)
    if getattr(args, "no_translate", False):
        _set("subtitle.translate", False)
    if getattr(args, "no_split", False):
        _set("subtitle.split", False)
    if getattr(args, "sentence_first", False):
        _set("subtitle.sentence_first", True)
    if getattr(args, "legacy_split", False):
        _set("subtitle.sentence_first", False)
    if getattr(args, "display_split", False):
        _set("subtitle.display_split", True)
    if getattr(args, "decouple_utterance_display", False):
        _set("subtitle.decouple_utterance_display", True)
    display_max_cjk = getattr(args, "display_max_cjk", None)
    if display_max_cjk is not None:
        _set("subtitle.display_max_cjk", display_max_cjk)
        _set("dubbing.display_max_cjk", display_max_cjk)
    _set("subtitle.max_word_count_cjk", getattr(args, "max_cjk", None))
    _set("subtitle.max_word_count_english", getattr(args, "max_english", None))
    _set("subtitle.thread_num", getattr(args, "thread_num", None))
    _set("subtitle.batch_size", getattr(args, "batch_size", None))

    # Translate
    if getattr(args, "no_pacing_hint", False):
        _set("translate.pacing_hint", False)
    _set("translate.service", getattr(args, "translator", None))
    _set("translate.target_language", getattr(args, "target_language", None))
    if getattr(args, "reflect", False):
        _set("translate.reflect", True)
    _set("translate.glossary_file", getattr(args, "glossary", None))
    _set("translate.metadata_file", getattr(args, "metadata_file", None))
    _set("translate.context_file", getattr(args, "context_file", None))
    if getattr(args, "no_auto_glossary", False):
        _set("translate.auto_glossary", False)
    _set("translate.chapter_minutes", getattr(args, "chapter_minutes", None))
    if getattr(args, "no_echo_anchoring", False):
        _set("translate.echo_anchoring", False)
    if getattr(args, "no_targeted_repair", False):
        _set("translate.targeted_repair", False)
    _set("translate.max_repair_ratio", getattr(args, "max_repair_ratio", None))

    # Synthesize / Layout / Style
    _set("synthesize.subtitle_mode", getattr(args, "subtitle_mode", None))
    _set("synthesize.quality", getattr(args, "quality", None))
    _set("synthesize.layout", getattr(args, "layout", None))
    _set("synthesize.render_mode", getattr(args, "render_mode", None))
    _set("synthesize.style", getattr(args, "style", None))
    _set("synthesize.style_override", getattr(args, "style_override", None))
    _set("synthesize.font_file", getattr(args, "font_file", None))
    if getattr(args, "no_hwaccel", False):
        _set("synthesize.no_hwaccel", True)

    # Dubbing
    _set("production.mode", getattr(args, "mode", None))
    if getattr(args, "dub", False) or getattr(args, "dub_only", False):
        _set("production.dub", True)
    _set("dubbing.audio_mix_preset", getattr(args, "audio_mix_preset", None))
    if getattr(args, "no_native_rate", False):
        _set("dubbing.native_rate_resynthesis", False)
    _set("dubbing.preset", getattr(args, "dub_preset", None))
    _set("dubbing.provider", getattr(args, "provider", None) or getattr(args, "dub_provider", None))
    _set("dubbing.api_key", getattr(args, "tts_api_key", None))
    _set("dubbing.api_base", getattr(args, "tts_api_base", None))
    _set("dubbing.model", getattr(args, "tts_model", None))
    _set("dubbing.voice", getattr(args, "voice", None))
    _set("dubbing.style_prompt", getattr(args, "style_prompt", None))
    _set("dubbing.tts_workers", getattr(args, "tts_workers", None))
    _set("dubbing.timing", getattr(args, "timing", None))
    _set("dubbing.scheduler", getattr(args, "scheduler", None))
    _set(
        "dubbing.pilot_speed_calibration",
        getattr(args, "pilot_speed_calibration", None),
    )
    _set(
        "dubbing.pause_aware_grouping",
        getattr(args, "pause_aware_grouping", None),
    )
    _set("dubbing.pause_vad_model_path", getattr(args, "pause_vad_model", None))
    _set("dubbing.source_audio_path", getattr(args, "source_audio", None))
    _set("dubbing.global_qp_soft_max_rate", getattr(args, "soft_max_speed", None))
    _set("dubbing.audio_mode", getattr(args, "audio_mode", None))
    _set("dubbing.sample_rate", getattr(args, "sample_rate", None))
    _set("dubbing.speed", getattr(args, "speed", None))
    _set("dubbing.gain", getattr(args, "gain", None))
    _set("dubbing.fit_mode", getattr(args, "fit_mode", None))
    _set("dubbing.max_speed", getattr(args, "max_speed", None))
    _set("dubbing.target_padding_ms", getattr(args, "target_padding_ms", None))
    _set("dubbing.rewrite_threshold", getattr(args, "rewrite_threshold", None))
    _set("dubbing.original_audio_volume", getattr(args, "original_audio_volume", None))
    _set("dubbing.dubbed_audio_volume", getattr(args, "dubbed_audio_volume", None))
    if getattr(args, "rewrite_too_long", False):
        _set("dubbing.rewrite_too_long", True)
    if getattr(args, "mix_original_audio", False):
        _set("dubbing.mix_original_audio", True)
    audio_mode = getattr(args, "audio_mode", None)
    if audio_mode == "replace":
        _set("dubbing.mix_original_audio", False)
    elif audio_mode == "mix":
        _set("dubbing.mix_original_audio", True)
    elif audio_mode == "duck":
        _set("dubbing.mix_original_audio", True)

    # Publish (Bilibili)
    _set("publish.bilibili.cookie_file", getattr(args, "cookie_file", None))
    _set("publish.bilibili.executable", getattr(args, "biliup_bin", None))
    _set("publish.bilibili.line", getattr(args, "line", None))
    _set("publish.bilibili.limit", getattr(args, "limit", None))
    if getattr(args, "command", None) == "publish":
        _set("publish.bilibili.proxy", getattr(args, "proxy", None))

    # Output
    _set("output.format", getattr(args, "format", None))

    return overrides


def _load_config(args: argparse.Namespace) -> dict:
    """Load config with all layers merged."""
    from videocaptioner.cli.config import build_config
    config_path = None
    if getattr(args, "config", None):
        config_path = Path(args.config)
        if not config_path.exists():
            from videocaptioner.cli import output
            output.warn(f"Config file not found: {config_path}, using defaults")
            config_path = None
    cli_overrides = _build_cli_overrides(args)
    config = build_config(cli_overrides=cli_overrides, config_path=config_path)
    if getattr(args, "command", None) in {"subtitle", "dub", "process"}:
        from videocaptioner.core.llm.client import configure_llm_timeout
        configure_llm_timeout(config["llm"].get("timeout", 90.0))
    return config


def _run_transcribe(args: argparse.Namespace) -> int:
    from videocaptioner.cli.commands.transcribe import run
    config = _load_config(args)
    return run(args, config)


def _run_gui(_args: argparse.Namespace) -> int:
    try:
        from videocaptioner.ui.main import main as gui_main
    except ImportError as exc:
        print(f"GUI dependencies are not available: {exc}")
        print("Install the official package with: pip install videocaptioner")
        return EXIT.DEPENDENCY_MISSING
    gui_main()
    return EXIT.SUCCESS


def _run_subtitle(args: argparse.Namespace) -> int:
    from videocaptioner.cli.commands.subtitle import run
    config = _load_config(args)
    return run(args, config)


def _run_synthesize(args: argparse.Namespace) -> int:
    from videocaptioner.cli.commands.synthesize import run
    config = _load_config(args)
    return run(args, config)


def _run_dub(args: argparse.Namespace) -> int:
    from videocaptioner.cli.commands.dub import run
    config = _load_config(args)
    return run(args, config)


def _run_process(args: argparse.Namespace) -> int:
    from videocaptioner.cli.commands.process import run
    config = _load_config(args)
    return run(args, config)


def _run_download(args: argparse.Namespace) -> int:
    from videocaptioner.cli.commands.download import run
    config = _load_config(args)
    return run(args, config)


def _run_config(args: argparse.Namespace) -> int:
    from videocaptioner.cli.commands.config_cmd import run
    config = _load_config(args)
    return run(args, config)


def _run_doctor(args: argparse.Namespace) -> int:
    from videocaptioner.cli.commands.doctor import run
    config = _load_config(args)
    return run(args, config)


def _run_style(args: argparse.Namespace) -> int:
    from videocaptioner.cli.commands.style_cmd import run
    config = _load_config(args)
    return run(args, config)


def _run_publish(args: argparse.Namespace) -> int:
    from videocaptioner.cli.commands.publish import run
    config = _load_config(args)
    return run(args, config)


def main(argv: Optional[List[str]] = None) -> int:
    _configure_stdio()
    if getattr(sys, "frozen", False):
        # Initialize bundled tool paths before any CLI dependency checks.
        importlib.import_module("videocaptioner.config")

    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        return _run_gui(args)

    if not hasattr(args, "func"):
        parser.print_help()
        return EXIT.USAGE_ERROR

    # Control core logger output for CLI: quiet=CRITICAL, default=WARNING, verbose=DEBUG
    import logging
    quiet = getattr(args, "quiet", False)
    verbose = getattr(args, "verbose", False)
    if quiet:
        logging.getLogger().setLevel(logging.CRITICAL)
    elif verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    else:
        logging.getLogger().setLevel(logging.WARNING)

    try:
        return args.func(args) or 0
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as e:
        from videocaptioner.cli.output import error
        error(str(e))
        if getattr(args, "verbose", False):
            import traceback
            traceback.print_exc()
        return EXIT.GENERAL_ERROR


if __name__ == "__main__":
    sys.exit(main())
