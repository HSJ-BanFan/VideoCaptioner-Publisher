"""Audio helpers for dubbing timeline assembly and conservative silence trimming."""

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

from pydub import AudioSegment, silence

from .models import AudioMixConfig, get_audio_mix_preset


def build_audio_mix_filtergraph(
    effective_mode: str,
    audio_config: AudioMixConfig,
    *,
    duration_s: float,
) -> str:
    """Duck the full original track with a vocal-presence dip, not stem separation.

    Both inputs start at zero and are padded to the chosen output duration. The
    original is first in amix so ambience survives a short or silent dub.
    """
    cfg = audio_config
    normal = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS"
    timeline = f"apad,atrim=duration={duration_s:.6f}"
    finishing = []
    if cfg.target_lufs is not None:
        finishing.append(f"loudnorm=I={cfg.target_lufs}:TP=-1.5:LRA=11")
    if cfg.limiter_limit is not None:
        finishing.append(f"alimiter=limit={cfg.limiter_limit}")
    finish = "," + ",".join(finishing) if finishing else ""
    dropout = ":dropout_transition=0" if cfg.limiter_limit is not None else ""
    mix = f"amix=inputs=2:duration=first{dropout}:normalize=0"
    dub = f"[1:a:0]{normal},{timeline},volume={cfg.dub_weight}"
    if effective_mode == "dub-only" or cfg.orig_weight == 0:
        return f"{dub}{finish}[out]"
    if effective_mode not in {"duck-original", "mix"}:
        raise ValueError(f"Unsupported audio mixing mode: {effective_mode}")
    eq = f",equalizer=f=1800:t=q:w=1.2:g={cfg.orig_vocal_cut_db}" if effective_mode == "duck-original" and cfg.orig_vocal_cut_db < 0 else ""
    original = f"[0:a:0]{normal},{timeline}{eq},volume={cfg.orig_weight}[orig];"
    if effective_mode == "mix":
        return original + f"{dub}[dub];[orig][dub]{mix}{finish}[out]"
    return (
        original + f"{dub},asplit=2[dub_main][dub_det];"
        f"[orig][dub_det]sidechaincompress=threshold={cfg.duck_threshold}:"
        f"ratio={cfg.duck_ratio}:attack={cfg.duck_attack_ms}:release={cfg.duck_release_ms}:"
        f"knee={cfg.duck_knee}[bg_ducked];"
        f"[bg_ducked][dub_main]{mix}{finish}[out]"
    )


def _media_duration_s(path: str, stream: str) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries",
         "stream=duration:format=duration", "-of", "json", path],
        check=True, capture_output=True, text=True,
    )
    data = json.loads(result.stdout)
    durations = [s.get("duration") for s in data.get("streams", [])]
    durations.append(data.get("format", {}).get("duration"))
    for value in durations:
        if value and value != "N/A" and float(value) > 0:
            return float(value)
    raise ValueError(f"Cannot determine {stream} duration: {path}")


def mux_audio_with_video(
    video_path: str, audio_path: str, output_path: str, *,
    audio_mode: str = "duck", audio_mix_preset: str = "wilderness",
    original_audio_volume: float | None = None, dubbed_audio_volume: float | None = None,
) -> None:
    """Mux a production mix, preserving max(video, dub) duration.

    Short dubs are padded with silence. Long dubs keep every sample and extend
    the video by cloning its last frame (requires H.264 encoding in this case).
    Missing source audio and the clean preset use pure dub; silent audio is valid.
    """
    cfg = get_audio_mix_preset(audio_mix_preset)
    pure_dub_preset = cfg.orig_weight == 0
    if original_audio_volume is not None:
        cfg = replace(cfg, orig_weight=original_audio_volume)
    if dubbed_audio_volume is not None:
        cfg = replace(cfg, dub_weight=dubbed_audio_volume)
    if audio_mode not in {"replace", "mix", "duck"}:
        raise ValueError(f"Unsupported audio mode: {audio_mode}")
    video_duration = _media_duration_s(video_path, "v:0")
    dub_duration = _media_duration_s(audio_path, "a:0")
    duration = max(video_duration, dub_duration)
    effective = {"replace": "dub-only", "mix": "mix", "duck": "duck-original"}[audio_mode]
    if pure_dub_preset or cfg.orig_weight == 0 or not _video_has_audio(video_path):
        effective = "dub-only"
    graph = build_audio_mix_filtergraph(effective, cfg, duration_s=duration)
    cmd = ["ffmpeg", "-y", "-nostdin", "-hide_banner", "-v", "error", "-i", video_path,
           "-i", audio_path, "-filter_complex", graph, "-map", "0:v:0", "-map", "[out]"]
    if dub_duration > video_duration + 0.001:
        cmd.extend(["-vf", f"tpad=stop_mode=clone:stop_duration={dub_duration - video_duration:.6f}",
                    "-c:v", "libx264", "-crf", "18", "-preset", "fast"])
    else:
        cmd.extend(["-c:v", "copy"])
    cmd.extend(["-t", f"{duration:.6f}", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                "-movflags", "+faststart", output_path])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)


def get_audio_duration_ms(path: str) -> int:
    audio = AudioSegment.from_file(path)
    return len(audio)


def trim_speech_padding(
    input_path: str,
    output_path: str,
    *,
    silence_thresh_db: float = -48.0,
    min_silence_ms: int = 15,
    head_guard_ms: int = 35,
    tail_guard_ms: int = 80,
) -> dict[str, Any]:
    """Conservatively remove leading/trailing TTS padding while protecting weak consonants/tails.

    If the entire file is below ``silence_thresh_db`` (e.g. silent test fixtures),
    returns the audio unchanged so synthetic tests are not collapsed to zero length.
    """
    audio = AudioSegment.from_file(input_path)
    total_ms = len(audio)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    ns = silence.detect_nonsilent(
        audio,
        min_silence_len=min_silence_ms,
        silence_thresh=int(round(silence_thresh_db)),
        seek_step=2,
    )
    if not ns:
        audio.export(output_path, format="wav")
        return {
            "raw_ms": total_ms,
            "speech_onset_ms": 0,
            "speech_offset_ms": total_ms,
            "trim_start_ms": 0,
            "trim_end_ms": total_ms,
            "trimmed_ms": total_ms,
        }

    onset = ns[0][0]
    offset = ns[-1][1]
    trim_start = max(0, onset - head_guard_ms)
    trim_end = min(total_ms, offset + tail_guard_ms)
    clipped = audio[trim_start:trim_end]

    if trim_start >= 15 and len(clipped) > 30:
        clipped = clipped.fade_in(10)
    if (total_ms - trim_end) >= 25 and len(clipped) > 40:
        clipped = clipped.fade_out(20)

    clipped.export(output_path, format="wav")
    return {
        "raw_ms": total_ms,
        "speech_onset_ms": onset,
        "speech_offset_ms": offset,
        "trim_start_ms": trim_start,
        "trim_end_ms": trim_end,
        "trimmed_ms": len(clipped),
    }


def change_tempo(input_path: str, output_path: str, factor: float) -> None:
    """Change audio tempo without changing pitch using ffmpeg atempo."""
    factor = max(0.5, min(100.0, factor))
    filters = _atempo_filters(factor)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-v",
        "error",
        "-i",
        input_path,
        "-filter:a",
        ",".join(filters),
        output_path,
    ]
    subprocess.run(cmd, check=True)


def create_timeline_audio(
    segments: list[tuple[str, int]],
    output_path: str,
    duration_ms: int,
    volume: float = 1.0,
) -> None:
    """Place segment audio files on a silent timeline."""
    timeline = AudioSegment.silent(duration=max(duration_ms, 1), frame_rate=48000)
    gain_db = _linear_to_db(volume)
    for audio_path, start_ms in segments:
        clip = AudioSegment.from_file(audio_path)
        if volume != 1.0:
            clip += gain_db
        timeline = timeline.overlay(clip, position=max(0, start_ms))
    suffix = Path(output_path).suffix.lower().lstrip(".") or "wav"
    fmt = "mp3" if suffix == "mp3" else "wav"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    timeline.export(output_path, format=fmt)


def mux_dubbed_audio(
    video_path: str,
    audio_path: str,
    output_path: str,
    *,
    mix_original_audio: bool = False,
    original_audio_volume: float | None = None,
    dubbed_audio_volume: float | None = None,
    audio_mode: str = "replace",
    audio_mix_preset: str | None = None,
) -> None:
    """Replace or mix a video's audio track with dubbed audio."""
    if audio_mode == "duck" or audio_mix_preset:
        effective_audio_mode = "mix" if audio_mode == "replace" and mix_original_audio else audio_mode
        mux_audio_with_video(video_path, audio_path, output_path, audio_mode=effective_audio_mode,
                             audio_mix_preset=audio_mix_preset or "wilderness",
                             original_audio_volume=original_audio_volume, dubbed_audio_volume=dubbed_audio_volume)
        return
    original_audio_volume = 0.25 if original_audio_volume is None else original_audio_volume
    dubbed_audio_volume = 1.0 if dubbed_audio_volume is None else dubbed_audio_volume
    mix_original_audio = mix_original_audio or audio_mode == "mix"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    if mix_original_audio and _video_has_audio(video_path):
        filter_complex = (
            f"[0:a]volume={original_audio_volume}[a0];"
            f"[1:a]volume={dubbed_audio_volume}[a1];"
            "[a0][a1]amix=inputs=2:duration=longest:dropout_transition=0[a]"
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-i",
            video_path,
            "-i",
            audio_path,
            "-filter_complex",
            filter_complex,
            "-map",
            "0:v:0",
            "-map",
            "[a]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-strict",
            "-2",
            "-movflags",
            "+faststart",
            output_path,
        ]
    else:
        cmd = [
            "ffmpeg",
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-i",
            video_path,
            "-i",
            audio_path,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-strict",
            "-2",
            "-movflags",
            "+faststart",
            output_path,
        ]
    subprocess.run(cmd, check=True)


def _atempo_filters(factor: float) -> list[str]:
    filters = []
    remaining = factor
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    filters.append(f"atempo={remaining:.6f}")
    return filters


def _linear_to_db(volume: float) -> float:
    if volume <= 0:
        return -120.0
    import math

    return 20 * math.log10(volume)


def _video_has_audio(video_path: str) -> bool:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index",
        "-of",
        "json",
        video_path,
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    data = json.loads(result.stdout or "{}")
    return bool(data.get("streams"))
