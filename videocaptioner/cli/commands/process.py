"""process command — full pipeline: transcribe → optimize → translate → synthesize/dub."""

from argparse import Namespace
from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path

from videocaptioner.cli import exit_codes as EXIT
from videocaptioner.cli import output
from videocaptioner.cli.config import get
from videocaptioner.core.sidecar import find_cover_file, find_metadata_file, preserve_sidecars


def _check_protected_outputs(paths: Iterable[Path], protected_source_paths: set[Path]) -> bool:
    if any(path.resolve() in protected_source_paths for path in paths):
        output.error("Output must not overwrite the input, metadata, cover, reviewed subtitle or source review")
        return False
    return True


def run(args: Namespace, config: dict) -> int:
    """Execute with the config already resolved by the caller (CLI or library)."""
    input_path = args.input
    verbose = getattr(args, "verbose", False)
    quiet = getattr(args, "quiet", False)

    want_optimize = bool(get(config, "subtitle.optimize", True))
    if getattr(args, "optimize", False):
        want_optimize = True
    if getattr(args, "no_optimize", False):
        want_optimize = False
    no_optimize = not want_optimize

    no_translate = not bool(get(config, "subtitle.translate", False))
    no_split = not bool(get(config, "subtitle.split", True))
    if getattr(args, "no_split", False):
        no_split = True
    no_synthesize = getattr(args, "no_synthesize", False)
    do_dub = bool(get(config, "production.dub", False)) or getattr(args, "dub", False) or getattr(args, "dub_only", False)
    if getattr(args, "dub_only", False):
        no_synthesize = True

    # If user specified --translator or --target-language, enable translation
    if getattr(args, "translator", None) or getattr(args, "target_language", None):
        no_translate = False
    if getattr(args, "no_translate", False):
        no_translate = True

    # URL input not yet supported
    is_url = input_path.startswith("http://") or input_path.startswith("https://")
    if is_url:
        output.error("URL input is not yet supported in the process pipeline")
        output.hint("Download first: videocaptioner download <url>")
        output.hint("Then: videocaptioner process <downloaded_file>")
        return EXIT.GENERAL_ERROR

    # Validate input file first (before expensive pre-flight checks)
    path = Path(input_path)
    if not path.exists():
        output.error(f"Input file not found: {path}")
        return EXIT.FILE_NOT_FOUND

    # Auto-detect audio files and skip synthesis
    audio_extensions = {"mp3", "wav", "flac", "m4a", "ogg", "opus", "aac", "wma"}
    is_audio_input = path.suffix.lstrip(".").lower() in audio_extensions
    if is_audio_input and not no_synthesize:
        no_synthesize = True
        if not quiet:
            output.info("Audio file detected, skipping video synthesis")

    from videocaptioner.core.caption_source import select_caption_source
    source_review = getattr(args, "source_review", None)
    source = select_caption_source(
        path, Path(source_review) if source_review else None,
        language=getattr(args, "language", None) or get(config, "transcribe.language", "auto"),
    )
    # Pre-flight validation: verified author captions do not require an ASR engine.
    from videocaptioner.cli.validators import validate_dubbing, validate_process
    valid = (validate_process(config, no_synthesize=no_synthesize)
             if source.kind == "asr"
             else validate_process(config, no_synthesize=no_synthesize, needs_asr=False))
    if not valid:
        return EXIT.USAGE_ERROR
    if do_dub and not validate_dubbing(
        config,
        needs_video=path.suffix.lstrip(".").lower() not in audio_extensions,
        rewrite=bool(get(config, "dubbing.rewrite_too_long", False)),
    ):
        return EXIT.USAGE_ERROR

    out_arg = getattr(args, "output", None)
    will_run_subtitle = not no_optimize or not no_translate
    metadata_arg = getattr(args, "metadata_file", None)
    if not metadata_arg and will_run_subtitle:
        metadata_arg = get(config, "translate.metadata_file", "")
    metadata_arg = str(metadata_arg or "").strip()
    metadata_path = Path(metadata_arg).expanduser() if metadata_arg else find_metadata_file(path)
    cover_path = find_cover_file(path)
    if metadata_path is not None and not metadata_path.is_file():
        output.error(f"Metadata file not found: {metadata_path}")
        return EXIT.FILE_NOT_FOUND
    protected_source_paths = {path.resolve()}
    protected_source_paths.update(p.resolve() for p in (metadata_path, cover_path) if p is not None)
    if source.subtitle:
        protected_source_paths.add(source.subtitle.resolve())
        protected_source_paths.add(Path(source_review or path.with_suffix(".caption-source.json")).resolve())
    if out_arg and not _check_protected_outputs((Path(out_arg),), protected_source_paths):
        return EXIT.USAGE_ERROR
    if out_arg:
        out_path = Path(out_arg)
        out_dir = out_path if _is_output_directory(out_arg) else out_path.parent
    else:
        out_dir = path.parent

    total_steps = 2 + (0 if no_synthesize else 1) + (1 if do_dub else 0)
    current_step = 1
    final_output_path = _resolve_final_output_path(out_arg, out_dir, path, do_dub, no_synthesize, is_audio_input)
    is_subtitle_only = no_synthesize and not do_dub
    explicit_subtitle_out = _resolve_explicit_subtitle_output(out_arg) if is_subtitle_only else None
    if explicit_subtitle_out is not None:
        if not _check_protected_outputs((explicit_subtitle_out,), protected_source_paths):
            return EXIT.USAGE_ERROR
        from videocaptioner.cli.validators import validate_output_format
        err = validate_output_format(explicit_subtitle_out)
        if err is not None:
            return err
    elif not is_subtitle_only and not _check_protected_outputs((Path(final_output_path),), protected_source_paths):
        return EXIT.USAGE_ERROR

    dubbed_video_path: str | None = None
    preserve_physical_srt_order = False

    # Step 1: Transcribe
    if not quiet:
        output.info(f"Step {current_step}/{total_steps}: Transcribing...")

    # Word timestamps are useful for semantic splitting/optimization in Step 2,
    # but must NOT be requested when Step 2 is skipped (otherwise raw word cues
    # would leak straight into dubbing/synthesis).
    need_word_ts = will_run_subtitle and not (no_optimize and no_split)
    out_fmt = get(config, "output.format", "srt")

    if explicit_subtitle_out is not None and not will_run_subtitle:
        subtitle_path = str(explicit_subtitle_out)
        tr_format = explicit_subtitle_out.suffix.lstrip(".") or out_fmt
    else:
        default_sub_ext = out_fmt if (is_subtitle_only and not will_run_subtitle) else "srt"
        candidate_sub = out_dir / f"{path.stem}.{default_sub_ext}"
        if explicit_subtitle_out is not None and candidate_sub.resolve() == explicit_subtitle_out.resolve():
            candidate_sub = out_dir / f"{path.stem}_asr.srt"
        subtitle_path = str(candidate_sub)
        tr_format = default_sub_ext
    if Path(subtitle_path).resolve() in protected_source_paths:
        subtitle_path = str(out_dir / f"{path.stem}_source.{tr_format}")
    if not _check_protected_outputs((
        Path(subtitle_path), Path(subtitle_path).with_suffix(".caption-selection.json"),
    ), protected_source_paths):
        return EXIT.USAGE_ERROR

    if will_run_subtitle:
        if explicit_subtitle_out is not None:
            processed_path = str(explicit_subtitle_out)
            sub_format = explicit_subtitle_out.suffix.lstrip(".") or out_fmt
        elif do_dub or not no_synthesize:
            # JSON preserves source text and spoken punctuation for dubbing.
            processed_path = str(out_dir / f"{path.stem}_processed.json")
            sub_format = "json"
        else:
            processed_ext = out_fmt if is_subtitle_only else "srt"
            processed_path = str(out_dir / f"{path.stem}_processed.{processed_ext}")
            sub_format = out_fmt
        if Path(processed_path).resolve() in protected_source_paths:
            processed_path = str(out_dir / f"{path.stem}_localized.{sub_format}")
        if not _check_protected_outputs((
            Path(processed_path), Path(processed_path).with_suffix(".context.json"),
        ), protected_source_paths):
            return EXIT.USAGE_ERROR

    if do_dub:
        is_audio = path.suffix.lstrip(".").lower() in audio_extensions
        dub_audio_path = str(out_dir / f"{path.stem}_dubbed.wav")
        if is_audio:
            dub_video_path = None
        elif no_synthesize:
            dub_video_path = final_output_path
        else:
            dub_video_path = str(out_dir / f"{path.stem}_dubbed{path.suffix}")
        dub_report_path = Path(dub_audio_path).with_suffix(".dubbing.json")
        synced_srt_path = out_dir / f"{path.stem}_dub_synced.srt"
        dub_outputs = [Path(dub_audio_path), dub_report_path, synced_srt_path, synced_srt_path.with_suffix(".json")]
        if dub_video_path:
            dub_outputs.append(Path(dub_video_path))
        if not _check_protected_outputs(dub_outputs, protected_source_paths):
            return EXIT.USAGE_ERROR

    tr_args = Namespace(
        input=str(path), output=subtitle_path, format=tr_format, word_timestamps=need_word_ts,
        verbose=verbose, quiet=quiet, config=getattr(args, "config", None),
        asr=getattr(args, "asr", None), language=getattr(args, "language", None),
        fw_model=None, fw_device=None, fw_vad_method=None, fw_vad_threshold=None,
        fw_voice_extraction=False, fw_prompt=None,
        whisper_api_key=getattr(args, "whisper_api_key", None),
        whisper_api_base=getattr(args, "whisper_api_base", None),
        whisper_model=None, whisper_prompt=None,
    )
    if source.subtitle is not None:
        from videocaptioner.core.asr.asr_data import ASRData
        ASRData.from_subtitle_file(str(source.subtitle)).save(subtitle_path)
    else:
        from videocaptioner.cli.commands.transcribe import run as transcribe_run
        ret = transcribe_run(tr_args, config)
        if ret != 0:
            return ret
    import json

    from videocaptioner.core.caption_source import file_sha256
    Path(subtitle_path).with_suffix(".caption-selection.json").write_text(json.dumps({
        "source_type": source.kind, "reason": source.reason,
        "source_review": str(source_review or path.with_suffix(".caption-source.json")),
        "input_subtitle": str(source.subtitle) if source.subtitle else None,
        "subtitle_sha256": file_sha256(Path(subtitle_path)),
        "asr_engine": get(config, "transcribe.asr", "bijian") if source.kind == "asr" else None,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    if not quiet:
        output.info(source.reason)
    current_step += 1

    # Step 2: Subtitle (optimize + translate)
    if will_run_subtitle:
        if not quiet:
            output.info(f"Step {current_step}/{total_steps}: Processing subtitles...")

        resolved_metadata_file = str(metadata_path) if metadata_path else ""

        # Dubbing always needs intact natural sentences; post-WordBoundary splitting happens in dub.
        from videocaptioner.core.split.utterance_projection import (
            resolve_utterance_display_config,
        )
        ud_enabled = resolve_utterance_display_config(config, args).enabled
        effective_display_split = False if (do_dub or ud_enabled) else bool(
            getattr(args, "display_split", False) or get(config, "subtitle.display_split", False)
        )
        sub_config = deepcopy(config)
        sub_config.setdefault("subtitle", {})["display_split"] = effective_display_split
        if (do_dub or not no_synthesize) and explicit_subtitle_out is None:
            sub_config.setdefault("output", {})["format"] = "json"
        sub_config.setdefault("translate", {})["metadata_file"] = resolved_metadata_file

        sub_args = Namespace(
            input=subtitle_path,
            output=processed_path,
            format=sub_format,
            optimize=not no_optimize,
            no_optimize=no_optimize,
            no_translate=no_translate,
            no_split=no_split,
            sentence_first=getattr(args, "sentence_first", False),
            legacy_split=getattr(args, "legacy_split", False),
            display_split=effective_display_split,
            display_max_cjk=getattr(args, "display_max_cjk", None),
            decouple_utterance_display=getattr(args, "decouple_utterance_display", None),
            verbose=verbose,
            quiet=quiet,
            config=getattr(args, "config", None),
            api_key=getattr(args, "api_key", None),
            api_base=getattr(args, "api_base", None),
            model=getattr(args, "model", None),
            translator=getattr(args, "translator", None),
            target_language=getattr(args, "target_language", None),
            reflect=getattr(args, "reflect", False),
            glossary=getattr(args, "glossary", None),
            metadata_file=resolved_metadata_file or None,
            context_file=getattr(args, "context_file", None),
            no_auto_glossary=getattr(args, "no_auto_glossary", False),
            chapter_minutes=getattr(args, "chapter_minutes", None),
            no_echo_anchoring=getattr(args, "no_echo_anchoring", False),
            no_targeted_repair=getattr(args, "no_targeted_repair", False),
            max_repair_ratio=getattr(args, "max_repair_ratio", None),
            max_cjk=None,
            max_english=None,
            prompt=getattr(args, "prompt", None),
            prompt_file=getattr(args, "prompt_file", None),
            thread_num=getattr(args, "thread_num", None),
            batch_size=getattr(args, "batch_size", None),
            layout=getattr(args, "layout", None),
        )
        from videocaptioner.cli.commands.subtitle import run as subtitle_run
        ret = subtitle_run(sub_args, sub_config)
        if ret != 0:
            return ret
        subtitle_path = processed_path
    else:
        if not quiet:
            output.info(f"Step {current_step}/{total_steps}: Skipped (optimization and translation disabled)")
    current_step += 1

    # Step 3: Dub
    if do_dub:
        if not quiet:
            output.info(f"Step {current_step}/{total_steps}: Dubbing...")

        if Path(subtitle_path).suffix.lower() == ".json":
            text_track = "target" if not no_translate else "original"
        elif not no_translate:
            layout_for_dub = getattr(args, "layout", None) or get(config, "synthesize.layout", "target-above")
            text_track = "second" if layout_for_dub == "source-above" else "first"
        else:
            text_track = "first"
        dub_subtitle_path = _prepare_dubbing_subtitle_input(subtitle_path, out_dir)
        dub_args = Namespace(
            subtitle=dub_subtitle_path,
            video=None if is_audio else str(path),
            output=dub_video_path or dub_audio_path,
            audio_output=dub_audio_path,
            dub_preset=getattr(args, "dub_preset", None),
            provider=getattr(args, "dub_provider", None),
            tts_api_key=getattr(args, "tts_api_key", None),
            tts_api_base=getattr(args, "tts_api_base", None),
            tts_model=getattr(args, "tts_model", None),
            voice=getattr(args, "voice", None),
            style_prompt=getattr(args, "style_prompt", None),
            tts_workers=getattr(args, "tts_workers", None),
            timing=getattr(args, "timing", None),
            audio_mode=getattr(args, "audio_mode", None),
            audio_mix_preset=getattr(args, "audio_mix_preset", None) or get(config, "dubbing.audio_mix_preset", None),
            sample_rate=None,
            speed=None,
            gain=None,
            speaker_voice=getattr(args, "speaker_voice", []),
            speaker_style=getattr(args, "speaker_style", []),
            speaker_clone=getattr(args, "speaker_clone", []),
            clone_audio=getattr(args, "clone_audio", None),
            clone_text=getattr(args, "clone_text", None),
            text_track=text_track,
            fit_mode=getattr(args, "fit_mode", None),
            max_speed=getattr(args, "max_speed", None),
            target_padding_ms=None,
            rewrite_too_long=getattr(args, "rewrite_too_long", False),
            rewrite_threshold=None,
            mix_original_audio=getattr(args, "mix_original_audio", False),
            original_audio_volume=None,
            dubbed_audio_volume=None,
            api_key=getattr(args, "api_key", None),
            api_base=getattr(args, "api_base", None),
            model=getattr(args, "model", None),
            verbose=verbose,
            quiet=quiet,
            config=getattr(args, "config", None),
        )
        from videocaptioner.cli.commands.dub import run as dub_run
        ret = dub_run(dub_args, config)
        if ret != 0:
            return ret
        dubbed_video_path = dub_video_path
        # Sync subtitle timestamps to actual dubbed speech schedule for downstream video synthesis
        if dub_report_path.exists():
            physical_srt_input = Path(subtitle_path).suffix.lower() == ".srt"
            subtitle_path = _sync_subtitle_to_dubbing_plan(
                subtitle_path, dub_report_path, synced_srt_path, config, args
            )
            preserve_physical_srt_order = physical_srt_input and Path(subtitle_path).suffix.lower() == ".srt"
        current_step += 1

    # Step 4: Synthesize
    if not no_synthesize:
        if not quiet:
            output.info(f"Step {current_step}/{total_steps}: Synthesizing video...")

        synth_video = dubbed_video_path or str(path)
        synth_layout = getattr(args, "layout", None)
        resolved_layout = synth_layout or get(config, "synthesize.layout", "target-above")
        if preserve_physical_srt_order and resolved_layout in {"target-above", "source-above"}:
            # The synchronized SRT already has physical top/bottom order. Scope
            # that interpretation to this handoff; standalone synthesis honors layout.
            synth_layout = "source-above"
        syn_args = Namespace(
            video=synth_video, subtitle=subtitle_path,
            output=final_output_path,
            subtitle_mode=getattr(args, "subtitle_mode", None),
            quality=getattr(args, "quality", None),
            style=getattr(args, "style", None),
            style_override=getattr(args, "style_override", None),
            render_mode=getattr(args, "render_mode", None),
            font_file=getattr(args, "font_file", None),
            layout=synth_layout,
            format=None, verbose=verbose, quiet=quiet,
            config=getattr(args, "config", None),
        )
        from videocaptioner.cli.commands.synthesize import run as synthesize_run
        ret = synthesize_run(syn_args, config)
        if ret != 0:
            return ret
    else:
        if not quiet and not getattr(args, "dub_only", False):
            output.info(f"Step {current_step}/{total_steps}: Skipped (synthesis disabled)")

    sidecar_output = Path(subtitle_path) if is_subtitle_only else Path(final_output_path)
    try:
        preserve_sidecars(sidecar_output, metadata_path, cover_path)
    except OSError as exc:
        output.warn(f"Pipeline output saved, but sidecars could not be preserved: {exc}")

    if not quiet:
        output.success("Pipeline complete!")
    return EXIT.SUCCESS


def _is_output_directory(out_arg: str) -> bool:
    """Honor existing directories and trailing separators, including dotted new dirs."""
    path = Path(out_arg)
    return path.is_dir() or out_arg.endswith(("/", "\\")) or not path.suffix


def _resolve_explicit_subtitle_output(out_arg: str | None) -> Path | None:
    """Return explicit file path when -o targets a subtitle file rather than a directory."""
    return Path(out_arg) if out_arg and not _is_output_directory(out_arg) else None


def _resolve_final_output_path(
    output_arg: str | None,
    out_dir: Path,
    input_path: Path,
    do_dub: bool,
    no_synthesize: bool,
    is_audio: bool,
) -> str:
    if output_arg and not _is_output_directory(output_arg):
        return str(Path(output_arg))
    suffix = ".wav" if is_audio and do_dub else input_path.suffix
    if do_dub and no_synthesize:
        return str(out_dir / f"{input_path.stem}_dubbed{suffix}")
    if do_dub:
        return str(out_dir / f"{input_path.stem}_dubbed_captioned{suffix}")
    return str(out_dir / f"{input_path.stem}_captioned{suffix}")


def _export_json_subtitle_for_synthesize(
    subtitle_path: str,
    srt_out_path: Path,
    config: dict,
    args: Namespace,
) -> str:
    """Preserve source and target tracks at the rendering boundary."""
    from videocaptioner.core.asr.asr_data import ASRData

    asr_data = ASRData.from_subtitle_file(subtitle_path)
    asr_data.remove_punctuation()
    json_path = srt_out_path.with_suffix(".json")
    asr_data.save(str(json_path))
    return str(json_path)


def _prepare_dubbing_subtitle_input(subtitle_path: str, out_dir: Path) -> str:
    """Adapt schema_version>=2 JSON to a flat v1 utterance track for legacy dubbing parsers.

    Default schema_version==1 JSON and SRT/ASS inputs pass through untouched.
    This lets opt-in L3+L4 decoupled output drive dubbing with intact semantic
    utterances without requiring immediate edits to core/dubbing/subtitle_parser.py.
    Flat legacy keys/values are unchanged; optional provenance keys from the v2
    payload are copied per utterance for newer loosely-reading dubbing parsers.
    """
    sub_file = Path(subtitle_path)
    if sub_file.suffix.lower() != ".json" or not sub_file.exists():
        return subtitle_path
    import json

    from videocaptioner.core.asr.asr_data import ASRData

    try:
        payload = json.loads(sub_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return subtitle_path
    if not isinstance(payload, dict) or int(payload.get("schema_version", 1)) < 2:
        return subtitle_path
    utterances = ASRData.utterances_from_json(payload)
    utterance_data = ASRData(utterances, schema_version=1)
    flat = utterance_data.to_json()
    raw_utterances = payload.get("utterances")
    utterance_items = (
        [item for item in raw_utterances if isinstance(item, dict)]
        if isinstance(raw_utterances, list)
        else []
    )
    top_level_provenance: dict[str, object] = {}
    for key in ("timing_clock", "timing_state", "vad_boundary_policy"):
        if key not in payload:
            continue
        value = payload[key]
        if (isinstance(value, str) and value.strip()) or (
            isinstance(value, (dict, list)) and bool(value)
        ):
            top_level_provenance[key] = value
    for entry, item in zip(flat.values(), utterance_items):
        if not isinstance(entry, dict):
            continue
        for key in (
            "utterance_id",
            "display_cue_ids",
            "vad_silence_after_ms",
            "is_sentence_end",
            "projection_status",
        ):
            if key in item:
                entry[key] = item[key]
        if item.get("optimized_word_map") is not None:
            entry["optimized_word_map"] = item["optimized_word_map"]
        raw_text = item.get("raw_subtitle")
        if not isinstance(raw_text, str) or not raw_text:
            fallback_raw = item.get("original_subtitle")
            raw_text = fallback_raw if isinstance(fallback_raw, str) else ""
        if raw_text:
            entry["raw_subtitle"] = raw_text
        entry.update(top_level_provenance)
    handoff_path = out_dir / f"{sub_file.stem}_utterances_dub_input.json"
    handoff_path.parent.mkdir(parents=True, exist_ok=True)
    handoff_path.write_text(
        json.dumps(flat, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return str(handoff_path)


def _sync_subtitle_to_dubbing_plan(
    subtitle_path: str,
    dub_report_path: Path,
    synced_out_path: Path,
    config: dict,
    args: Namespace,
) -> str:
    """Keep source display timing for bilingual cues; sync target-only cues to dubbing."""
    import json

    from videocaptioner.core.asr.asr_data import ASRData
    from videocaptioner.core.entities import SubtitleLayoutEnum

    try:
        report = json.loads(dub_report_path.read_text(encoding="utf-8"))
        rep_segs = report.get("segments", [])
        if not rep_segs:
            return subtitle_path

        direct_srt = dub_report_path.with_suffix("").with_suffix(".srt")
        asr_data = ASRData.from_subtitle_file(subtitle_path)
        is_json_sub = Path(subtitle_path).suffix.lower() == ".json"
        is_v2_json = is_json_sub and asr_data.schema_version >= 2
        layout_str = getattr(args, "layout", None) or get(config, "synthesize.layout", "target-above")
        has_second = any(bool(s.translated_text and s.translated_text.strip()) for s in asr_data.segments)
        # Source-visible cues remain on the source clock even when Chinese TTS
        # finishes early (or late). Do not project source words through dub slots.
        preserve_source_timing = layout_str == "source-only" or (has_second and layout_str != "target-only")
        is_monolingual_output = (not has_second) or (is_json_sub and layout_str == "target-only")
        # Keep the post-WordBoundary display path for dubbed legacy target/monolingual
        # output. Schema v2 has its own decoupled display cues (cue IDs/spans/
        # projection); those must be projected instead of replaced by lossy direct SRT.
        if not preserve_source_timing and is_monolingual_output and direct_srt.exists() and int(report.get("display_cue_count", 0)) > 0 and not is_v2_json:
            return str(direct_srt)

        if not preserve_source_timing and len(asr_data.segments) == len(rep_segs):
            for seg, rep in zip(asr_data.segments, rep_segs):
                s_ms = int(rep.get("dubbed_start_ms", seg.start_time))
                e_ms = int(rep.get("dubbed_end_ms", seg.end_time))
                if e_ms > s_ms:
                    seg.start_time = s_ms
                    seg.end_time = e_ms
        elif not preserve_source_timing:
            # Project target/monolingual cues when TTS has split or merged slots.
            anchors = [r for r in rep_segs if r.get("end_ms", 0) > r.get("start_ms", 0)]
            for seg in asr_data.segments:
                matches = [r for r in anchors if r["start_ms"] < seg.end_time and r["end_ms"] > seg.start_time]
                if not matches:
                    continue

                def project(timestamp: int, rep: dict) -> int:
                    fraction = max(0.0, min(1.0, (timestamp - rep["start_ms"]) / (rep["end_ms"] - rep["start_ms"])))
                    start = rep.get("dubbed_start_ms", rep["start_ms"])
                    end = rep.get("dubbed_end_ms", rep["end_ms"])
                    return round(start + fraction * (end - start))

                seg.start_time = project(seg.start_time, matches[0])
                seg.end_time = max(seg.start_time + 1, project(seg.end_time, matches[-1]))
            for current, following in zip(asr_data.segments, asr_data.segments[1:]):
                if current.end_time > following.start_time > current.start_time:
                    current.end_time = following.start_time
        if not is_json_sub:
            # Physical SRT lines describe display order, not source/target identity.
            physical_layout = SubtitleLayoutEnum.ORIGINAL_ON_TOP if has_second else SubtitleLayoutEnum.ONLY_ORIGINAL
            srt_path = synced_out_path.with_suffix(".srt")
            asr_data.save(str(srt_path), layout=physical_layout)
            return str(srt_path)
        json_path = synced_out_path.with_suffix(".json")
        if is_v2_json and not preserve_source_timing:
            # Top-level timing_clock/timing_state describe the untouched utterance
            # track; display cues have been projected to the dubbed timeline.
            asr_data.metadata["display_timing_clock"] = "dubbed_audio"
            asr_data.metadata["display_timing_state"] = "projected_to_dubbed_timeline"
        asr_data.remove_punctuation()
        asr_data.save(str(json_path))
        return str(json_path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        output.warn(f"Could not synchronize subtitles; preserving full input tracks: {exc}")
    return subtitle_path
