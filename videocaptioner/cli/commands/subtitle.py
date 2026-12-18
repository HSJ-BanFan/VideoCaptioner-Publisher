"""subtitle command — optimize and/or translate subtitle files."""

import os
from argparse import Namespace
from pathlib import Path
from typing import Optional

from videocaptioner.cli import exit_codes as EXIT
from videocaptioner.cli import output
from videocaptioner.cli.config import get
from videocaptioner.core.sidecar import find_metadata_file

# BCP 47 → TargetLanguage.value (Chinese label) mapping for internal use
_LANG_MAP = {
    "zh-Hans": "简体中文", "zh-Hant": "繁体中文",
    "en": "英语", "en-US": "英语(美国)", "en-GB": "英语(英国)",
    "ja": "日本語", "ko": "韩语", "yue": "粤语",
    "th": "泰语", "vi": "越南语", "id": "印尼语", "ms": "马来语", "tl": "菲律宾语",
    "fr": "法语", "de": "德语", "es": "西班牙语", "es-419": "西班牙语(拉丁美洲)",
    "ru": "俄语", "pt": "葡萄牙语", "pt-BR": "葡萄牙语(巴西)", "pt-PT": "葡萄牙语(葡萄牙)",
    "it": "意大利语", "nl": "荷兰语", "pl": "波兰语", "tr": "土耳其语",
    "el": "希腊语", "cs": "捷克语", "sv": "瑞典语", "da": "丹麦语",
    "fi": "芬兰语", "nb": "挪威语", "hu": "匈牙利语", "ro": "罗马尼亚语",
    "bg": "保加利亚语", "uk": "乌克兰语", "ar": "阿拉伯语",
    "he": "希伯来语", "fa": "波斯语",
}


def _resolve_target_language(code: str):
    """Resolve a BCP 47 code to a TargetLanguage enum value (case-insensitive)."""
    from videocaptioner.core.translate.types import TargetLanguage

    # Case-insensitive lookup in _LANG_MAP
    code_lower = code.lower()
    label = next((v for k, v in _LANG_MAP.items() if k.lower() == code_lower), None)
    if label:
        for lang in TargetLanguage:
            if lang.value == label:
                return lang

    # Fallback: try direct match against enum values
    for lang in TargetLanguage:
        if lang.value == code or lang.name.lower() == code.lower():
            return lang

    output.error(f"Unknown target language: {code}")
    output.hint(f"Supported codes: {', '.join(_LANG_MAP.keys())}")
    return None


def _find_auto_metadata_file(input_path: Path) -> Optional[Path]:
    """Auto-detect yt-dlp .info.json next to the input subtitle/media file."""
    return find_metadata_file(input_path, subtitle=True)


def run(args: Namespace, config: dict) -> int:
    input_path = Path(args.input)
    if not input_path.exists():
        output.error(f"Input file not found: {input_path}")
        return EXIT.FILE_NOT_FOUND

    from videocaptioner.cli.validators import validate_subtitle_input
    err = validate_subtitle_input(input_path)
    if err is not None:
        return err

    need_optimize = bool(get(config, "subtitle.optimize", True))
    if getattr(args, "optimize", False):
        need_optimize = True
    if getattr(args, "no_optimize", False):
        need_optimize = False

    need_translate = bool(get(config, "subtitle.translate", False))
    need_split = bool(get(config, "subtitle.split", True))
    if getattr(args, "no_split", False):
        need_split = False

    sentence_first = bool(get(config, "subtitle.sentence_first", False))
    if getattr(args, "sentence_first", False):
        sentence_first = True
    if getattr(args, "legacy_split", False):
        sentence_first = False

    display_split = bool(get(config, "subtitle.display_split", False))
    if getattr(args, "display_split", False):
        display_split = True

    arg_display_max_cjk = getattr(args, "display_max_cjk", None)
    display_max_cjk = int(
        arg_display_max_cjk
        if arg_display_max_cjk is not None
        else get(config, "subtitle.display_max_cjk", 24)
    )
    max_sentence_words_en = int(get(config, "subtitle.max_sentence_words_english", 28))
    max_sentence_chars_cjk = int(get(config, "subtitle.max_sentence_chars_cjk", 42))
    max_sentence_duration_ms = int(get(config, "subtitle.max_sentence_duration_ms", 10000))

    # If user explicitly specified translator or target language, enable translation
    explicitly_wants_translate = getattr(args, "translator", None) or getattr(args, "target_language", None)
    explicitly_no_translate = getattr(args, "no_translate", False)
    if explicitly_wants_translate and explicitly_no_translate:
        output.warn("--no-translate conflicts with --translator/--target-language; translation will be skipped")
        need_translate = False
    elif explicitly_no_translate:
        need_translate = False
    elif explicitly_wants_translate:
        need_translate = True

    translator_service = getattr(args, "translator", None) or get(config, "translate.service", "bing")
    target_lang_code = getattr(args, "target_language", None) or get(config, "translate.target_language", "zh-Hans")
    need_reflect = bool(getattr(args, "reflect", False) or get(config, "translate.reflect", False))

    auto_glossary = bool(get(config, "translate.auto_glossary", True))
    if getattr(args, "no_auto_glossary", False):
        auto_glossary = False

    glossary_file = str(getattr(args, "glossary", None) or get(config, "translate.glossary_file", "") or "")
    metadata_file = str(getattr(args, "metadata_file", None) or get(config, "translate.metadata_file", "") or "").strip()
    if metadata_file:
        metadata_file = str(Path(metadata_file).expanduser())
    context_file = str(getattr(args, "context_file", None) or get(config, "translate.context_file", "") or "")

    arg_chapter_minutes = getattr(args, "chapter_minutes", None)
    chapter_minutes = int(
        arg_chapter_minutes
        if arg_chapter_minutes is not None
        else get(config, "translate.chapter_minutes", 15)
    )

    echo_anchoring = bool(get(config, "translate.echo_anchoring", True))
    if getattr(args, "no_echo_anchoring", False):
        echo_anchoring = False

    targeted_repair = bool(get(config, "translate.targeted_repair", True))
    if getattr(args, "no_targeted_repair", False):
        targeted_repair = False

    arg_max_repair_ratio = getattr(args, "max_repair_ratio", None)
    max_repair_ratio = float(
        arg_max_repair_ratio
        if arg_max_repair_ratio is not None
        else get(config, "translate.max_repair_ratio", 0.05)
    )

    # Validate AFTER resolving the actual need_translate / need_optimize state
    needs_llm = need_optimize or (need_translate and translator_service == "llm")

    # Validate explicit V1.3 context/glossary/metadata file paths early (before LLM dispatch)
    if needs_llm:
        if glossary_file and not Path(glossary_file).exists():
            output.error(f"Glossary file not found: {glossary_file}")
            return EXIT.FILE_NOT_FOUND
        if context_file and not Path(context_file).exists():
            output.error(f"Context file not found: {context_file}")
            return EXIT.FILE_NOT_FOUND
        if metadata_file and not Path(metadata_file).exists():
            output.error(f"Metadata file not found: {metadata_file}")
            return EXIT.FILE_NOT_FOUND

    if needs_llm:
        from videocaptioner.cli.validators import validate_llm
        if not validate_llm(config):
            return EXIT.USAGE_ERROR
    if need_reflect and translator_service in ("bing", "google"):
        output.warn("--reflect only works with LLM translator, ignored for " + translator_service)
        need_reflect = False

    # Warn on conflicting/ignored options
    if not need_translate and getattr(args, "layout", None):
        output.warn("--layout has no effect without translation (no bilingual output)")
    prompt_arg = getattr(args, "prompt", None)
    prompt_file_arg = getattr(args, "prompt_file", None)
    if (prompt_arg or prompt_file_arg) and not needs_llm:
        output.warn("--prompt/--prompt-file only works with LLM optimizer/translator")

    thread_num = int(get(config, "subtitle.thread_num", 4))
    batch_size = int(get(config, "subtitle.batch_size", 20))
    max_cjk = int(get(config, "subtitle.max_word_count_cjk", 26))
    max_english = int(get(config, "subtitle.max_word_count_english", 20))

    # Validate numeric ranges
    if thread_num < 1:
        output.error("--thread-num must be at least 1")
        return EXIT.USAGE_ERROR
    if batch_size < 1:
        output.error("--batch-size must be at least 1")
        return EXIT.USAGE_ERROR
    if max_cjk < 1 or max_english < 1:
        output.error("--max-cjk and --max-english must be at least 1")
        return EXIT.USAGE_ERROR
    if chapter_minutes < 1:
        output.error("--chapter-minutes must be at least 1")
        return EXIT.USAGE_ERROR
    if not (0.0 <= max_repair_ratio <= 1.0):
        output.error("--max-repair-ratio must be between 0.0 and 1.0")
        return EXIT.USAGE_ERROR
    if display_max_cjk < 0:
        output.error("--display-max-cjk must be non-negative (0 disables display split)")
        return EXIT.USAGE_ERROR

    target_language = None
    if need_translate:
        target_language = _resolve_target_language(target_lang_code)
        if target_language is None:
            return EXIT.USAGE_ERROR
    out_fmt = get(config, "output.format", "srt")
    layout_str = get(config, "synthesize.layout", "target-above")
    verbose = getattr(args, "verbose", False)
    quiet = getattr(args, "quiet", False)

    # Build output path
    if args.output:
        out = Path(args.output)
        if out.is_dir() or str(args.output).endswith("/"):
            out.mkdir(parents=True, exist_ok=True)
            suffix = f"_{target_lang_code}" if need_translate else "_optimized"
            output_path = str(out / f"{input_path.stem}{suffix}.{out_fmt}")
        else:
            # If -o has no extension, auto-append from --format
            if not out.suffix:
                output_path = f"{args.output}.{out_fmt}"
            else:
                output_path = args.output
                ext = out.suffix.lstrip(".")
                if ext != out_fmt and out_fmt != "srt":
                    output.warn(f"--format {out_fmt} ignored; output format determined by -o extension (.{ext})")
    else:
        suffix = f"_{target_lang_code}" if need_translate else "_optimized"
        output_path = str(input_path.with_stem(input_path.stem + suffix).with_suffix(f".{out_fmt}"))

    # Validate output format
    from videocaptioner.cli.validators import validate_output_format
    err = validate_output_format(Path(output_path))
    if err is not None:
        return err
    is_json_output = Path(output_path).suffix.lower() == ".json"

    # Setup LLM environment
    llm_api_key = get(config, "llm.api_key", "")
    llm_api_base = get(config, "llm.api_base", "")
    llm_model = get(config, "llm.model", "")
    if llm_api_key:
        os.environ["OPENAI_API_KEY"] = llm_api_key
    if llm_api_base:
        os.environ["OPENAI_BASE_URL"] = llm_api_base

    # Load custom prompt (only if LLM features are needed)
    custom_prompt = getattr(args, "prompt", None) or ""
    prompt_file = getattr(args, "prompt_file", None)
    if prompt_file and needs_llm:
        p = Path(prompt_file)
        if not p.exists():
            output.error(f"Prompt file not found: {prompt_file}")
            return EXIT.FILE_NOT_FOUND
        custom_prompt = p.read_text(encoding="utf-8")


    if verbose:
        output.info(f"Optimize: {need_optimize}, Translate: {need_translate}, Sentence-first: {sentence_first}")
        if need_translate:
            output.info(f"Translator: {translator_service}, Target: {target_lang_code}")
        if needs_llm and llm_model:
            output.info(f"LLM: {llm_model} @ {llm_api_base}")

    # Load subtitle data
    from videocaptioner.core.asr.asr_data import ASRData
    asr_data = ASRData.from_subtitle_file(str(input_path))

    if len(asr_data.segments) == 0 and not quiet:
        output.warn(f"Input file contains 0 subtitle segments: {input_path}")

    progress = None if quiet else output.ProgressLine("Processing subtitles").start()
    _done_count = 0
    _total_count = max(len(asr_data.segments), 1)

    def callback(result):
        nonlocal _done_count
        if progress:
            _done_count += len(result) if hasattr(result, '__len__') else 1
            pct = min(int(_done_count / _total_count * 100), 95)
            progress.update(pct)

    from videocaptioner.core.split.utterance_projection import (
        resolve_utterance_display_config,
    )

    ud_config = resolve_utterance_display_config(config, args)
    speech_activity = None

    try:
        # Stage 1: Split — opt-in decoupled L4 utterances, opt-in --sentence-first,
        # or default SubtitleSplitter (26/20 natural semantic phrases).
        if need_split and ud_config.enabled:
            if progress:
                progress.update(5, "Grouping acoustic-syntactic utterances...")
            from videocaptioner.core.asr.speech_activity import (
                SpeechActivityTrack,
                find_parakeet_report_for_subtitle,
            )
            from videocaptioner.core.split.utterance_projection import (
                group_words_to_utterances,
            )

            pk_report = find_parakeet_report_for_subtitle(input_path)
            speech_activity = (
                SpeechActivityTrack.from_parakeet_report(pk_report)
                if pk_report is not None
                else SpeechActivityTrack.unavailable()
            )
            asr_data = group_words_to_utterances(
                asr_data,
                speech_activity=speech_activity,
                config=ud_config,
            )
            _total_count = max(len(asr_data.segments), 1)
        elif need_split and sentence_first:
            if progress:
                progress.update(5, "Grouping sentences...")
            from videocaptioner.core.split.sentence_grouper import (
                group_words_to_sentences,
            )
            asr_data = group_words_to_sentences(
                asr_data,
                max_words_en=max_sentence_words_en,
                max_chars_cjk=max_sentence_chars_cjk,
                max_duration_ms=max_sentence_duration_ms,
                llm_model=llm_model if needs_llm else None,
            )
            _total_count = max(len(asr_data.segments), 1)
        elif need_split and asr_data.is_word_timestamp():
            if progress:
                progress.update(5, "Splitting subtitles...")
            from videocaptioner.core.split.split import SubtitleSplitter
            splitter = SubtitleSplitter(
                thread_num=thread_num,
                model=llm_model,
                max_word_count_cjk=max_cjk,
                max_word_count_english=max_english,
            )
            asr_data = splitter.split_subtitle(asr_data)
            _total_count = max(len(asr_data.segments), 1)

        # Stage 2: Soft Context & Glossary Scan (BEFORE SubtitleOptimizer so ASR polish gets context)
        context_bundle = None
        if needs_llm:
            from videocaptioner.core.translate.glossary import (
                VideoContextBundle,
                load_context_file,
                load_glossary_file,
                load_metadata_file,
                scan_video_context,
            )

            base_glossary = load_glossary_file(Path(glossary_file)) if glossary_file else []

            if context_file:
                if progress:
                    progress.update(20, "Loading video context...")
                context_bundle = load_context_file(
                    Path(context_file),
                    base_glossary=base_glossary or None,
                )
            elif auto_glossary:
                video_metadata = None
                if metadata_file:
                    video_metadata = load_metadata_file(Path(metadata_file))
                else:
                    auto_info_path = _find_auto_metadata_file(input_path)
                    if auto_info_path is not None:
                        try:
                            video_metadata = load_metadata_file(auto_info_path)
                        except Exception as meta_exc:
                            if verbose:
                                output.warn(
                                    f"Failed to load auto-detected metadata {auto_info_path}: {meta_exc}"
                                )

                scan_target_language = target_language
                if scan_target_language is None:
                    from videocaptioner.core.translate.types import TargetLanguage
                    scan_target_language = (
                        _resolve_target_language(target_lang_code)
                        or TargetLanguage.SIMPLIFIED_CHINESE
                    )

                if progress:
                    progress.update(20, "Scanning video context & glossary...")
                context_bundle = scan_video_context(
                    asr_data,
                    model=llm_model,
                    target_language=scan_target_language,
                    base_glossary=base_glossary or None,
                    metadata=video_metadata,
                    chapter_minutes=chapter_minutes,
                    thread_num=thread_num,
                    cache_output_path=Path(output_path).with_suffix(".context.json"),
                )
            elif base_glossary:
                context_bundle = VideoContextBundle(glossary=base_glossary)

        # Stage 3: LLM subtitle optimization (enabled by default in V1.3.1)
        if need_optimize:
            if progress:
                progress.update(35, "Optimizing subtitles...")
            from videocaptioner.core.optimize.optimize import SubtitleOptimizer

            optimizer_prompt = custom_prompt
            if context_bundle is not None:
                from videocaptioner.core.translate.glossary import (
                    build_optimizer_reference_block,
                )
                ref_block = build_optimizer_reference_block(context_bundle)
                if ref_block:
                    optimizer_prompt = (
                        f"{custom_prompt.strip()}\n\n{ref_block}"
                        if custom_prompt.strip()
                        else ref_block
                    )

            optimizer = SubtitleOptimizer(
                thread_num=thread_num,
                batch_num=batch_size,
                model=llm_model,
                custom_prompt=optimizer_prompt,
                update_callback=callback,
            )
            asr_data = optimizer.optimize_subtitle(asr_data)
            # Preserve source punctuation before translation and in .json outputs
            if not need_translate and not is_json_output:
                asr_data.remove_punctuation()

        # Stage 4: Translate (echo anchoring + targeted structural repair + soft context)
        if need_translate and target_language is not None:
            if progress:
                progress.update(60, f"Translating to {target_lang_code}...")

            from videocaptioner.core.translate.factory import TranslatorFactory
            from videocaptioner.core.translate.types import TranslatorType

            type_map = {"llm": TranslatorType.OPENAI, "bing": TranslatorType.BING, "google": TranslatorType.GOOGLE}
            is_llm_translator = translator_service == "llm"
            pacing_hint = bool(get(config, "translate.pacing_hint", True))
            translator = TranslatorFactory.create_translator(
                translator_type=type_map.get(translator_service, TranslatorType.OPENAI),
                thread_num=thread_num,
                batch_num=batch_size,
                target_language=target_language,
                model=llm_model,
                custom_prompt=custom_prompt,
                is_reflect=need_reflect,
                update_callback=callback,
                echo_anchoring=echo_anchoring if is_llm_translator else False,
                enable_targeted_repair=targeted_repair if is_llm_translator else False,
                context_bundle=context_bundle if is_llm_translator else None,
                max_repair_ratio=max_repair_ratio,
                include_slot_durations=pacing_hint if is_llm_translator else False,
                sentence_aware_batching=ud_config.enabled if is_llm_translator else False,
            )
            asr_data = translator.translate_subtitle(asr_data)

        # Stage 5: Optional post-translation display projection/split & punctuation handling
        # (.json preserves full spoken punctuation 。？！ + original_subtitle for downstream dub)
        if ud_config.enabled and need_translate:
            if progress:
                progress.update(90, "Projecting bilingual display cues...")
            from videocaptioner.core.split.utterance_projection import (
                project_utterances_to_display_cues,
            )
            asr_data = project_utterances_to_display_cues(
                asr_data,
                config=ud_config,
                speech_activity=speech_activity,
                llm_model=llm_model if (translator_service == "llm" and llm_model) else None,
            )
        elif display_split and need_translate:
            if progress:
                progress.update(90, "Splitting subtitles for display...")
            from videocaptioner.core.split.sentence_grouper import (
                split_translated_sentences_for_display,
            )
            asr_data = split_translated_sentences_for_display(
                asr_data,
                max_display_cjk=display_max_cjk,
            )

        if need_translate and not is_json_output:
            asr_data.remove_punctuation()

        # Save output
        from videocaptioner.cli.validators import resolve_layout
        layout = resolve_layout(layout_str)
        asr_data.save(save_path=output_path, layout=layout)

        if progress:
            n = len(asr_data.segments)
            progress.finish(f"Done -> {output_path} ({n} segment{'' if n == 1 else 's'})")
        if quiet:
            print(output_path)
        return EXIT.SUCCESS

    except Exception as e:
        if progress:
            progress.fail(output.clean_error(str(e)))
        else:
            output.error(output.clean_error(str(e)))
        if verbose:
            import traceback
            traceback.print_exc()
        return EXIT.RUNTIME_ERROR
