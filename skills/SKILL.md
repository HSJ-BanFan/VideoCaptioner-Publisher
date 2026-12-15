---
name: videocaptioner
description: Process video subtitles, dubbing, clips, and Bilibili uploads — download videos, transcribe speech, optimize/translate subtitles, dub audio, extract semantic highlights, export video clips, burn styled subtitles into video, and prepare/validate/upload/reconcile Bilibili releases via CLI. Use when you need subtitles, transcription, translation, dubbing, subtitle styling, online video download, YouTube-clipper-style extraction, or agent-safe Bilibili publishing.
allowed-tools:
  - Bash(videocaptioner *)
  - Bash(ffprobe *)
  - Bash(ffmpeg -ss *)
  - Bash(yt-dlp *)
  - Bash(python skills/scripts/*.py *)
  - Bash(python3 skills/scripts/*.py *)
---

# VideoCaptioner CLI

AI-powered video captioning and clipping: download video → transcribe speech → analyze subtitles → select highlight chapters → clip segments → translate subtitles → burn styled subtitles.

## When to use

- User wants to **clip highlights or topic segments from a video** (YouTube-clipper workflow)
- User wants to **download and subtitle online videos**
- User wants to **add subtitles to a video**
- User wants to **transcribe audio/video** to text
- User wants to **translate subtitles** to another language
- User wants to **customize subtitle appearance** (colors, fonts, rounded backgrounds)
- User wants to make **short bilingual clips** from a long video

## YouTube 视频智能处理专家 Role

Use this Role when the input is a YouTube URL and the user wants translation, subtitles, bilingual hard-subtitled video, chapter clipping, or YouTube-clipper-style output.

Role 只负责编排 VideoCaptioner commands and helper scripts，不重新定义字幕合并、拆分、时间轴算法；those remain inside `videocaptioner subtitle` and existing VideoCaptioner internals.

### Intent routing

If the user provides only a YouTube URL or says only "download", ask whether they want download-only output or translation/subtitle processing.

Translation triggers:

```text
翻译、字幕、双语、中文、zh-Hans、外语、看不懂、生成字幕、烧录字幕
```

Clipping triggers:

```text
剪辑、切片、裁剪、clip、shorts、提取片段、高光、章节
```

## Before you start

B站成片投稿首选本项目的 `publish` 命令。发布、恢复不确定上传或置顶时间目录时，读 [投稿工作流](../docs/bilibili-publishing.md)，按 `init → validate → upload dry-run → authorized upload → reconcile → followup` 执行。`followup` 只做一次有时间预算的回读与已授权评论写入；保留回执，审核等待由下一次调用继续。技能安装副本不包含文档时，从 VideoCaptioner-Publisher 仓库读取该文档。

**Always run `videocaptioner <command> --help` first** to check the latest options and defaults before executing a command. The examples below are common patterns, but --help is the source of truth.

- Install: `pip install videocaptioner`
- FFmpeg required for clipping and video synthesis (`brew install ffmpeg` on macOS)
- **Free (no API key):** transcription (bijian/jianying), translation (Bing/Google)
- **Requires LLM API key:** subtitle optimization, subtitle re-segmentation, LLM translation. Set via `OPENAI_API_KEY` env var or `--api-key` flag
- Repo `skills/` directory is source of truth. Sync to `.claude/skills/videocaptioner/` only after implementation and tests pass so installed skill stays consistent.
- Skill helper scripts live in `skills/scripts/` in this repository. When installed to Claude Code, copy the whole `skills/` directory so all scripts remain available.

## Video production modes

Use `process --mode` for an opt-in production recipe. Omitting it preserves existing defaults.

| Mode | Audio | Hard subtitles |
| --- | --- | --- |
| `subtitle-bilingual` | Original audio, no dubbing | Chinese above English |
| `dub-clean` | Chinese dub only | Chinese above English |
| `dub-wilderness` (`voiceover`, `discovery`) | Chinese dub with original audio ducked | Chinese only |
| `dub-wilderness-bilingual` (`voiceover-bilingual`) | Chinese dub with original audio ducked | Chinese above English |

```bash
videocaptioner process video.mp4 --mode subtitle-bilingual
videocaptioner process video.mp4 --mode voiceover-bilingual --audio-mix-preset balanced
videocaptioner process video.mp4 --mode dub-wilderness --style bilingual-bar
videocaptioner synthesize video.mp4 -s bilingual.json --subtitle-mode hard --layout target-above --style bilingual-clean
videocaptioner dub bilingual.json --video video.mp4 --audio-mode duck --audio-mix-preset wilderness
videocaptioner dub bilingual.json --video video.mp4 --audio-mix-preset clean-tech
```

Configure a recipe with `production.mode` or `VIDEOCAPTIONER_PRODUCTION_MODE`. A recipe supplies defaults at its config layer; explicit values in that layer win, and higher layers override lower layers (CLI > environment > file). Selecting a new mode or audio mix preset resets inherited gain overrides; explicit gains in the same or a higher layer win. Explicit flags such as `--style`, `--layout`, `--audio-mode`, `--audio-mix-preset`, `--dub-preset`, `--no-synthesize`, and `--dub-only` take precedence.

`--audio-mix-preset` on `dub` and `process` accepts `wilderness` (`discovery`), `balanced`, `subtle`, `clean` (`dub-only`), and `clean-tech`. Selecting a preset that includes original audio defaults to `duck` at that config layer; an explicit `--audio-mode replace` wins. `clean` always produces pure dub. `wilderness`, `balanced`, and `subtle` duck the full original track with an 1800 Hz vocal-presence dip and target -16 LUFS / -1.5 dBTP; this is not stem separation. `clean-tech` reproduces the approved preview's gains (original 0.45, dub 1.38) and faster sidechain envelope, skips vocal EQ and loudness normalization, and uses `alimiter=limit=0.95`. Explicit `dub --original-volume` and `--dubbed-volume` replace the preset gains; omitted gain flags preserve the preset's weights. Short dubs are padded so original ambience continues; longer dubs extend the video by holding its last frame. Missing original audio falls back to pure dub.

`--style bilingual-clean` uses crisp Microsoft YaHei Chinese and Segoe UI English, with the approved outline/shadow proportions. `--style bilingual-bar` adds translucent dark bars. Use `style list` and `style show bilingual-clean` to inspect presets. Keep bilingual pipeline intermediates as structured JSON so source and target track identity survives dubbing and rendering; apply semantic layout only at export/render time. Standalone `synthesize` honors its selected layout for SRT as well as JSON. When `process` synchronizes physical bilingual SRT, its synthesis handoff uses `source-above` to preserve that file's existing line order.

---

## YouTube-clipper-style workflow

Use this workflow when the user wants useful short clips from an online or local long video. This integrates the reference YouTube clipper skill pattern with VideoCaptioner's existing CLI instead of duplicating download, translation, and subtitle burning logic.

### Phase 1: Environment check

```bash
videocaptioner --help
videocaptioner download --help
videocaptioner transcribe --help
videocaptioner subtitle --help
videocaptioner synthesize --help
ffprobe -version
ffmpeg -version
```

If hard subtitles are requested, confirm FFmpeg has subtitle filter support:

```bash
ffmpeg -filters 2>&1 | grep subtitles
```

Look for `subtitles` filter in output. If missing, tell the user to install an FFmpeg build with libass support (`brew install ffmpeg-full` on macOS, `sudo apt install ffmpeg libass-dev` on Ubuntu).

### Phase 2: Get source video

`videocaptioner download` 默认保存视频同 stem 的公开 `.info.json` metadata 和封面。用 `--no-metadata` 或 `--no-thumbnail` 跳过。FFmpeg 可用时封面转为 JPEG，否则保留原格式；封面下载或转换失败仍保留视频。`process` 为最终输出保留同 stem 的 sidecar，`publish init` 自动匹配同 stem metadata 和封面，显式 `--metadata-file`、`--cover` 优先。目录截图和不相关的 `source.*` 不会被选中。

For online video, use browser-cookie auto-detection by default. Supported browsers: firefox、chrome、edge. The `--cookies-from-browser` flag reuses the logged-in browser session to bypass age-gating and 403 errors.

```bash
# List available formats with cookies
yt-dlp --cookies-from-browser <browser> -F "VIDEO_URL"

# Download with auto-detected cookies
videocaptioner download "VIDEO_URL" --cookies-from-browser firefox

# Inspect subtitle tracks; apply the source-priority gate below before downloading
yt-dlp --cookies-from-browser <browser> --list-subs --skip-download "VIDEO_URL"
```

If YouTube returns `HTTP Error 403: Forbidden`, retry with a lower-resolution format:

```bash
videocaptioner download "VIDEO_URL" --cookies-from-browser firefox -f "18/best[height<=360]"
```

If YouTube is blocked in the current network, set proxy env vars before running download:

```bash
# PowerShell
$env:HTTP_PROXY="http://127.0.0.1:7897"
$env:HTTPS_PROXY="http://127.0.0.1:7897"
$env:ALL_PROXY="http://127.0.0.1:7897"
videocaptioner download "VIDEO_URL" --cookies-from-browser firefox
```

If download quality or availability looks suspicious, use these recovery commands and checks:

```powershell
python -m pip install -U yt-dlp
videocaptioner download "VIDEO_URL" --cookies-from-browser firefox --proxy http://127.0.0.1:7897
videocaptioner download "VIDEO_URL" --cookies-from-browser firefox --proxy http://127.0.0.1:7897 -f "18/best[height<=360]"
```

- `HTTP Error 429` means current exit IP may be rate-limited by YouTube. Switch proxy node or retry later.
- `Sign in to confirm you're not a bot` means retry with browser cookies and switch proxy node or network exit.
- If video download keeps failing but subtitle tracks are still available, subtitle-only path can continue first and video synthesis can happen later.

For local video, use the provided file path. Then inspect media details:

```bash
ffprobe input.mp4
```

Report duration, video stream, audio stream, and any obvious format issues.

### YouTube subtitle source priority

1. 原语言作者提供且质量合格的人工字幕（VTT/SRT 均可，格式不决定质量）。核对字幕轨来源、语言、正文覆盖、与原声的一致性及时间轴；`subtitles` 中存在人工轨只说明它不是自动轨，不足以证明作者来源或质量合格。
2. 没有合格作者字幕时，运行完整视频 ASR，使用项目已配置的引擎，再进入分段、优化、翻译、配音和合成流程。只有自动轨、人工字幕缺失／质量不合格或来源无法确认，均走此分支；ASR 因引擎、语言或服务不可用而失败时，报告实际阻塞。

**不使用 YouTube 自动字幕作为制作输入或兜底**。读取下载元数据时区分 `subtitles` 和 `automatic_captions`，不根据 `en`、`en-orig` 等文件名猜测来源；ASR 失败也不回退到自动轨。用户请求视频制作已包含这条 ASR 分支，不另行询问是否启用。

质量检查在新工作副本上进行，原始字幕保留用于溯源。确认是非正文的译者署名／联系方式不进入翻译、配音或硬字幕；真实口播中的姓名／邮箱仍是正文，不能按关键词一律删除。字幕超出真实视频时长时，先核对原因，不能通过截断课程正文、延长视频或提高配音倍率掩盖输入问题。

在运行 manifest／制作台账记录最终来源（`author_subtitle` 或 `asr`）、原文件 hash、字幕轨／引擎和质量检查依据；不复用来源不合格的旧 processed.json 继续正式制作。只有来源选择和质量检查均通过，才进入下一阶段。

CLI、GUI 与批量制作共用 `videocaptioner.core.caption_source` 门禁。下载的人工轨只是候选；完成作者来源和全文／原声质量核验后，对干净工作副本记录审核：

```bash
videocaptioner caption-source review input.mp4 clean_author.srt --language en --authorship-evidence "<来源核验依据>" --quality-evidence "<全文与原声质量核验依据>"
videocaptioner caption-source select input.mp4
videocaptioner process input.mp4 --mode voiceover-bilingual -o new_output/
```

审核默认写入媒体旁的 `<stem>.caption-source.json`，绑定视频与字幕 hash；可用 `process --source-review FILE` 指定其他审核记录。`caption-source review` 记录已完成的核验，不会自行证明作者身份；证据不得凭空填写。审核缺失、来源类型错误、文件变更或时间轴异常时，`process` 和 GUI 自动走配置好的 ASR；换用非默认音轨的 GUI 任务也重新转录。批量制作调用 `process`，不要按视频编号或字幕文件名直接选旧输入。单独的 `subtitle`／`dub` 是用户指定字幕的工具，不作为绕过制作来源门禁的批量入口。

### LLM config check before subtitle processing

Before running any LLM-dependent subtitle command (`--translator llm` or subtitle optimization), verify the LLM configuration:

```bash
videocaptioner config show
```

If the API key, base URL, or model is missing, set them:

```bash
videocaptioner config set llm.api_key <key>
videocaptioner config set llm.api_base <url>
videocaptioner config set llm.model <model-name>
```

Alternatively, set the environment variable in your shell:

```bash
# PowerShell
$env:OPENAI_API_KEY = "<key>"
# CMD
set OPENAI_API_KEY=<key>
# Bash
export OPENAI_API_KEY="<key>"
```

**Warning:** Never print or persist real API keys in output files, logs, or screenshots.

### Phase 3: Create full-video subtitles before clipping

After the source-priority gate above, process the full accepted author subtitle or full-video ASR result before extracting chapters. Preserve full-video context through segmentation, optimization and translation; chapter extraction uses the processed master subtitle, not per-chapter raw input.

Recommended high-quality order:

```text
qualified full author subtitle / full-video ASR result
→ subtitle segmentation
→ LLM optimization
→ LLM translation
→ full high-quality SRT/VTT
→ chapter subtitle extraction
→ video clipping
→ subtitle synthesis
```

For the author-subtitle branch, download only the verified original-language manual track (`<source-language>` is the selected track code):

```bash
yt-dlp --cookies-from-browser <browser> --write-subs --sub-langs "<source-language>" --sub-format "vtt" --skip-download "VIDEO_URL"
```

Then run VideoCaptioner's high-quality subtitle pipeline on the full subtitle file:

```bash
videocaptioner subtitle raw_subtitle.vtt --translator llm --target-language zh-Hans --layout target-above --reflect -o subtitles/bilingual.srt
```

Derive separate mono-lingual tracks from the bilingual SRT:

```bash
python3 skills/scripts/derive_bilingual_tracks.py subtitles/bilingual.srt subtitles/zh-Hans.srt subtitles/optimized_source.srt
```

The bilingual SRT is the source of truth: line 1 is target Chinese, line 2+ is optimized source. The same workflow applies when the input is SRT instead of VTT.

For the ASR branch selected above, transcribe the full video using the configured engine (omit `--asr` to retain that configuration):

```bash
videocaptioner transcribe input.mp4 -o input.srt
```

Confirm that the configured engine supports the source language using `videocaptioner transcribe --help`; if it cannot run, report the blocker rather than substituting downloaded captions.

### Phase 4: Clipping analysis contract

Analyze video metadata plus original captions. Present chapter candidates in Chinese (or the user's preferred language). Default chaptering goal: 覆盖全片章节，尽量完整.

Output directory layout for each processed video:

```text
<video_id_sanitized_title>/
├── raw/                    — Original downloaded video and raw subtitles
├── subtitles/              — Processed subtitle files
│   ├── bilingual.srt       — Full-video bilingual subtitles (source of truth)
│   ├── zh-Hans.srt         — Chinese-only subtitle track
│   └── optimized_source.srt — Optimized source-language subtitle track
├── video/                  — Full processed video (if burned)
├── clips/                  — Per-chapter clip directories
│   └── <chapter_title>/
│       ├── clip.mp4        — Lossless-cut video clip
│       └── subtitled.mp4   — Hard-subtitled clip (if burned)
├── summary.md              — Workflow summary
└── metadata.json           — Video metadata and chapter definitions
```

First, run the analyze script to get structured subtitle data:

```bash
python3 skills/scripts/analyze_subtitles.py input.srt
```

This outputs JSON with `total_duration`, `count`, and `text_content` (timestamped, chunked for LLM reading). **Read and analyze this output:**

- Understand content semantics and topic transition points.
- Identify natural boundaries where topics shift.
- Propose chapters at **2-5 minute** granularity (avoid mechanical time-splitting).
- Ensure all content is covered with no gaps.

For each chapter, generate:

- **Title**: concise topic summary (10-20 chars recommended)
- **Time range**: start and end timestamps (format: `HH:MM:SS.mmm`)
- **Overview**: 1-2 sentences summarizing the segment (50-100 chars)
- **Keywords**: 3-5 core concept words

Present candidates clearly:

```text
1. [00:01:23.000 - 00:03:45.000] Main idea title
   Overview: What this segment says and why it stands alone.
   Keywords: keyword1, keyword2, keyword3

2. [00:08:10.000 - 00:10:40.000] Second clip title
   Overview: Another coherent topic or strong quote moment.
   Keywords: keyword1, keyword2, keyword3
```

Ask the user to confirm clip selections and processing options before executing any export commands (unless user already supplied exact timestamps):

- Which clips to export? (select by number, supports multi-select)
- Export original clip only?
- Extract matching subtitle clip?
- Translate subtitle clip? (target language?)
- Burn hard subtitles into video?
- Generate social media summary?

### Phase 5: Export selected clips

For each confirmed clip, create a dedicated output directory and run:

```bash
# 1. Lossless video clip
python3 skills/scripts/clip_video.py input.mp4 00:01:23.000 00:03:45.000 clips/Main_Idea/clip.mp4

# 2. One-off subtitle segments from full-video master subtitles, with timestamps reset to 00:00:00
python3 skills/scripts/extract_subtitle_clip.py input_bilingual.srt 00:01:23.000 00:03:45.000 clips/Main_Idea/clip_bilingual.srt
python3 skills/scripts/extract_subtitle_clip.py input_zh.srt 00:01:23.000 00:03:45.000 clips/Main_Idea/clip_zh.srt
```

For many chapters, write or reuse a `manifest.json` with `index`, `title`, `start`, `end`, and `directory`, then batch-cut subtitles from the full-video master SRT files:

```bash
python3 skills/scripts/batch_extract_subtitle_clips.py input_bilingual.srt clips/manifest.json clips --output-name clip_bilingual.srt
python3 skills/scripts/batch_extract_subtitle_clips.py input_zh.srt clips/manifest.json clips --output-name clip_zh.srt
```

If only original-language subtitles are needed, extract from the full processed original-language subtitle instead. Avoid extracting from raw YouTube VTT unless the user explicitly accepts lower subtitle quality.

For direct FFmpeg clipping without helper script:

```bash
ffmpeg -ss 00:01:23.000 -i input.mp4 -t 00:02:22.000 -c copy -y clips/Main_Idea/clip.mp4
```

Use `-t` duration after calculating `end - start`; avoid passing unvalidated timestamps from user text directly into shell commands.

### Phase 6: Default bilingual hard-subtitle burn-in

For each clip, burn the bilingual subtitle track into the video by default:

```bash
videocaptioner synthesize clips/Main_Idea/clip.mp4 -s clips/Main_Idea/clip_bilingual.srt --subtitle-mode hard --quality high -o clips/Main_Idea/subtitled.mp4
```

If ASS rendering hits GPU or CUDA issues, retry on CPU:

```powershell
videocaptioner synthesize video/source.mp4 -s subtitles/bilingual.srt --subtitle-mode hard --quality high --no-hwaccel -o video/subtitled.mp4
```

If the user prefers to keep the original clip without burned subtitles (e.g., for storage optimization or separate subtitle delivery), skip synthesize entirely and deliver `clip.mp4` plus external subtitle files.

For styled output, use `videocaptioner style` and `--style` / `--render-mode` / `--style-override` as needed.

### Phase 7: Optional social media summary

Generate a markdown summary for each clip:

```bash
python3 skills/scripts/generate_summary.py \
  --title "Main idea title" \
  --overview "What this segment says and why it stands alone." \
  --keywords "keyword1,keyword2,keyword3" \
  --time-range "00:01:23-00:03:45" \
  --video-title "Original Video Title" \
  --output clips/Main_Idea/summary.md
```

### Phase 8: Output report

Show the complete file tree per clip:

```text
Output directory: clips/Main_Idea/
├── clip.mp4              — Original clip (lossless cut)
├── clip_bilingual.srt    — Bilingual subtitles (timestamps reset)
├── clip_zh.srt           — Target-language subtitle segment
├── subtitled.mp4         — Hard-subtitled clip (if burned)
└── summary.md            — Social media summary (if generated)
```

Offer to continue with other selected clips or exit.

---

## Helper scripts

| Script | Purpose |
|--------|---------|
| `skills/scripts/clip_video.py` | Validate timestamps, calculate duration, and run `ffmpeg -ss ... -t ... -c copy` with list-style subprocess args |
| `skills/scripts/extract_subtitle_clip.py` | Extract overlapping SRT subtitles for a time range and reset clip timestamps to `00:00:00,000` |
| `skills/scripts/batch_extract_subtitle_clips.py` | Batch-cut a full processed SRT into chapter SRT files using a manifest with `index`, `title`, `start`, `end`, and `directory` |
| `skills/scripts/analyze_subtitles.py` | Parse SRT, output structured JSON with timestamped text chunks for AI semantic chapter analysis |
| `skills/scripts/generate_summary.py` | Generate markdown social media summary from chapter title, overview, keywords, and time range |
| `skills/scripts/derive_bilingual_tracks.py` | Split bilingual SRT into separate target-language and optimized source-language tracks |
| `skills/scripts/generate_workflow_report.py` | Generate a workflow report summarizing all processing steps and output files |

These scripts are intentionally small. VideoCaptioner already provides download, ASR, translation, style, and subtitle burn-in commands.

## Common scenarios

### 1. Give a Chinese video English subtitles (one command, all free)

```bash
videocaptioner process video.mp4 --asr bijian --translator bing --target-language en \
  --subtitle-mode hard --quality high -o output.mp4
```

### 2. Transcribe a video to SRT (free)

```bash
videocaptioner transcribe video.mp4 --asr bijian -o output.srt

# Output as JSON format to a directory
videocaptioner transcribe video.mp4 --asr bijian --format json -o ./subtitles/
```

### 3. Translate existing subtitles

```bash
# Free Bing → English, bilingual output with translation above original
videocaptioner subtitle input.srt --translator bing --target-language en --layout target-above -o translated.srt

# Free Google → Japanese, translation only (discard original text)
videocaptioner subtitle input.srt --translator google --target-language ja --no-optimize --layout target-only -o output_ja.srt

# High quality LLM translation with reflective mode
videocaptioner subtitle input.srt --translator llm --target-language en --reflect \
  --api-key $OPENAI_API_KEY -o output_en.srt
```

### 4. Full pipeline with beautiful styled subtitles

```bash
# Anime-style subtitles (warm color + orange outline), high quality video
videocaptioner process video.mp4 --asr bijian --translator bing --target-language ja \
  --subtitle-mode hard --style anime --quality high -o output_ja.mp4

# Modern rounded background subtitles
videocaptioner process video.mp4 --asr bijian --translator google --target-language ko \
  --subtitle-mode hard --render-mode rounded -o output_ko.mp4

# Custom colors: white text with red outline, ultra quality
videocaptioner process video.mp4 --asr bijian --translator bing --target-language en \
  --subtitle-mode hard --quality ultra \
  --style-override '{"outline_color": "#ff0000", "primary_color": "#ffffff"}' -o output_en.mp4
```

### 5. Subtitle only, output as ASS format (no video synthesis)

```bash
videocaptioner process video.mp4 --asr bijian --translator bing --target-language en \
  --format ass --no-synthesize -o ./output/
```

### 6. Step-by-step control (transcribe → translate → synthesize separately)

```bash
# Step 1: Transcribe
videocaptioner transcribe video.mp4 --asr bijian -o video.srt

# Step 2: Translate (bilingual, translation above original)
videocaptioner subtitle video.srt --translator bing --target-language en --layout target-above -o video_en.srt

# Step 3: Burn into video with rounded background, high quality
videocaptioner synthesize video.mp4 -s video_en.srt --subtitle-mode hard \
  --render-mode rounded --quality high -o video_with_subs.mp4
```

### 7. Process audio file (auto-skips video synthesis)

```bash
videocaptioner process podcast.mp3 --asr bijian --translator bing --target-language en -o ./output/
```

### 8. Transcribe other languages (whisper-api)

```bash
videocaptioner transcribe french_video.mp4 --asr whisper-api \
  --whisper-api-key $OPENAI_API_KEY --language fr -o french.srt
```

### 9. Only optimize subtitles with LLM (fix ASR errors, no translation)

```bash
videocaptioner subtitle raw_subtitle.srt --no-translate --api-key $OPENAI_API_KEY -o optimized.srt
```

### 10. Custom rounded background style with custom font

```bash
videocaptioner synthesize video.mp4 -s subtitle.srt --subtitle-mode hard \
  --style-override '{"text_color": "#ffffff", "bg_color": "#000000cc", "corner_radius": 10, "font_size": 36}' \
  --font-file ./NotoSansSC.ttf --quality high -o styled_video.mp4
```

### 11. Clip confirmed timestamps from a local video

```bash
python3 skills/scripts/clip_video.py video.mp4 00:05:00.000 00:07:30.000 clips/topic/clip.mp4
python3 skills/scripts/extract_subtitle_clip.py video_bilingual_master.srt 00:05:00.000 00:07:30.000 clips/topic/bilingual.srt
```

### 12. Create bilingual hard-subtitled short clips

```bash
videocaptioner subtitle video.vtt --translator llm --target-language zh-Hans --layout target-above --reflect -o video_bilingual_master.srt
python3 skills/scripts/extract_subtitle_clip.py video_bilingual_master.srt 00:05:00.000 00:07:30.000 clips/topic/bilingual.srt
videocaptioner synthesize clips/topic/clip.mp4 -s clips/topic/bilingual.srt --subtitle-mode hard --quality high -o clips/topic/subtitled.mp4
```

### 13. Publish a finished video to Bilibili (CLI-only, agent-safe)

All `videocaptioner publish` subcommands emit single-object JSON on stdout and diagnostics on stderr.

```bash
# 1. Scaffold an editable publish_plan.json from a finished video (offline)
videocaptioner publish init dubbed_preview.mp4 -o ./release --metadata-file source.info.json --cover cover.jpg

# 2. Edit ./release/publish_plan.json (title, desc, tags, tid, source, copyright), then validate offline
videocaptioner publish validate ./release

# 3. Preview the exact upload command (dry-run by default; never reads cookies or calls biliup)
videocaptioner publish upload ./release

# 4. Execute a private upload (is_only_self=1) ONLY after explicit user authorization
videocaptioner publish upload ./release --cookie-file /path/to/cookies.json --exec

# 5. Public visibility (is_only_self=0) requires separate explicit user authorization
videocaptioner publish upload ./release --cookie-file /path/to/cookies.json --exec --confirm-public

# 6. If an upload times out or returns status="uncertain", reconcile remotely BEFORE any retry
videocaptioner publish reconcile ./release --cookie-file /path/to/cookies.json

# 7. Inspect local workspace & receipt state offline at any time
videocaptioner publish status ./release
```

Agent safety rules for `publish`:
- Never open, print, or paste Bilibili cookie file contents into prompts, logs, or `publish_plan.json`.
- Never pass `--exec` without explicit user authorization, and never pass `--confirm-public` without separate explicit user authorization for public visibility.
- If `publish upload --exec` ends in `uncertain` or `awaiting_human`, run `publish reconcile` first. Even if remote readback reports `not_found`, the upload stays fenced because Bilibili listings can lag — only pass `--allow-retry` after the user confirms in Bilibili Creator Center that no upload landed.
- Never attempt to bypass captcha, login refresh, or risk-control challenges (`status="awaiting_human"`).

## Command reference

| Command | Purpose |
|---------|---------|
| `transcribe` | Speech → subtitles. Engines: `bijian`(free) `jianying`(free) `whisper-api` `whisper-cpp` |
| `subtitle` | Optimize (LLM) and/or translate (LLM/Bing/Google) subtitle files |
| `dub` | Generate timed dubbed audio/video from subtitles |
| `synthesize` | Burn subtitles into video with customizable styles |
| `process` | Full pipeline: transcribe → optimize → translate → synthesize |
| `download` | Download video from YouTube, Bilibili, etc. |
| `publish` | Agent-first Bilibili release workflow (`init` `validate` `upload` `reconcile` `status`) |
| `config` | Manage settings (`show` `set` `get` `path` `init`) |
| `doctor` | Diagnose local dependencies, tools, and config |
| `style` | List all subtitle style presets with parameters |

Run `videocaptioner <command> --help` for full options.

## Subtitle styles

Two rendering modes for beautiful subtitles:

**ASS mode** (default) — outline/shadow style:
- Presets: `default` (white+black outline), `anime` (warm+orange outline), `vertical` (portrait videos)
- Customizable fields: `font_name`, `font_size`, `primary_color`, `outline_color`, `outline_width`, `bold`, `spacing`, `margin_bottom`

**Rounded mode** — modern rounded background boxes:
- Preset: `rounded` (dark text on semi-transparent background)
- Customizable fields: `font_name`, `font_size`, `text_color`, `bg_color` (#rrggbbaa), `corner_radius`, `padding_h`, `padding_v`, `margin_bottom`

Style options only work with `--subtitle-mode hard`.

## Target languages

BCP 47 codes: `zh-Hans` `zh-Hant` `en` `ja` `ko` `fr` `de` `es` `ru` `pt` `it` `ar` `th` `vi` `id` and 23 more.

## Environment variables

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | LLM API key |
| `OPENAI_BASE_URL` | LLM API base URL |
| `VIDEOCAPTIONER_BILI_COOKIE_FILE` | External `biliup` cookie JSON file reference for `publish` |
| `VIDEOCAPTIONER_BILIUP_BIN` | Override `biliup` executable path |
| `VIDEOCAPTIONER_BILI_PROXY` | Optional proxy URL for `biliup` |

## Exit codes

`0` success · `2` bad arguments · `3` file not found · `4` missing dependency · `5` runtime error

## Tips

- Use `-q` for scripting (stdout = result path only)
- Bing/Google translation is free, no API key needed
- `bijian`/`jianying` ASR is free but only supports Chinese & English
- Run `videocaptioner style` to see all style presets
- For clipper workflows, always confirm semantic clip boundaries with the user before exporting unless exact timestamps were provided
- On macOS, `ffmpeg-full` is required for subtitle burning (`brew install ffmpeg-full`)

## Local Parakeet v3

Use the optional `parakeet` extra (`uv sync --extra parakeet`) and explicitly select `--asr parakeet-v3`; other ASR defaults remain unchanged. CLI transcribe/process and GUI share `TranscribeConfig.parakeet`. Configure a local supported community v3 model directory and official Silero ONNX file; see `docs/cli.md` for the pinned revision, CUDA 12/cuDNN 9 requirements, all settings and commands. Missing dependencies/model or incompatible CUDA must fail with an actionable error; never silently choose CPU or another engine.

Silero VAD selects pause boundaries within a maximum of 30 seconds. It preserves all input samples including silence and low-volume audio; it does not filter to speech-only intervals. Keep the `.parakeet.json`, `.chunks/` raw tokens/starts, VAD probabilities and offsets. P3 v3 detects language automatically in this runtime and receives no prompt/context/hotwords. TDT word ends are derived and bounded, with raw values and adjustment reasons retained; timestamps are not proof of correct acoustic alignment. Fresh full production must still pass the author-caption/ASR source gate and keep bilingual display on the source clock.
