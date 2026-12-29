# VideoCaptioner CLI

## 安装

```bash
pip install videocaptioner          # CLI + GUI 桌面版
```

免费功能（转录、必应/谷歌翻译）无需任何配置，安装后直接使用。
需要桌面版时运行 `videocaptioner-gui`、`videocaptioner gui`，或直接运行无参数的 `videocaptioner`。

---

## 快速开始

```bash
# 语音转字幕（免费）
videocaptioner transcribe video.mp4 --asr bijian

# 翻译字幕（免费必应翻译）
videocaptioner subtitle input.srt --translator bing --target-language en

# 全流程：转录 → 优化 → 翻译 → 合成
videocaptioner process video.mp4 --asr bijian --translator bing --target-language ja

# 给视频加字幕
videocaptioner synthesize video.mp4 -s subtitle.srt --subtitle-mode hard

# 根据字幕生成配音音轨（默认 Edge TTS，无需 API key）
videocaptioner dub subtitle.srt -o dub.wav

# 全流程：视频 → 转录 → 翻译 → 配音视频
videocaptioner process video.mp4 --translator bing --to zh-Hans \
  --dub-only
```

---

## 命令

### `transcribe` — 语音转字幕

将音视频文件转为字幕文件。支持 mp3/wav/mp4/mkv 等格式，视频自动提取音频。

```bash
videocaptioner transcribe <文件> [选项]
```

| 选项 | 说明 |
|------|------|
| `--asr` | ASR 引擎：`bijian`(默认,免费) `jianying`(免费) `whisper-api` `whisper-cpp`。bijian/jianying 仅支持中英文，其他语言用 whisper-api 或 whisper-cpp |
| `--language CODE` | 源语言 ISO 639-1 代码，如 `zh` `en` `ja`，或 `auto`（默认） |
| `--word-timestamps` | 输出词级时间戳（配合字幕断句使用） |
| `--whisper-api-key` | Whisper API 密钥（仅 `--asr whisper-api`） |
| `--whisper-api-base` | Whisper API 地址 |
| `--whisper-model` | Whisper 模型名（whisper-api 默认 whisper-1，whisper-cpp 默认 large-v2） |
| `-o PATH` | 输出文件或目录路径 |
| `--format` | 输出格式：`srt`(默认) `ass` `txt` `json` |

---

### `subtitle` — 字幕优化与翻译

处理字幕文件，支持三个步骤：

1. **断句** — 按语义重新分割字幕（LLM）
2. **优化** — 修正 ASR 错误、标点、格式（LLM）
3. **翻译** — 翻译到其他语言（LLM / 必应 / 谷歌）

默认开启优化和断句，翻译默认关闭。指定 `--translator` 或 `--target-language` 自动开启翻译。

```bash
videocaptioner subtitle <字幕文件> [选项]
```

| 选项 | 说明 |
|------|------|
| `--translator` | 翻译服务：`llm`(默认) `bing`(免费) `google`(免费) |
| `--target-language CODE` | 目标语言 BCP 47 代码：`zh-Hans` `en` `ja` `ko` `fr` `de` 等 |
| `--no-optimize` | 跳过优化 |
| `--no-translate` | 跳过翻译 |
| `--no-split` | 跳过断句 |
| `--reflect` | 反思式翻译（仅 LLM，质量更高但更慢） |
| `--layout` | 双语布局：`target-above` `source-above` `target-only` `source-only` |
| `--prompt TEXT` | 自定义提示词（辅助 LLM 优化/翻译） |
| `--api-key` | LLM API 密钥（或设置 `OPENAI_API_KEY` 环境变量） |
| `--api-base` | LLM API 地址（或设置 `OPENAI_BASE_URL` 环境变量） |
| `--model` | LLM 模型名（如 gpt-4o-mini） |

---

### `synthesize` — 字幕合成到视频

将字幕烧录到视频中，支持美观的样式化字幕。

```bash
videocaptioner synthesize <视频> -s <字幕> [选项]
```

| 选项 | 说明 |
|------|------|
| `-s FILE` | **必填**，字幕文件 |
| `--subtitle-mode` | `soft`(默认,嵌入轨道) 或 `hard`(烧录画面) |
| `--quality` | 视频质量：`ultra`(CRF18) `high`(CRF23) `medium`(默认,CRF28) `low`(CRF32) |
| `--layout` | 双语字幕布局 |
| `--style NAME` | 样式预设（运行 `videocaptioner style` 查看） |
| `--style-override JSON` | 内联 JSON 覆盖样式字段，如 `'{"outline_color": "#ff0000"}'` |
| `--render-mode` | 渲染模式：`ass`(默认,描边样式) 或 `rounded`(圆角背景) |
| `--font-file PATH` | 自定义字体文件 (.ttf/.otf) |

#### 字幕样式

VideoCaptioner 支持两种渲染模式，让字幕更美观：

**ASS 模式**（默认）— 传统描边/阴影样式，支持自定义字体、颜色、描边宽度：
```bash
# 使用动漫风格预设
videocaptioner synthesize video.mp4 -s sub.srt --subtitle-mode hard --style anime

# 自定义红色描边
videocaptioner synthesize video.mp4 -s sub.srt --subtitle-mode hard \
  --style-override '{"outline_color": "#ff0000", "font_size": 48}'
```

**圆角背景模式** — 现代圆角矩形背景，支持自定义背景色、圆角半径、内边距：
```bash
# 使用圆角背景
videocaptioner synthesize video.mp4 -s sub.srt --subtitle-mode hard --render-mode rounded

# 自定义白字红底
videocaptioner synthesize video.mp4 -s sub.srt --subtitle-mode hard \
  --style-override '{"text_color": "#ffffff", "bg_color": "#ff000099", "corner_radius": 12}'
```

运行 `videocaptioner style` 查看所有预设及其参数。样式选项仅对硬字幕（`--subtitle-mode hard`）生效。

---

### `dub` — 字幕配音

根据字幕时间轴生成配音音轨，可选把音轨写回视频。普通 SRT 可直接使用；多说话人可在字幕文本里写：

```text
[Alice] 你好，今天开始测试。
Bob: This line uses another voice.
```

```bash
# Edge TTS（默认，无需 API key，依赖网络）
videocaptioner dub input.srt \
  --preset edge-cn-female \
  -o output.wav

# SiliconFlow CosyVoice2
videocaptioner dub input.srt \
  --preset siliconflow-cn-female \
  --tts-api-key "$VIDEOCAPTIONER_TTS_API_KEY" \
  -o output.wav

# Gemini TTS
videocaptioner dub input.srt \
  --preset gemini-en-friendly \
  --tts-api-key "$VIDEOCAPTIONER_TTS_API_KEY" \
  -o output.wav

# 多说话人音色映射，并输出视频
videocaptioner dub input.srt --video video.mp4 \
  --speaker-voice Alice=anna \
  --speaker-voice Bob=benjamin \
  -o video_dubbed.mp4
```

| 选项 | 说明 |
|------|------|
| `--preset` | 配音预设：如 `siliconflow-cn-female`、`gemini-en-friendly`、`edge-cn-female` |
| `--tts-api-key` | TTS API key。SiliconFlow/Gemini 需要；Edge TTS 不需要 |
| `--voice` | 默认音色。SiliconFlow 可用 `anna`、`alex`、`benjamin`；Gemini 使用 `Kore`、`Achird`；Edge 可用 `xiaoxiao`、`yunxi` 或完整 voice ID |
| `--speak auto/first/second` | 双语字幕时选择朗读第一行还是第二行 |
| `--speaker-voice NAME=VOICE` | 给字幕中的说话人指定音色，可重复 |
| `--speaker-clone NAME=AUDIO\|TEXT` | SiliconFlow 音色克隆参考音频与对应文本 |
| `--clone-audio` / `--clone-text` | 给默认说话人使用 SiliconFlow 音色克隆；Gemini/Edge 不支持 |
| `--timing balanced/strict/natural/none` | 时间轴策略：默认平衡；`strict` 更贴字幕；`natural` 更保留自然语速 |
| `--scheduler legacy/global_qp` | 时间轴调度器：默认 `legacy`；`global_qp` 使用全局 1D 凸二次规划统一优化全片起止位置与倍速 |
| `--pilot-speed-calibration` / `--no-pilot-speed-calibration` | 开启/关闭样本预校准，按全片语速密度自动微调基础合成速率（默认关闭） |
| `--pause-aware-grouping` / `--no-pause-aware-grouping` | 开启/关闭原声停顿感知，回收字幕尾静音并在真实停顿处阻断跨停顿合并（默认关闭） |
| `--pause-vad-model FILE` | 停顿感知使用的 Silero VAD ONNX 模型路径（省略时自动回退能量端点检测） |
| `--source-audio FILE` | 仅用于停顿感知 VAD 分析的原声视频/音频，不混音也不封装视频 |
| `--soft-max-speed N` | `global_qp` 软倍速舒适上限；常规句贴近该上限，极少数超长句可弹性使用 `--max-speed` 硬上限 |
| `--adapt-length` | 使用 LLM 缩短明显过长的台词 |
| `--audio-mode replace/mix/duck` | 输出视频时替换原声、混合原声，或压低原声作为背景 |

命令会额外生成 `*.dubbing.json` 报告，记录每句使用的说话人、音色、生成时长、变速倍数和时间轴 warning。

#### 配音加速上限

默认基础速率为 `speed = 1.05`；对云希/晓晓，等同于 Edge 的 `+5%`。系统先按基础速率合成并测量实际时长，正常或较短的句子保持基础速率，不再额外加速，也不主动减速填满时间窗。超时句仍按既有规则借用前后空间、有限加速、顺延并警告；无法在总时间轴内容纳时明确失败，不截断语音。双语显示继续采用源字幕时间。

默认 `max_speed = 1.20`，表示相对首次基础合成并裁剪首尾静音后的音频，**最终额外有效加速最多 20%**。原生加速与后处理变速共用这个预算，不是每层各加 20%，也不是全片固定额外加速 20%。基础速率为 1.05 时，原生重合成请求最高可能达到 `1.05 × 1.20 = 1.26`（Edge `+26%`），不是绝对限制在 Edge `+20%`；请求倍率仍需经过实测时长门禁。基础速率与额外加速上限可分别配置。

```toml
[dubbing]
speed = 1.05
max_speed = 1.20
```

可用 `videocaptioner config set dubbing.speed 1.05` 和 `videocaptioner config set dubbing.max_speed 1.20` 持久设置，或用 `dub --speed 1.05 --max-speed 1.20` 单次覆盖。`process` 的基础速率通过配置文件设置，上限也支持 `--max-speed 1.20`；环境变量 `VIDEOCAPTIONER_TTS_MAX_SPEED=1.20` 可覆盖上限。优先级仍为命令行 > 环境变量 > 配置文件 > 默认值。已有配置若显式写了基础速率 `1.0` 或上限 `1.40`，仍会使用旧值，需要主动调整；历史成片不会因此改变。

降低上限可能增加超时告警或失败，不能保证每句都在上限内严格贴合原句窗口。`natural` 模式仍保留原有 1.25 倍模式上限，但不会提高更低的配置值；未覆盖配置时三个拟合模式默认都限制在 1.20 倍。

#### 全局 QP 调度与两段式弹性倍速（可选）

为避免逐句贪心挤压或靠改写台词牺牲翻译质量，可选开启三件套（默认全部关闭，保持 `legacy` 行为不变）：

- **停顿感知源时轴（`pause_aware_grouping`）**：对原声做 Silero VAD（未指定模型时回退自适应能量端点），保守回收 ASR 拖尾静音并在真实停顿处阻断跨停顿并句。
- **样本基础语速校准（`pilot_speed_calibration`）**：抽样 20 句在 `1.0x` 探测并按去尾总时长比微调全片基础语速（`[0.92, 1.12]`），避免对不同语速原片手工调参。
- **全局 QP 调度 + 两段式弹性倍速（`scheduler = "global_qp"`）**：用 L1+L2 软倍速势垒（`global_qp_soft_max_rate = 1.20`、`max_speed = 1.35`）让常规句贴近 1.20x，仅极少数超长句按感知双坐标上限（绝对语速 + 音节密度 CPS）弹性提速；结合停顿衰减平滑、在线引擎速率增益 $\beta$ 补偿与物理间隙死区，优先原生重合成并减少多余 `atempo` 拉伸。同时在 `*.dubbing.json` 中只读输出 `overrun_review_items` 供人工复核，不自动改写译文。

```toml
[dubbing]
scheduler = "global_qp"
pilot_speed_calibration = true
pause_aware_grouping = true
pause_vad_model_path = ""
max_speed = 1.35
global_qp_soft_max_rate = 1.20
global_qp_w_soft_speed = 250.0
global_qp_w_soft_speed_l1 = 12.0
global_qp_abs_soft_speed = 1.28
global_qp_abs_hard_speed = 1.40
global_qp_soft_max_cps = 6.8
global_qp_hard_max_cps = 8.0
global_qp_smooth_pause_decay_ms = 1000.0
global_qp_native_deadzone = 0.12
rewrite_too_long = false
```

---

### `process` — 全流程处理

一键完成：来源选择（合格作者字幕，否则 ASR）→ 断句 → 优化 → 翻译 → 合成。YouTube 自动字幕不作为制作输入或兜底；ASR 失败如实返回，不复用目录里的旧下载字幕。

作者字幕需先完成来源和全文／原声质量核验，在干净副本上运行 `caption-source review` 记录依据。审核绑定视频与字幕 hash，默认保存在视频旁的 `<stem>.caption-source.json`；缺失、失效或时轴异常时自动转录。GUI 转录入口也使用同一门禁。

```bash
videocaptioner process <音视频文件> [选项]
```

额外选项：

| 选项 | 说明 |
|------|------|
| `--source-review FILE` | 指定作者字幕审核记录；省略则检查视频旁默认记录，否则 ASR |
| `--no-synthesize` | 跳过视频合成（只输出字幕） |
| `--dub` | 在转录/处理字幕后生成配音音轨或配音视频 |
| `--dub-only` | 只输出配音结果，跳过字幕烧录/嵌入 |

示例：

```bash
# 英文视频配成中文视频
videocaptioner process talk.mp4 \
  --asr bijian \
  --translator bing --to zh-Hans \
  --dub-only \
  --timing strict

# 中文视频配成英文视频
videocaptioner process input.mp4 \
  --translator bing --to en \
  --dub-only \
  --preset gemini-en-friendly \
  --tts-api-key "$VIDEOCAPTIONER_TTS_API_KEY"
```

音频文件自动跳过合成步骤。

---

### `download` — 下载在线视频

```bash
videocaptioner download <URL> [-o 目录]
```

支持 YouTube、B站等 yt-dlp 支持的平台。默认下载媒体，并保存同名的公开 `.info.json` 元数据和封面。元数据包含标题、作者、来源链接、简介、章节和标签，不保存 HTTP headers、cookies 或凭据；来源链接会移除用户名、密码和私密查询参数。

`--no-metadata` 跳过元数据，`--no-thumbnail` 跳过封面。FFmpeg 可用时封面转为 JPEG，否则保留原格式。封面获取或转换失败不阻断媒体下载；转换失败时移除本次产生的不完整 JPEG，保留原始封面。

`--manual-subtitles` 只下载原语言人工字幕候选，不下载自动轨。候选未经核验不会跳过 ASR。同名元数据和封面可供 `process` 保留及 `publish init` 自动发现，详见 [B站发布流程](bilibili-publishing.md)。

### `caption-source` — 字幕来源门禁

```bash
# 记录已完成的作者来源和质量核验，不是自动认证作者身份
videocaptioner caption-source review video.mp4 clean_author.srt --language en \
  --authorship-evidence "作者来源核验依据" --quality-evidence "全文与原声核验依据"
# 检查当前文件与审核记录，返回 author_subtitle 或 asr
videocaptioner caption-source select video.mp4
```

审核记录不会覆盖已有文件。确认非正文的译者附注应在新副本上排除，原文件保留；真实口播中的姓名／联系方式仍是正文。单独 `subtitle`／`dub` 接受用户指定字幕，不替代完整视频制作的来源门禁。

---

### `publish` — B站成片投稿

准备和校验发布计划，预演或执行已授权上传，对账回执并回读公开状态。上传默认预演。完整流程与参数见 [B站成片投稿](bilibili-publishing.md)。

---

### `style` — 查看字幕样式

```bash
videocaptioner style
```

列出所有可用样式预设及其配置参数，包括 ASS 和圆角背景两种模式。

---

### `config` — 配置管理

```bash
videocaptioner config show              # 查看配置
videocaptioner config set <key> <value> # 设置配置项
videocaptioner config get <key>         # 获取配置项
videocaptioner config path              # 配置文件路径
videocaptioner config init              # 交互式初始化
videocaptioner config init --non-interactive --profile dubbing
videocaptioner config init --print-template
```

---

### `doctor` — 环境诊断

```bash
videocaptioner doctor          # 检查依赖和配置
videocaptioner doctor --json   # Agent/CI 友好的 JSON 输出
```

会检查 Python、FFmpeg/FFprobe、yt-dlp、配置文件、ASR、LLM、翻译和配音关键配置。缺失项会给出对应修复命令。

---

## 配置

配置优先级：命令行参数 > 环境变量 > 配置文件 > 默认值。

### 环境变量

| 变量 | 说明 |
|------|------|
| `OPENAI_API_KEY` | LLM API 密钥 |
| `OPENAI_BASE_URL` | LLM API 地址 |
| `OPENAI_MODEL` | LLM 模型名 |
| `VIDEOCAPTIONER_DUB_PRESET` | 配音预设 |
| `VIDEOCAPTIONER_TTS_API_KEY` | 配音 TTS API 密钥 |
| `VIDEOCAPTIONER_TTS_API_BASE` | 配音 TTS API 地址 |
| `VIDEOCAPTIONER_TTS_MODEL` | 配音 TTS 模型 |
| `VIDEOCAPTIONER_TTS_VOICE` | 配音默认音色 |
| `VIDEOCAPTIONER_TTS_WORKERS` | 并发 TTS 请求数 |
| `VIDEOCAPTIONER_DUB_TIMING` | 配音时间轴策略 |
| `VIDEOCAPTIONER_DUB_AUDIO_MODE` | 原声处理方式 |
| `VIDEOCAPTIONER_TTS_MAX_SPEED` | 相对基础音频的最终额外有效加速上限，默认 `1.20`；原生加速与后处理共用 |
| `VIDEOCAPTIONER_TTS_REWRITE_TOO_LONG` | 是否启用 LLM 缩短过长台词 |

### 配置文件

位置：`~/.config/videocaptioner/config.toml`（macOS/Linux）

推荐先运行：

```bash
videocaptioner config init
videocaptioner doctor
```

非交互环境可以这样初始化：

```bash
videocaptioner config init --non-interactive --profile dubbing \
  --translator bing \
  --timing balanced --audio-mode replace
```

```toml
[llm]
api_key = "sk-xxx"
api_base = "https://api.openai.com/v1"
model = "gpt-4o-mini"

[transcribe]
asr = "bijian"

[subtitle]
optimize = true
split = true

[translate]
service = "bing"

[dubbing]
preset = "edge-cn-female"
api_key = ""
voice = "xiaoxiao"
speed = 1.05
max_speed = 1.20
timing = "balanced"
audio_mode = "replace"
tts_workers = 5
```

运行 `videocaptioner config show` 查看完整配置项。

---

## 通用选项

| 选项 | 说明 |
|------|------|
| `-v` / `--verbose` | 详细输出 |
| `-q` / `--quiet` | 静默模式，仅输出结果路径（适合管道使用） |
| `--config FILE` | 指定配置文件 |

## 退出码

| 码 | 含义 |
|----|------|
| 0 | 成功 |
| 1 | 一般错误 |
| 2 | 参数/配置错误 |
| 3 | 输入文件不存在 |
| 4 | 依赖缺失（FFmpeg 等） |
| 5 | 运行时错误（API 失败等） |

## 本地 Parakeet v3 与停顿分块

P3 是可选后端，不改变默认 ASR。安装 `uv sync --extra parakeet`，独立部署可用 `pip install 'videocaptioner[parakeet]'`。使用固定 community conversion `istupakov/parakeet-tdt-0.6b-v3-onnx` revision `8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce`；声明父模型为 NVIDIA Parakeet-TDT-0.6B-v3，转换使用的父 revision 未核实。adapter 核对模型文件 SHA256。

Windows CUDA 路径固定 ONNX Runtime GPU 1.23.2、未量化 FP32（允许 TF32）与 CPU NumPy 预处理。需要兼容 CUDA 12/cuDNN 9 DLL；可通过 `cuda_lib_dir` 指向已有库，或由本环境已安装的 Torch 自动发现。此 extra 不安装系统驱动/CUDA Toolkit。依赖、模型或 CUDA 不可用时会报错，不自动回退 CPU；需要 CPU 时显式设 `device = "cpu"`。Silero 模型使用官方 `silero-vad` 包内 `data/silero_vad.onnx`，仅 CPU 运行。

```toml
[transcribe]
asr = "parakeet-v3"
language = "en"

[transcribe.parakeet]
model_dir = "models/parakeet-v3"
device = "cuda"
cuda_lib_dir = ""
vad_enabled = true
vad_model_path = "models/silero_vad.onnx"
vad_threshold = 0.5
vad_negative_threshold = 0.35
max_chunk_seconds = 30
min_chunk_seconds = 5
search_window_seconds = 5
min_silence_ms = 300
speech_padding_ms = 100
word_tail_ms = 400
cpu_threads = 4
report_path = ""
profile = false
```

```bash
uv run videocaptioner transcribe input.wav --asr parakeet-v3 --parakeet-model-dir models/parakeet-v3 --parakeet-vad-model models/silero_vad.onnx --word-timestamps -o raw.json
uv run videocaptioner process input.mp4 --asr parakeet-v3 --config production.toml -o output/
```

`transcribe`、`process` 与 GUI 使用同一 adapter/config。P3 v3 当前 runtime 自动检测语言，`language=en` 不强制 TDT 解码语言。无 ASR prompt/context/hotwords。VAD 只选择最大块长附近的停顿边界，保留全部样本、低音量、首尾与静音；无可用停顿则记录硬切，块连续不重叠。原报告保留概率、区间、边界原因、raw TDT tokens/starts 与全局偏移，并在 `.chunks/` 保存每块。空报告路径时在输出旁生成 `.parakeet.json`；`--parakeet-profile` 记录实际执行算子。

TDT 预测词起点，词尾为下一词/块边界与最后子词后 `word_tail_ms` 的保守上限，调整保留原值与原因，不是声学词尾准确率证明。`--word-timestamps` 提供下游词轴；普通转录提供块内段落。双语生产沿用来源门禁及源显示时轴，不采用自动 YouTube 字幕或失败后旧字幕兜底。
