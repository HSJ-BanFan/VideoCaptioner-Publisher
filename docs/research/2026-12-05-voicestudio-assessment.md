# VoiceStudio 源码评估：中文视频翻译与资源约束

研究日期：2026-12-05。唯一评估版本：[`c76cf809007a2aa88e728ad287011b8f95c1e9ba`](https://github.com/debpalash/VoiceStudio/tree/c76cf809007a2aa88e728ad287011b8f95c1e9ba)。本地 `git rev-parse HEAD` 与该提交一致，研究前工作区无修改。

本报告完成翻译、字幕输入、语义上下文、请求预算、音频排布、压缩及许可证核查。第三方 checkout 仅作为研究数据，未执行其代码、测试或安装脚本，未安装依赖、下载模型权重、调用模型/TTS、读取凭据/cookie 或旧提供商会话。仅做源码读取、AST 数据检查、独立算术分析，以及读取两个固定版本的公开模型卡。**没有 VoiceStudio 本机运行验收，没有中文翻译或配音质量验收。**

证据等级：**Observed** 表示本次直接读到的代码、固定文档或纯数据；**Inferred** 表示沿调用路径或公式推导，未运行相应功能；**Unverified** 表示缺少真实样片、输出、运行日志或硬件测量。

## 结论

**Inferred：继续以 VideoCaptioner 为基础更符合本次约束。** VoiceStudio 可以借鉴保留源文、单视频术语表、生成前时长预判、人工采纳缩写建议与复用已有翻译的设计。但它的默认 LLM 翻译每句会调用三次；“全片上下文”默认只读取所提交字幕的前 12,000 字符；Cinematic/Autofit 会自动改写译文；其确定性质量检查没有核验源语义、漏译、否定、数字或术语落实。这些实现不足以证明它能解决目前的中文翻译和配音问题。依据见下表和调用路径。

用户已选定的下一轮约束仍适用：**测试输入及所有上下文限定相同前十段，即 `[0, 1081.005s)`，约18分钟；保留英文优化步骤；术语表仅服务本视频；审核保守；优先测试单遍翻译；统计总耗时及所有请求，而非只统计 TTS。** 这些是当前任务要求，不是 VoiceStudio 已通过的能力。

此前 568-cue Yunxi 预览的中位压缩 1.76×、210 条达到 2×、418 次同文额外请求、10 处碰撞、最大 195ms、chunk006 尾音超片长 283ms，来自本次任务提供的历史实测摘要，本研究未重跑，**不视为质量合格或 VoiceStudio 基线**。

## 1. 实际翻译引擎与中文支持

| 路径 | Observed 实现 | 对本任务的含义 |
|---|---|---|
| Argos | 本地 `argostranslate` / CTranslate2；每个语言对必须预先安装语言包；缺包返回 409。简体中文别名接受，繁体请求明确拒绝。 | 离线运行条件可核查，但“本地、快”不是中文质量证据。 |
| NLLB | `facebook/nllb-200-distilled-600M`；FLORES 映射包含 `cmn-Hans → zho_Hans`、`cmn-Hant → zho_Hant`。加载固定模型版本且 `local_files_only=True`；支持批处理、设备/精度退化。 | 中文和繁简映射确实实现；模型下载和许可证接受是前提。没有本次技术视频的翻译验收。 |
| 在线 MT | 注册表实际含 Google 免费网页端、DeepL、Microsoft、Google Cloud、Amazon、MyMemory；付费路径使用 `translation_apis`，Google/MyMemory 使用 `deep_translator`。 | 官方文档表格已落后于实现：DeepL/Microsoft 的实际包是 `httpx`，不是文档所写 `deep_translator`。免费额度、质量形容词是文档声明，未核查当前商业服务。 |
| LLM | `provider="openai"` 是 OpenAI-compatible **接口路径**；通过 `dub_translation` skill 解析配置的 client/model，支持本地或远程服务；旧环境变量路径仍保留。 | 名称不代表固定使用 OpenAI 模型，更不代表一个经过验收的中文模型。 |
| 桌面 CLI Agent | Electron 可以把整个字幕数组、时长与术语表交给已安装的 Codex/Claude/OpenCode/pi 类 CLI。返回解析要求所有 id 完整且唯一。 | 这是另一条实际实现的翻译路径；本研究未调用这些 agent，也未查看其既有会话。 |

证据：[引擎注册表 55–140][engines]；[NLLB 固定本地加载 30–45、中文映射 56–64][nllb]；[Argos 缺包门禁 1002–1025][argos]；[在线 MT 分发 1108–1145][online]；[LLM 配置解析 734–790][llm-routing]；[桌面 Agent 提示及启动参数 434–504][agent-prompt]；[繁体 Argos 测试 959–979][argos-tests]。

**Observed：中文语言代码存在校验覆盖缺口。** 桌面 picker 输出 `cmn-Hans` / `cmn-Hant`，但 `SCRIPT_RANGES` 只为 `zh` / `zh-CN` 定义汉字范围；`script_ratio` 找不到 key 直接返回 1.0。直接 LLM 的必需脚本提示表也没有 `cmn-Hans` / `cmn-Hant`。目标规范化函数只处理已登记的地区变体，登记表只有葡语，不能把这两个中文代码变成 `zh`。因此 **Inferred：正常 picker 的这两个中文目标会绕过这里的汉字脚本比例检查及专用脚本提示**。AST 只检查字典键，未执行模块。不能由此断言真实模型必然输出错语言。

证据：[picker `languages.js` 15–16][picker]；[`SCRIPT_RANGES` / `script_ratio` 93–132][script-gate]；[脚本提示表 202–216][direct-script]；[目标规范化 322–350][target-normalize]；[地区表 23–40][variants]。另有独立速率别名表把 `cmn` / `yue` / `zho` 映射到 `zh`，说明时长估算覆盖与脚本检查覆盖不是同一件事：[speech_rate 45–93][speech-rate]。

**Observed / Inferred：生效的中文脚本提示可能与保留英文术语冲突。** `_build_prompt` 对 `zh` / `zh-CN` 拼入 “do not use Latin/Roman letters”，随后同一 system prompt 又要求按术语表精确渲染。若本视频已审核术语的 target 是英文品牌、API 或代码名，这两条要求互相冲突。此风险仅针对进入脚本提示的代码；上面的 `cmn-Hans` / `cmn-Hant` 则是未触发该提示的另一问题。没有观察到真实模型因此误改术语：[提示拼接 828–855][context-injection]。

## 2. 源文保留与字幕分段

**Observed：源文保留有真实实现。** 桌面普通翻译和 Agent 翻译发送 `text_original || text`；成功译文进入目标语言存储，不把源语当成新源语。配对 SRT 导入要求 cue 数量和对应时间重叠，时间取源 cue，译文放 `text`，源文放 `text_original`。清理片段时原文和各语言译文都合并保留，且源片段替换经过 revision helper。它适合作为“已经优化的英文源文 + 译文”交接的参考；**并未证明 VoiceStudio 自带等价的英文语义优化步骤**。

证据：[桌面普通翻译输入 2133–2153、2235–2242][translate-client]；[Agent 源文输入 2070–2080][agent-client]；[配对导入 370–380][paired]；[清理元数据 117–165][segmentation]；[保留译文的测试 4–40][cleanup-test]。

**Observed：字幕分段和配音分段被区分。** 配音分段规则优先标点/词边界、短片段同说话人合并；配置包含最小 1.5s、理想 4.5s、最大 9s。字幕 splitter 另有 42 字符/行、2 行、17 CPS，且会采用词时间戳或字符比例时间。主转录路径明确不再把字幕 splitter 用于配音，保留句级片段，到导出时才应用字幕规则。因此不能把“有 subtitle_segmenter”推论为配音一定在按合理语义句段翻译，更不能把字幕字符比例时间当实测语音边界。

证据：[分段常量与标点 23–55][segmentation-rules]；[字幕 splitter 18–40、84–93][subtitle-segmenter]；[转录调用路径说明及源文保存 3273–3281][asr-segmentation]。

**Observed：下载 YouTube 滚动字幕有具体去重措施。** 只在时间重叠或短 bridge 上下文中删前缀重复，普通相邻重复保留；限制到源视频时长，后 cue 起点钳到前 cue 终点，再清理短段。其实现是空格分词前缀比较，中文无空格词句的泛化能力 **Unverified**。测试包含滚动 bridge、相邻有意重复、重叠重复和中文字幕语言选择，均是本地 fixture/模拟路径，未在本次执行。

证据：[下载字幕预处理 651–726][captions]；[fixture 测试 150–230、299–306][caption-tests]。

## 3. “全片上下文”、术语表与反思的真实边界

**Observed：自动主题/术语表只属于直接 LLM 翻译路径。** 它默认开启，先做一次 LLM 提取，再把主题和术语表注入每句 system prompt。自动项最多 30 条；手工术语表对同名 source（忽略大小写）优先。上下文读取的是 `req.segments`，并非 job 的 `full_transcript`，默认在 12,000 字符截断。因此 **Inferred：长视频后半段术语可能没有进入提取；重试失败行或只补缺失翻译时，上下文甚至只覆盖请求子集**。不能将文档的“whole transcript”当作真正全片覆盖保证。

证据：[提取与截断 101–134、171–193][context]；[请求字幕、缓存及持久化 410–447][context-cache]；[注入每句 794–856][context-injection]；[桌面只选缺失/失败行 2133–2153][translate-client]。

**Observed：上下文 cache 是 job × target × transcript fingerprint。** 指纹只由去空白的字幕文本顺序计算；成功结果存 job JSON。修改文本会重提取。provider、model、source-language、截断配置不在 cache key 中。缓存只省掉主题/术语提取调用，不缓存每句译文或反思结果。显式 Translate All 会再次翻译所有请求字幕，生成前补缺失流程才跳过已有完整翻译。**Inferred：切模型/源语言或改变提取上限后仍可能沿用旧 brief；局部重试也可能用局部 brief 覆盖全片 brief。**

证据：[文本指纹 91–98][fingerprint]；[cache 410–447][context-cache]；[测试仅证明同文命中、改文失效 223–261][cache-test]；[全请求逐句任务 944–953][direct-result]；[客户端选择 2133–2153][translate-client]。

**Observed：默认“reflect”不是独立语义审核。** 每句直接翻译后，用同一个 client/model 做 critique，再 rewrite；review prompt 集中于啰嗦、僵硬、口语语域与术语。Polish prompt 要求忠实、不添内容，但没有单独的错误判定结构、漏译清单或人工采纳门。成功 polish 自动替换，原直接译文放 `literal`；异常、空输出或不满足粗检时保留直接译文。MT 的 Cinematic 另做 reflect/adapt，手工术语 prompt 甚至允许 critique 显式覆盖术语。不能把“反思开启”视为保守审核。

证据：[反思 prompts 55–70、实现 218–279][reflection]；[自动替换 911–929][direct-result]；[MT Cinematic prompts 50–68][cinematic-prompts]；[术语 override 文本 291–312][cinematic-glossary]。

**Observed：目前没有确定性的源语义验收。** `refine_output_ok` 仅检查目标脚本、相对 draft 的字符长度和 critique 泄漏。长参考允许 0.4–2.5× 长度；短于 20 字符只限制增加不超过 120 字符，没有最短内容约束。直接 LLM 则主要检查空输出与脚本；在线 MT 还排除少量错误页文字。未在已核查的翻译/反思/时长改写调用路径发现否定、数字、单位、术语实际出现、遗漏源事实、额外事实、实体错译、语义对应、回译或 COMET 类验收。

**Inferred 的合成反例（未执行 repository 函数）：** draft `我没有批准这个更改。` 长 10，candidate `我批准了这个更改。` 长 9；两者均汉字、短于 20，且没有 critique 泄漏。按已读条件，该语义相反的 candidate 能通过粗检。这个反例证明粗检不充分，**不是某个真实 LLM 曾输出该错译的证据**。

证据：[`refine_output_ok` 193–237][refine-gate]；[直接 LLM 输出检查 858–901][direct-check]；[在线错误页检查 235–255][error-page]。

**Observed：配音 QC 验证的是“说出译文”，不是“译对原文”。** `dub_qc` 把生成音频的 ASR 与目标译文算编辑距离，并按时间重叠配对；中文按字符计分，默认 drift threshold 0.5。正确读出了错误译文，仍可能得到低 drift；缺失或幻觉如果已经在目标译文里，也不能靠这项 QC 纠正。

证据：[QC 的内容权威说明 1–16、中文 token 26–69][qc-tokens]；[评分 120–153][qc-score]。

## 4. 时长改写、自然脚本与画面锚点

**Observed：Cinematic 与 Autofit 都会进入自动时长改写。** Fast 不进入这个 pass。Cinematic 使用估算容差，Autofit/agent 严格上限为估算 ratio ≤ 1；每句最多三轮。中文冷启动 6 CPS（代码点口径），无法代替 Yunxi 或本地模型的真实发音时长。短句也可能被 expand，只在极短比例时跳过。每个候选相对最初译文做同一粗检；最终取最接近 1 的候选，**不保证严格模式最终一定 fit**，也不保证语义未丢。自动 fit prompt 只有当前译文、源行及目标时长，没有传前面的主题和术语表。

证据：[全质量 postprocess 1361–1428、1498–1502][quality-orchestration]；[fit 236–350][estimated-fit]；[传入 fit 的参数 1330–1358][fit-args]；[6 CPS / 三次上限 45–83][speech-rate]。

**Observed：另有测量后改写接口。** `/dub/agent-fit` 接收 `measured_seconds`、源行、前后源行、slot，并让每句做一次改写；接受窗口为 0.9–1.04，极短输出保留静音。成功返回 `changed`，下一轮真实合成与测量由客户端负责。其语义保证仍只是 prompt + 同一粗检，而非语言学验收。

证据：[接口 1519–1577][measured-route]；[单次测量改写 131–199][measured-fit]。

**Observed：更符合保守审核的是单独的 condensation 建议路径。** 默认 `condense=false`；只针对生成前 plan 判 impossible 的行，最多两次尝试，成功候选放 `plan.suggested_text`，此 pass 不改当前 `text`。这与“仅对有证据的问题给出待采纳建议”较接近，仍需源语义审核。

证据：[默认值 223–228][request-contract]；[只写建议 1233–1295][condense]；[最多两次 256、259–333][condense-worker]。

**Observed：“自然脚本”是字幕合并，不是画面语义理解或新一轮翻译。** `consolidateDubCaptions` 按句末、说话人/设置、≥1.2s 停顿、25s/500 字符合并字幕；保留 source ids、原文、各语言译文及首尾窗口。它使用已有译文直接 join，启用时临时切 narration 时序。它可以减少碎句 TTS 但并不自动重建中文语义，固定大窗口的音频压力需另看音频专项。

证据：[consolidation 12–105][narration]；[session 开关 406–442][narration-session]。

**Observed：桌面 CLI Agent 路径确实带有邻句连续性。** 提示把所有提交字幕放一个 JSON 数组，并要求保留 meaning/tone/names/numbers/continuity；普通 translate 已要求按 `targetSeconds` 调整口语译文。限制 1,000 条、500,000 字节，单次进程默认 10 分钟；解析只验 id 完整、唯一、非空，未验语义或目标脚本。也不能把这条路径叫“零额外修改的一次直接翻译”。

证据：[Agent 限额 56–57、387–431][agent-limits]；[提示 434–458][agent-prompt]；[返回解析 603–655][agent-parse]；[10 分钟 970–975][agent-timeout]。

**Observed：`video_context.py` 目前没有画面语义模型。** 它最多取 30 个字幕中点关键帧，Pillow 缩到 320×240，只算亮度、饱和度和相邻像素差，分类 dark/bright、calm/vivid、action/simple。最后返回或生成“calm energy / dark atmosphere / fast-paced scene”一类 TTS 提示。没有 OCR、人物/动作/屏幕实体识别、语义描述、视觉语言模型调用或对译文的图片事实核验。

**Observed：更广调用搜索 `analyse_video` / `get_segment_context` / `video_context` / `video_analysis` 覆盖 backend 和 Electron dub 源码，只有 tools route 及模块示例命中；主翻译和配音生成调用未发现使用结果。** `/tools/video-context/{job_id}` 读取 video/segments，调用后直接返回 `ctx.to_dict()`，不写入翻译上下文。因此 **Inferred：它并没有为本任务的“画面显示某技术对象，译文应贴合该对象”提供实际锚点**。测试证明 JPEG 基础分类及清理逻辑，不是语义锚点验收。

证据：[关键帧抽样 40–89][video-frames]；[基础统计 95–154][video-stats]；[提示构造 310–345][video-hints]；[tools route 196–230][video-route]；[JPEG fixtures 188–225][video-tests]。

## 5. 请求数、缓存与总耗时

以下是 **Inferred 的成功路径调用数公式**，没有模型实测、没有计费测量。N 是本次请求的非空 cue 数；C 为需要重新提取上下文时的 1，否则 0；F 为需要 fit 的行数；I 为 impossible 且启用建议的行数。

| 配置 | LLM 调用数量（无失败重试） | 568 条的合成算术示例 |
|---|---:|---:|
| 已审核手工术语表 + Fast + reflect off + auto_glossary off | N | 568 |
| 自动 brief + Fast + reflect off | N + C | 569 |
| 默认 LLM 开关 + Fast | 3N + C | 1,705 |
| 默认 LLM 开关 + Autofit | 3N + C，加最多 3F | 全部需三次 fit 时 3,409 |
| 建议 condensation 开启 | 上述数量加最多 2I | 取决于 impossible 行数 |

注意：Fast 是质量枚举，**不会覆盖 `reflect=true` 的直接 LLM 分支**；从默认 LLM Fast 切到一次调用需要显式关闭 reflect。直接翻译最多两次尝试，错误会增加调用；MT 则最多三次翻译尝试。以上不是所有失败/重试组合的硬上限，也不包含 ASR、TTS、加载、画面提取或 Agent CLI 内部调用。

**Observed：180s 不是整个翻译任务的硬超时。** 默认每次 LLM 请求 45s，SDK `max_retries=0`；但直接翻译仍有应用层两次尝试。直接 LLM `gather(run_in_executor(...))` 连同逐句 reflect 先完成，之后 `_maybe_cinematic` 才建立 180s deadline，所以默认 auto brief/direct/reflect **不在该整体期限内**。普通直译通过共享 CPU pool，默认最多 8 workers；`OMNIVOICE_LLM_CONCURRENCY=6` 用于 Cinematic/fit/condense 的额外 semaphore，并不约束该直译 fan-out。额外 condensation 又以自己的 180s budget 等待。取消等待 executor 并不证明已经运行的网络线程立即停止。

证据：[逐句直接调用与 gather 864–953][direct-result]；[45s 默认 212–216][llm-timeout]；[SDK 不重试 763–766][llm-routing]；[180s 默认 281–288][cinematic-budget]；[deadline 建立 1404–1407][quality-orchestration]；[pool 默认 134][cpu-pool]；[refine semaphore/deadline/cancel 519–575][cinematic-many]；[condense 独立 budget 1258–1282][condense]。

**Observed：已读直接翻译、context、reflect 请求没有配置 `max_tokens` / `max_completion_tokens` 或跨 stage token/cost 总账。** 文本 cap、并发数、超时是局部预算，不能称为总请求/总成本/总耗时门禁。更合适的 V1.2 实现是完整记账并把不可避免的重试也计入总量；本报告不修改业务源码。

## 6. 许可证、下载与硬件声明

**Observed：VoiceStudio 应用代码是 AGPL-3.0-only。** `pyproject.toml` 与 LICENSE-NOTICE 一致，notice 区分应用代码与模型/声音/输出条款；AGPL 不是“禁止商业”，但直接复制应用代码需要按其条款评估衍生/分发/网络交互，购买应用商业许可也不覆盖第三方权重。适合借鉴工作流和文件契约，不能把整套实现当无条件可移植组件。

证据：[pyproject 10–14][app-license]；[notice 11–26、52–80][license-notice]；[AGPL 网络条款 540–548][agpl-network]。

**Observed：NLLB 的固定上游模型卡明确 `cc-by-nc-4.0`，定位研究用途、单句翻译，不作为生产部署发布；卡片提示训练输入不超过 512 tokens。** 本次读取了 [NLLB 固定模型卡][nllb-card]，并与本仓 [许可证记录 1179–1226][nllb-license] 核对。不能把 registry 的“best offline quality”当成中文技术长片验收；“模型包离线”也不解除使用条件。

**Observed：默认 OmniVoice 固定模型卡区分 Apache-2.0 代码与 CC-BY-NC 预训练权重，模型底座标注 Qwen3-0.6B，宣称 600+ languages。** 本次读到 [固定模型卡][omni-card]。VoiceStudio [记录 7–65][omni-license] 还列 Higgs Audio / Meta Llama tokenizer 条款及不完整 component closure，commercial outputs unknown。600+ 语言是上游覆盖声明，不是本次中文口语、术语、音色或发音验收。

**Observed：默认模型约 2.4 GiB、NLLB 约 2.4 GiB 是 catalogue 的近似下载大小，不能当运行显存。** NLLB 显式安装、检查权重存在、按审阅版本本地加载；Argos 显式语言包装载；代码中模型接受门禁不等于权利授予或商业许可。官方翻译指南关于“two engines always available offline / need nothing installed”的话与当前缺权重/缺包检查有冲突，应以实现为准。

证据：[catalogue `size_gb` 定义 20、OmniVoice 53–65、NLLB 321–326][model-sizes]；[NLLB 存在检查 152–160][nllb-ready]；[本地加载 33–39][nllb]；[Argos 缺包门禁][argos]；[model acceptance 1–12、310–318][acceptance]；[文档 builtin 宣称 3–14][translation-doc]。

**Observed：有跨 CPU/CUDA/MPS 的运行分支，但本机耗时/显存没有实测。** NLLB 会先选择 CUDA，CUDA 默认 fp16，失败改 float32；部分设备放置失败改 CPU，批失败改逐句。6GB 级显卡并不意味着能在当前空闲显存里稳定共驻所有模型。默认 TTS 文档推荐 6GB 专用显存，指向 4GB 显卡 issue；这是上游描述和既往 issue，未在本机重验。

**Observed：`docs/benchmarks.md` 的结果表写着 “No verified rows yet”。** 其他 README/performance/engine guide 的数值不能冒充本次实测，不据此宣布中文配音可更快完成。主线程单独观察到本机 RTX4050 Laptop 总 6141MiB / 空闲 3373MiB，只能作为该时刻资源快照，不能推出模型稳定性或 throughput。

证据：[NLLB 放置/精度 539–583、失败回退 609–718][nllb-runtime]；[TTS 推荐显存 20–35][omni-hardware]；[benchmark 空表 29–43][benchmark]。GPU 数字由主线程本次查询提供，本研究未调用模型。

## 7. 对下一次验证的具体建议

以下均为 **Inferred 的工程建议**，不表示本轮已经实现或验收：

1. 保留 VideoCaptioner 的英文优化与既定前 18 分钟上下文边界，冻结优化英文 cue、时间、id 与单视频术语表；所有后续译文和音频都能追溯到这份 source。不要用全片后段或无限扩大的外部术语表补本次 brief。
2. 一次主翻译携带已审核 brief/术语表与适度邻句上下文。默认关闭自动逐句 reflect、自动时长 expand 与宽泛 polish；有证据的疑似错译/漏译/数字/否定/术语问题才产生待审核候选。
3. 生成前只做时长估算 badge；遇到 impossible 行时允许提建议，由语义审核决定采纳。不要让估算 CPS 把已审核中文压成失去内容的短句。
4. 首轮真正合成后记录实际时长、超限、重复请求、碰撞、视频尾界与可听性；如需二轮，只改文字或声音策略有变化的行。相同文本再次合成需要明确证据，不能当作默认修复方法。
5. 统一统计英文优化、brief、翻译、审核、ASR、TTS、重试、加载/后处理和总 elapsed；单独保留 stage 指标以便定位。一次调用数公式、估算 CPS、单条温启动速度都不能代替整体实测。

## 8. 音频适配与实际同步的专项核对

### 已接入实际生成的能力

**Observed：先处理生成首尾空白，再适配时间。** `trim_speech_padding` 以 -50dBFS 幅度门限定位首末音频，首尾保留50ms，不删除内部停顿。生成流程在拼接与变速前调用。这直接对应旧预览把大量首尾静音一起压缩的问题，但门限和淡出仍需用弱音、尾辅音和真实中文抽听验证。不能把源码的“保留上下文”当作已经无损。

证据：[首尾处理][audio-trim]；[生成流程实际调用][audio-assembly]。

**Observed：完整原音有内容寻址检查点。** identity 包括合成参数、引擎及引用音频内容；复用时核验文件 SHA256、采样率与非空音频。切到严格时长策略时优先复用无时长约束的 natural take，再做本地适配，不必再次合成同文。准备参数可能因模型证明不可用而不能复用，所以不宣称所有路径均永久避免重复 TTS。

证据：[检查点及复用][audio-cache]；[自然音频保存与统计][natural-take]。

**Observed：存在字幕和视频共享的显式时间映射。** `smart_fit` 的 plan 含源范围、输出范围和视频倍率，`fitted_subtitles` 使用同一分段线性计划。它避免画面被重排后字幕仍按原时间播放，但这个映射本身不识别屏幕操作或中文子句语义。

证据：[计划][fit-planner]；[字幕映射][fitted-captions]。

### 不同同步模式的代价

| 模式 | Observed 调用行为 | 对本任务的判断 |
|---|---|---|
| `concise` | 正常语速、允许少量后续空隙；默认不压缩，放不下返回 timing overflow；`auto_fit_overflow` 默认关闭 | 能准确阻止未接受溢出，不是自动让全部句子自然地装入窗口 |
| `strict_slot` | 将源窗口时长传给 TTS，最终再按窗口适配 | 目标时长合成可试；具体引擎是否真正支持及发音完整性仍需验证 |
| `smart_fit` | 默认以最多1.2倍音频单独适配，必要时最多1.5倍音频加最多2倍画面放慢 | 降低纯音频压缩的条件是改变画面时间和总时长，与当前保持原画面节奏的目标不同 |
| `stretch_video` | 保持自然配音，通过画面分段放慢适配 | 不能直接作为原视频时长与原操作节奏不变的解法 |
| `narration` | 合并发声块保留原字幕 source ids；每块固定窗口，无跨块推迟，按实际长度压到窗口 | 改善碎句数量，但固定窗口路径没有最高音频倍率，不能据“无碰撞”判自然语速通过 |
| 旧 `slot_fit` | 支持 `time_stretch`、硬裁 `trim` 和不适配 `off`，仅在未选择较高层策略时生效 | 硬裁与不适配都不满足本任务默认要求 |

证据：[策略默认及参数][timing-contract]；[实际分支及溢出处理][audio-assembly]；[固定窗口公式][fixed-windows]。已有测试明确期待5秒音频压到1秒、倍率5；这是**测试源码定义**，本轮没有运行测试或生成5倍中文音频：[固定窗口测试][fixed-window-tests]。

**Observed：目标时长支持有实际后端转发。** IndexTTS 的旧接口用约21Hz的目标 token 数，2.5 路径用 `duration_factor`；OmniVoice GGUF 转发 `--duration`。原生时长控制能减少外部变速的需求是待验证假设，不代表能够以自然语速说完任意长度文字。GGUF duration 请求绕开驻留 server，使用独立进程，逐句加载成本也须实测。

证据：[IndexTTS][indextts-duration]；[GGUF 请求转发][gguf-duration]；[驻留服务限制][gguf-resident]。

**Observed：变速后的完整性仍有边界。** FFmpeg `atempo` 处理完整输入，但返回时按目标样本数补齐或截齐；一些 `smart_fit`/旧策略分支在变速失败时改用线性 resize，接受音高变化。原音保持完整不等于最终逐字发声已经完整。需要重新核对词尾、弱音及实际音高；不能笼统描述为永不截尾或始终保音高。

证据：[变速及样本处理][audio-stretch]；[调用处降级][audio-assembly]。

**Observed：字符时间输出部分为估计。** `speech_alignment` 优先匹配识别词时间；未匹配词按字符比例插值，没有词时间时按发声跨度分配。它的空格分词也不能让中文连写句自动拥有逐字声学边界。此接口适合明确带估计来源的字幕辅助，不可当作已验证的逐字对齐。

证据：[字符时间][character-timing]。

### 建议试验

先用已经保存的 GPT/Edge 原音离线比较首尾处理和排程，再用少量固定译文试目标时长 TTS。保留原音、完整文字、源时钟与独立输出目录；固定窗口、完整发声、自然语速和对应画面分别验收。未知参数不可仅因为“输出文件完成”而通过。

本轮独立脚本从原十份 `inputs/chunk_*_words.srt` 读取3,960词级 cue，按空格或换行拼接都是20,744字符。这个规模大于默认12,000字符上下文上限；它是**现存输入文本规模实测**，不是 VoiceStudio 已收到该请求或已经产生译文的证据。

## 证据链接（全部 GitHub 链接固定到本次评估提交）

[engines]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/translation_engines.py#L55-L140
[nllb]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_translate.py#L30-L64
[argos]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_translate.py#L1002-L1025
[online]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_translate.py#L1108-L1145
[llm-routing]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_translate.py#L734-L790
[agent-prompt]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/electron/src/main/repair-agents.ts#L434-L504
[argos-tests]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/tests/test_dub_translate.py#L959-L979
[picker]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/electron/src/shared/utils/languages.js#L15-L16
[script-gate]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/translator.py#L93-L132
[direct-script]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_translate.py#L202-L216
[target-normalize]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_translate.py#L322-L350
[variants]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/core/language_variants.py#L23-L40
[speech-rate]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/speech_rate.py#L45-L93
[translate-client]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/electron/src/renderer/src/features/dub/dub-session.ts#L2133-L2242
[agent-client]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/electron/src/renderer/src/features/dub/dub-session.ts#L2070-L2080
[paired]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_core.py#L370-L380
[segmentation]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/segmentation.py#L117-L165
[cleanup-test]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/tests/test_dub_cleanup_preserves_translations.py#L4-L40
[segmentation-rules]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/segmentation.py#L23-L55
[subtitle-segmenter]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/subtitle_segmenter.py#L18-L93
[asr-segmentation]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_core.py#L3273-L3281
[captions]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_core.py#L651-L726
[caption-tests]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/tests/test_dub_downloaded_captions.py#L150-L306
[context]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/translation_quality.py#L101-L193
[context-cache]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_translate.py#L410-L447
[context-injection]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_translate.py#L794-L856
[fingerprint]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/translation_quality.py#L91-L98
[cache-test]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/tests/test_dub_translation_quality.py#L223-L261
[direct-result]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_translate.py#L864-L953
[reflection]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/translation_quality.py#L55-L279
[cinematic-prompts]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/translator.py#L50-L68
[cinematic-glossary]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/translator.py#L291-L312
[refine-gate]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/translator.py#L193-L237
[direct-check]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_translate.py#L858-L901
[error-page]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_translate.py#L235-L255
[qc-tokens]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/dub_qc.py#L1-L69
[qc-score]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/dub_qc.py#L120-L153
[quality-orchestration]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_translate.py#L1361-L1502
[estimated-fit]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/speech_rate.py#L236-L350
[fit-args]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_translate.py#L1330-L1358
[measured-route]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_translate.py#L1519-L1577
[measured-fit]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/speech_rate.py#L131-L199
[request-contract]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/schemas/requests.py#L198-L228
[condense]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_translate.py#L1233-L1295
[condense-worker]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/duration_planner.py#L256-L333
[narration]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/electron/src/renderer/src/features/dub/dub-narration.ts#L12-L105
[narration-session]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/electron/src/renderer/src/features/dub/dub-session.ts#L406-L442
[agent-limits]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/electron/src/main/repair-agents.ts#L56-L431
[agent-parse]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/electron/src/main/repair-agents.ts#L603-L655
[agent-timeout]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/electron/src/main/repair-agents.ts#L970-L975
[video-frames]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/video_context.py#L40-L89
[video-stats]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/video_context.py#L95-L154
[video-hints]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/video_context.py#L310-L345
[video-route]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/tools.py#L196-L230
[video-tests]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/tests/test_video_context.py#L188-L225
[llm-timeout]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/llm_skills.py#L212-L216
[cinematic-budget]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/translator.py#L281-L288
[cpu-pool]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/core/config.py#L134
[cinematic-many]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/translator.py#L519-L575
[app-license]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/pyproject.toml#L10-L14
[license-notice]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/LICENSE-NOTICE.md#L11-L80
[agpl-network]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/LICENSE#L540-L548
[nllb-card]: https://huggingface.co/facebook/nllb-200-distilled-600M/blob/f8d333a098d19b4fd9a8b18f94170487ad3f821d/README.md
[nllb-license]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/config/model_licenses.json#L1179-L1226
[omni-card]: https://huggingface.co/k2-fsa/OmniVoice/blob/c5fdb5ccb189668d56333f77ba2629f4cd7535f4/README.md
[omni-license]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/config/model_licenses.json#L7-L65
[model-sizes]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/config/models.yaml#L20-L326
[nllb-ready]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/translation_engines.py#L152-L160
[acceptance]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/model_acceptance.py#L1-L318
[translation-doc]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/docs/dubbing/translation-engines.md#L3-L14
[nllb-runtime]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_translate.py#L539-L718
[omni-hardware]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/docs/engines/omnivoice.md#L20-L35
[benchmark]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/docs/benchmarks.md#L29-L43
[audio-trim]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/audio_dsp.py#L235-L252
[audio-cache]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/dub_speech_checkpoints.py#L1-L158
[natural-take]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_generate.py#L2040-L2065
[fit-planner]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/fit_planner.py#L65-L150
[fitted-captions]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/fitted_subtitles.py#L21-L95
[timing-contract]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/schemas/requests.py#L92-L129
[audio-assembly]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/api/routers/dub_generate.py#L2386-L2529
[fixed-windows]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/subtitle_audio.py#L5-L26
[fixed-window-tests]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/tests/test_subtitle_audio_layout.py#L15-L41
[indextts-duration]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/engines/indextts/__init__.py#L335-L357
[gguf-duration]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/engines/omnivoice_gguf/backend.py#L1424-L1437
[gguf-resident]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/docs/engines/omnivoice-gguf.md#L360-L376
[audio-stretch]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/ffmpeg_utils.py#L654-L708
[character-timing]: https://github.com/debpalash/VoiceStudio/blob/c76cf809007a2aa88e728ad287011b8f95c1e9ba/backend/services/speech_alignment.py#L1-L109
