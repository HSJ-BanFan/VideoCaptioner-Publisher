# 回到 VideoCaptioner-Publisher 的迭代记录

2026-12-06。用户因 VoiceStudio 的翻译及配音实际效果不满意，决定放弃该路线，后续以本项目继续迭代。

## 当前范围

- 主项目：`D:/02_Dev/Workbenches/Orca/VideoCaptioner-Publisher`。
- 核对时分支：`feat/local-same-video-validation`，HEAD `6f9a8342c795bd737b5e76a200adce7614236f1e`。
- 保留当前未提交的 `uv.lock`、GLOSSARY 和设计/研究文档；本轮没有修改翻译或配音业务代码。
- 继续使用 [成品优化方案 V1.2](quality-speed-v1.2-20261205.md) 作为已有方向，不将 VoiceStudio-Core 的代码移入本项目。

单视频上下文、实际来源依据、整句连续性、紧凑保真中文和真实总耗时仍是用户已确认的目标。具体词语及译法来自视频数据，不写入业务代码。

## VoiceStudio 收尾

Codex Dispatch `ctx_93811d05ca4b` 已停止，Orca 确认 `process_stopped` / `liveness=exited`。其开发停在 P0，不作为已实现或已验收方案。

`context-preparation-v1` 和 `sentence-translation` 两个实验工作树已移除；源码、未提交改动和 Git 分支历史已归档。旧 Core 项目从 Orca 侧栏隐藏，原开发目录已移出工作区。

归档：`D:/02_Dev/Archives/VoiceStudio-abandoned-20261206-152005`。

- `VoiceStudio-Core/`：完整主仓源码及 Git 元数据，Git 完整性检查通过。
- 三个 `*-source.zip` 与文件哈希清单：主工作区及两个实验工作区的源码快照。
- `git-history.bundle`：各分支历史，已验证。
- `records/`：关键译文、字幕、报告、实验脚本和已退休的独立 CLI 设计。
- `cleanup-result.json`：清理范围、归档映射及保留文件的哈希验证。

首轮目录移动留下部分隐藏项，已通过逐文件哈希验证补齐归档仓库；自动审批拒绝后续递归删除，剩余原目录改为整体移入 `partial-move-remainder/`，作为额外保留副本。

VoiceStudio 专用生成音视频、TTS 缓存、临时依赖与上游检视副本已清理。空间估算约 2 GiB，来自清理前目录统计减归档后大小，不是文件系统空闲空间实测。

## 保留的回归材料

VideoCaptioner 原测试目录不变：

- `C:/Users/33308/Videos/yt2bili/vc-dual-ten-20261205-paired`：前十段原 ASR、优化英文、两模型译文及比较报告。
- `C:/Users/33308/Videos/yt2bili/vc-gpt-ten-dubbing-20261205`：18 分 01 秒 GPT/云希配音预览和技术验证记录。

GPT 双语 SRT 与原配音预览已验证 SHA-256 未变。历史材料包含未验收的补充译文、高倍率配音及同步告警，作为观察基线，不称为生产质量真值。

VoiceStudio 试验中的原始 18 分钟音画片段和优化英文也保留，现路径为：

- `D:/02_Dev/Archives/VoiceStudio-abandoned-20261206-152005/records/voicestudio-full-20261206/source_18min_original_av.mp4`
- 同目录 `gpt_retry/target_segments.json`

两项移动后的 SHA-256 与清理前一致；原始完整素材及 yt2bili Jobs 未被修改。

## 下一轮代码落点

本轮静态核对仍存在下列路径，后续应先在本项目验证，不机械迁移另一项目的调度：

1. `videocaptioner/core/dubbing/pipeline.py` 的 `_process_segment` 会因超长删除有效原音缓存，`_synthesize_with_duration_retry` 最多执行三轮。优先修复普通有效音频的无效重试，异常恢复保留有限预算。
2. `_fit_segment` 使用整个原音文件的时长。先保守分析首尾空白和真实发声跨度，再验证适配收益与弱音完整性。
3. `videocaptioner/core/speech/providers.py` 的 Edge `_save` 只保存音频；后续小范围测试在同一合成响应保留边界元数据及换算字幕时间。
4. 再验证明确同句的发声分组与源窗口排程，检查关键子句、跨段边缘、实际碰撞和尾部。整体总长一致不能替代内容对应画面。
5. 文字路径沿 V1.2：保留英文优化及原始 ASR，对照单遍翻译、共享单视频上下文、候选表达和有预算的局部复核；缓存依赖与所有阶段成本一并计入。

下一轮保持同一 18 分钟来源、配置和可追溯阶段产物。先拿到本项目的改前/改后证据，再决定默认开启哪些能力。用户这次授权的是清理并转换主项目，本记录不代表新业务改造已执行。
