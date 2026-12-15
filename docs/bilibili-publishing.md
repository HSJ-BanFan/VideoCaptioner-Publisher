# B站成片投稿

本项目负责译配、字幕和剪辑，也可直接接收其他工具生成的成片。复用已验证的投稿方式：可编辑计划 → 离线校验 → 预演 → 已授权上传 → 回执对账 → 公开状态和置顶目录回读。无需安装 yt2bili-proto。

`download` 默认保存同名 `.info.json` 和封面；可用 `--no-metadata`、`--no-thumbnail` 跳过。metadata 只保存公开的标题、作者、来源、简介、章节和标签等字段，不保存请求 headers 或 cookies。封面在 FFmpeg 可用时转为 JPEG，否则保留原格式；封面获取或转换失败不阻断视频下载。

`process` 将 metadata 传给字幕上下文，并为最终输出保存同 stem 的 metadata 和封面，包括另选输出目录或文件名的情况。已有 sidecar 不覆盖。`publish init` 自动匹配视频同 stem 的 `.info.json` 和 `.jpg/.jpeg/.png/.webp`，JPEG 优先；`--metadata-file`、`--cover` 可指定其他文件。目录中的截图或其他 stem 的 `source.*` 不参与自动发现。先检查自动生成的来源、版权类型和封面，再继续发布；显式 `--copyright`、标题、简介和标签仍优先。

```powershell
videocaptioner publish init final.mp4 -o release --title '视频标题' --copyright 1 --desc '简介' --tags '开源,创作' --json
videocaptioner publish validate release --json
videocaptioner publish upload release --json
```

先编辑 `release/publish_plan.json` 的标题、简介、标签、封面、分区和 `human_type2`。转载保留原地址与声明。封面需人工复核，成片需完成媒体验收；`validate` 检查发布契约和文件，不代表完整音画质量验收。

作品已授权真实上传与公开发布后：

```powershell
videocaptioner publish upload release --cookie-file '外部凭据.json' --exec --confirm-public --json
videocaptioner publish reconcile release --cookie-file '外部凭据.json' --json
```

上传 `uncertain` 时保留回执，先对账；不盲目重传或换工具再投。`succeeded` 表示上传身份已核实，审核与公开状态由后续回读核验。凭据仅通过文件引用交给 Adapter。

需要置顶目录时创建 `release/comment_plan.json`：

```json
{
  "schema_version": 1,
  "seek_directory": "章节一览\n00:00 效果展示\n00:05 表情切换\n\n项目地址：https://github.com/OWNER/REPO"
}
```

```powershell
videocaptioner publish followup release --json
videocaptioner publish followup release --cookie-file '外部凭据.json' --exec --confirm-public --once --budget-seconds 30 --json
```

`followup` 默认离线预演。执行时使用原上传账号，回读完整标题、简介、审核状态与公开可见性；可选地发布并置顶目录，再验证上传者的相同评论与置顶状态。它不重复上传、不自动修改公开状态、不提交原生章节。B站当前只允许超过一分钟的视频添加原生章节；短片采用置顶时间目录。

每次后续调用最多运行 60 秒，每次 HTTP 最多 10 秒；等待审核返回 `waiting_remote` 与下次时间，结果不确定保留 `followup` 写前意图。重复调用通过远端评论回读恢复，已发布评论不再重复发出。计划变化、账号变化、身份或文案冲突会阻断写入；风控进入 `awaiting_human`。

本轮参考实投为 [大肥鱼 Live2D 展示](https://www.bilibili.com/video/BV1HMCJzDEyG/)，该片在原工具完成发布。新模块通过离线协议回放验证相同流程，不以这条旧投稿冒充新模块的线上实投。
