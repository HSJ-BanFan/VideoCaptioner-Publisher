import os
import re
from pathlib import Path

import yt_dlp
from PyQt5.QtCore import QThread, pyqtSignal

from videocaptioner.config import APPDATA_PATH
from videocaptioner.core.utils.logger import setup_logger

logger = setup_logger("video_download_thread")


class VideoDownloadThread(QThread):
    """视频下载线程类"""

    finished = pyqtSignal(
        str
    )  # 发送下载完成的信号(视频路径, 字幕路径, 缩略图路径, 视频信息)
    progress = pyqtSignal(int, str)  # 发送下载进度的信号
    error = pyqtSignal(str)  # 发送错误信息的信号

    def __init__(self, url: str, work_dir: str):
        super().__init__()
        self.url = url
        self.work_dir = work_dir

    def run(self):
        try:
            video_file_path, _, _, _ = self.download()
            self.finished.emit(video_file_path)
        except Exception as e:
            logger.exception("下载视频失败: %s", str(e))
            self.error.emit(str(e))

    def progress_hook(self, d):
        """下载进度回调函数"""
        if d["status"] == "downloading":
            percent = d["_percent_str"]
            speed = d["_speed_str"]

            # 提取百分比和速度的纯文本
            clean_percent = (
                percent.replace("\x1b[0;94m", "")
                .replace("\x1b[0m", "")
                .strip()
                .replace("%", "")
            )
            clean_speed = speed.replace("\x1b[0;32m", "").replace("\x1b[0m", "").strip()

            self.progress.emit(
                int(float(clean_percent)),
                f"下载进度: {clean_percent}%  速度: {clean_speed}",
            )

    def sanitize_filename(self, name: str, replacement: str = "_") -> str:
        """清理文件名中不允许的字符"""
        # 定义不允许的字符
        forbidden_chars = r'<>:"/\\|?*'

        # 替换不允许的字符
        sanitized = re.sub(f"[{re.escape(forbidden_chars)}]", replacement, name)

        # 移除控制字符
        sanitized = re.sub(r"[\0-\31]", "", sanitized)

        # 去除文件名末尾的空格和点
        sanitized = sanitized.rstrip(" .")

        # 限制文件名长度
        max_length = 255
        if len(sanitized) > max_length:
            base, ext = os.path.splitext(sanitized)
            base_max_length = max_length - len(ext)
            sanitized = base[:base_max_length] + ext

        # 处理Windows保留名称
        windows_reserved_names = {
            "CON",
            "PRN",
            "AUX",
            "NUL",
            "COM1",
            "COM2",
            "COM3",
            "COM4",
            "COM5",
            "COM6",
            "COM7",
            "COM8",
            "COM9",
            "LPT1",
            "LPT2",
            "LPT3",
            "LPT4",
            "LPT5",
            "LPT6",
            "LPT7",
            "LPT8",
            "LPT9",
        }
        name_without_ext = os.path.splitext(sanitized)[0].upper()
        if name_without_ext in windows_reserved_names:
            sanitized = f"{sanitized}_"

        # 如果文件名为空，返回默认名称
        if not sanitized:
            sanitized = "default_filename"

        return sanitized

    def download(self, need_subtitle: bool = True, need_thumbnail: bool = False):
        """下载视频"""
        logger.info("开始下载视频: %s", self.url)

        # 初始化 ydl 选项
        initial_ydl_opts = {
            "outtmpl": {
                "default": "%(title).200s.%(ext)s",  # 限制文件名最长200个字符
                "subtitle": "【下载字幕】.%(ext)s",
                "thumbnail": "thumbnail",
            },
            "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",  # 优先下载mp4格式
            "progress_hooks": [self.progress_hook],  # 下载进度钩子
            "quiet": True,  # 禁用日志输出
            "no_warnings": True,  # 禁用警告信息
            "noprogress": True,
            "writeautomaticsub": False,
            "writesubtitles": False,  # Extract metadata first; only request manual candidates.
            "writethumbnail": need_thumbnail,  # 下载缩略图
            "thumbnail_format": "jpg",  # 指定缩略图的格式
        }

        # 检查 cookies 文件
        cookiefile_path = APPDATA_PATH / "cookies.txt"
        if cookiefile_path.exists():
            logger.info(f"使用cookiefile: {cookiefile_path}")
            initial_ydl_opts["cookiefile"] = str(cookiefile_path)

        with yt_dlp.YoutubeDL(initial_ydl_opts) as ydl:  # type: ignore[arg-type]
            # 提取视频信息（不下载）
            extracted_info = ydl.extract_info(self.url, download=False)
            if not extracted_info:
                raise ValueError("No download metadata returned")
            info_dict = dict(extracted_info)

            # 设置动态下载文件夹为视频标题
            video_title = self.sanitize_filename(str(info_dict.get("title") or "MyVideo"))
            video_work_dir = Path(self.work_dir) / self.sanitize_filename(video_title)
            from videocaptioner.core.caption_source import manual_caption_options
            caption_options = manual_caption_options(info_dict) if need_subtitle else {
                "writesubtitles": False, "writeautomaticsub": False, "subtitleslangs": [],
            }

            # 设置 yt-dlp 下载选项
            ydl_opts = {
                "paths": {
                    "home": str(video_work_dir),
                    "subtitle": str(video_work_dir / "subtitle"),
                    "thumbnail": str(video_work_dir),
                },
            }
            # 更新 yt-dlp 的配置
            ydl.params.update(ydl_opts)  # type: ignore[arg-type]
            ydl.params.update(caption_options)  # type: ignore[arg-type]
            # extract_info ran with subtitle download disabled; recompute its selection.
            info_dict["requested_subtitles"] = ydl.process_subtitles(
                str(info_dict.get("id") or ""), info_dict.get("subtitles") or {}, {},  # type: ignore[arg-type]
            )

            # 使用 process_info 进行下载
            try:
                ydl.process_info(info_dict)  # type: ignore[arg-type]
            except Exception as exc:
                if not caption_options.get("writesubtitles") or "Unable to download video subtitles" not in str(exc):
                    raise
                logger.warning("人工字幕候选下载失败，仅下载视频后进入 ASR")
                ydl.params.update({"writesubtitles": False, "writeautomaticsub": False})
                info_dict["requested_subtitles"] = None
                ydl.process_info(info_dict)  # type: ignore[arg-type]

            # 获取视频文件路径
            video_file_path = Path(ydl.prepare_filename(info_dict))  # type: ignore[arg-type]
            if video_file_path.exists():
                video_file_path = str(video_file_path)
            else:
                video_file_path = None

            # Never promote a downloaded candidate or stale file to production input.
            from videocaptioner.core.caption_source import select_caption_source
            source = select_caption_source(Path(video_file_path)) if video_file_path else None
            subtitle_file_path = str(source.subtitle) if source and source.subtitle else None

            # 获取缩略图文件路径
            thumbnail_file_path = None
            for file in video_work_dir.glob("**/thumbnail*"):
                thumbnail_file_path = str(file)
                break

            logger.info(f"视频下载完成: {video_file_path}")
            logger.info(f"字幕文件路径: {subtitle_file_path}")
            return video_file_path, subtitle_file_path, thumbnail_file_path, info_dict
