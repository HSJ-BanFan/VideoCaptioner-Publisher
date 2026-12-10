"""Local P3/VAD controls using the same fields as the shared transcription DTO."""

from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLineEdit,
    QSpinBox,
    QWidget,
)

from videocaptioner.ui.common.config import cfg


class ParakeetSettingWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QFormLayout(self)
        self.controls = {}
        for name, label in (("model_dir", "Parakeet v3 ONNX 模型目录"),
                            ("cuda_lib_dir", "CUDA 12/cuDNN 9 DLL 目录（可选）"),
                            ("vad_model_path", "Silero VAD ONNX 文件"),
                            ("report_path", "原始识别报告（留空则在输出旁）")):
            item = getattr(cfg, "parakeet_" + name)
            widget = QLineEdit(str(item.value), self)
            widget.textChanged.connect(lambda value, item=item: cfg.set(item, value))
            layout.addRow(self.tr(label), widget)
            self.controls[name] = widget
        device = QComboBox(self)
        device.addItems(["cuda", "cpu"])
        device.setCurrentText(cfg.parakeet_device.value)
        device.currentTextChanged.connect(lambda value: cfg.set(cfg.parakeet_device, value))
        layout.addRow(self.tr("执行设备（失败不自动回退）"), device)
        self.controls["device"] = device
        for name, label in (("vad_enabled", "VAD 选择停顿边界，保留全部音频"), ("profile", "记录 ONNX 执行证据")):
            item = getattr(cfg, "parakeet_" + name)
            widget = QCheckBox(self)
            widget.setChecked(item.value)
            widget.toggled.connect(lambda value, item=item: cfg.set(item, value))
            layout.addRow(self.tr(label), widget)
            self.controls[name] = widget
        for name, label, minimum, maximum in (
            ("vad_threshold", "VAD 语音阈值", 0.01, 0.99),
            ("vad_negative_threshold", "VAD 结束阈值", 0.01, 0.99),
            ("max_chunk_seconds", "最大块长（秒）", 1, 30),
            ("min_chunk_seconds", "最小块长／保留尾块（秒）", 0.1, 30),
            ("search_window_seconds", "最大块长前停顿搜索（秒）", 0, 30),
        ):
            item = getattr(cfg, "parakeet_" + name)
            widget = QDoubleSpinBox(self)
            widget.setRange(minimum, maximum)
            widget.setDecimals(2)
            widget.setValue(item.value)
            widget.valueChanged.connect(lambda value, item=item: cfg.set(item, value))
            layout.addRow(self.tr(label), widget)
            self.controls[name] = widget
        for name, label, minimum, maximum in (
            ("min_silence_ms", "最小停顿（毫秒）", 0, 3000),
            ("speech_padding_ms", "语音保护边距（毫秒）", 0, 1000),
            ("word_tail_ms", "末子词后的词尾上限（毫秒，派生时轴）", 1, 2000),
            ("cpu_threads", "CPU 线程", 1, 32),
        ):
            item = getattr(cfg, "parakeet_" + name)
            widget = QSpinBox(self)
            widget.setRange(minimum, maximum)
            widget.setValue(item.value)
            widget.valueChanged.connect(lambda value, item=item: cfg.set(item, value))
            layout.addRow(self.tr(label), widget)
            self.controls[name] = widget
