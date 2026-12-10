"""Run in a separate offscreen Qt process, never with publish CLI collection."""
def test_gui_configuration_and_widget_use_shared_parakeet_settings(tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QApplication

    from videocaptioner.core.entities import TranscribeModelEnum
    from videocaptioner.ui.common.config import cfg
    from videocaptioner.ui.components.transcription_setting_card import TranscriptionSettingCard
    from videocaptioner.ui.task_factory import TaskFactory

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(cfg, "save", lambda *args, **kwargs: None)
    cfg.transcribe_model.value = TranscribeModelEnum.PARAKEET_V3
    cfg.parakeet_model_dir.value = str(tmp_path)
    cfg.parakeet_device.value = "cpu"
    cfg.parakeet_vad_enabled.value = False
    cfg.parakeet_max_chunk_seconds.value = 23
    task = TaskFactory.create_transcribe_task(str(tmp_path / "audio.wav"))
    assert task.transcribe_config.parakeet.model_dir == str(tmp_path)
    assert task.transcribe_config.parakeet.device == "cpu"
    assert task.transcribe_config.parakeet.vad_enabled is False
    assert task.transcribe_config.parakeet.max_chunk_seconds == 23
    card = TranscriptionSettingCard()
    card.on_model_changed(TranscribeModelEnum.PARAKEET_V3.value)
    assert card.stacked_widget.currentWidget() is card.parakeet_widget
    assert app is not None
    card.close()
