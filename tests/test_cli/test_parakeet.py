"""P3 options must reach the shared configuration through both CLI entrypoints."""
import pytest

from videocaptioner.cli.config import DEFAULTS
from videocaptioner.cli.main import _build_cli_overrides, build_parser


@pytest.mark.parametrize("command", ["transcribe", "process"])
def test_parakeet_parser_and_overrides_are_identical(command):
    args = build_parser().parse_args([command, "input.wav", "--asr", "parakeet-v3",
        "--parakeet-model-dir", "model", "--parakeet-device", "cuda", "--parakeet-vad",
        "--parakeet-vad-model", "silero.onnx", "--parakeet-vad-threshold", "0.42",
        "--parakeet-max-chunk-seconds", "26"])
    cfg = _build_cli_overrides(args)["transcribe"]
    assert cfg["asr"] == "parakeet-v3"
    assert cfg["parakeet"]["model_dir"] == "model"
    assert cfg["parakeet"]["device"] == "cuda"
    assert cfg["parakeet"]["vad_enabled"] is True
    assert cfg["parakeet"]["vad_model_path"] == "silero.onnx"
    assert cfg["parakeet"]["vad_threshold"] == 0.42
    assert cfg["parakeet"]["max_chunk_seconds"] == 26
    assert DEFAULTS["transcribe"]["asr"] == "bijian"


def test_cli_builds_shared_parakeet_config_without_optional_runtime():
    from videocaptioner.cli.commands.transcribe import build_transcribe_config
    from videocaptioner.core.entities import TranscribeModelEnum

    config = build_transcribe_config({"transcribe": {"asr": "parakeet-v3", "language": "en",
        "parakeet": {"model_dir": "models", "device": "cuda", "vad_enabled": False,
                     "max_chunk_seconds": 24}}}, need_word_time_stamp=True)
    assert config.transcribe_model == TranscribeModelEnum.PARAKEET_V3
    assert config.need_word_time_stamp is True
    assert config.parakeet.model_dir == "models"
    assert config.parakeet.vad_enabled is False
    assert config.parakeet.max_chunk_seconds == 24


def test_config_init_can_select_parakeet():
    args = build_parser().parse_args(["config", "init", "--asr", "parakeet-v3"])
    assert args.asr == "parakeet-v3"
