from videocaptioner.cli.commands.dub import _build_dubbing_config
from videocaptioner.cli.config import DEFAULTS, build_config
from videocaptioner.cli.main import _build_cli_overrides, build_parser


def test_dubbing_scheduler_defaults_are_legacy_and_opt_in():
    dubbing = DEFAULTS["dubbing"]
    assert dubbing["scheduler"] == "legacy"
    assert dubbing["pilot_speed_calibration"] is False
    assert dubbing["global_qp_min_rate"] == 1.0
    assert dubbing["global_qp_soft_max_rate"] is None
    assert dubbing["global_qp_w_soft_speed"] == 250.0
    assert dubbing["global_qp_w_soft_speed_l1"] == 12.0
    assert dubbing["global_qp_abs_soft_speed"] == 1.28
    assert dubbing["global_qp_abs_hard_speed"] == 1.40
    assert dubbing["global_qp_soft_max_cps"] == 6.8
    assert dubbing["global_qp_hard_max_cps"] == 8.0
    assert dubbing["global_qp_smooth_pause_decay_ms"] == 1000.0
    assert dubbing["global_qp_native_deadzone"] == 0.12
    assert dubbing["global_qp_w_continuation_gap"] == 3.5
    assert dubbing["global_qp_continuation_start_weight"] == 0.35
    assert dubbing["global_qp_continuation_gap_pad_ms"] == 260
    assert dubbing["pilot_sample_size"] == 20
    assert dubbing["pilot_target_occupancy"] == 0.88
    assert dubbing["pilot_min_speed"] == 0.92
    assert dubbing["pilot_max_speed"] == 1.12
    assert dubbing["pause_aware_grouping"] is False
    assert dubbing["pause_vad_model_path"] == ""
    assert dubbing["pause_silence_break_ms"] == 380
    assert dubbing["source_audio_path"] == ""


def test_build_dubbing_config_forwards_scheduler_and_pilot_fields(tmp_path):
    config = build_config(
        config_path=tmp_path / "missing.toml",
        cli_overrides={
            "dubbing": {
                "provider": "edge",
                "preset": "edge-cn-male",
                "voice": "zh-CN-YunxiNeural",
                "scheduler": "global_qp",
                "global_qp_min_rate": 0.91,
                "global_qp_soft_max_rate": 1.20,
                "global_qp_w_soft_speed": 300.0,
                "global_qp_w_soft_speed_l1": 14.0,
                "global_qp_abs_soft_speed": 1.26,
                "global_qp_abs_hard_speed": 1.42,
                "global_qp_soft_max_cps": 6.5,
                "global_qp_hard_max_cps": 7.8,
                "global_qp_smooth_pause_decay_ms": 850.0,
                "global_qp_native_deadzone": 0.06,
                "global_qp_w_continuation_gap": 4.2,
                "global_qp_continuation_start_weight": 0.25,
                "global_qp_continuation_gap_pad_ms": 220,
                "pilot_speed_calibration": True,
                "pilot_sample_size": 8,
                "pilot_target_occupancy": 0.86,
                "pilot_min_speed": 0.90,
                "pilot_max_speed": 1.10,
                "pause_aware_grouping": True,
                "pause_vad_model_path": "silero.onnx",
                "pause_silence_break_ms": 410,
                "source_audio_path": "source.mp4",
            }
        },
    )
    dub = _build_dubbing_config(config, {})
    assert dub.scheduler == "global_qp"
    assert dub.global_qp_min_rate == 0.91
    assert dub.global_qp_soft_max_rate == 1.20
    assert dub.global_qp_w_soft_speed == 300.0
    assert dub.global_qp_w_soft_speed_l1 == 14.0
    assert dub.global_qp_abs_soft_speed == 1.26
    assert dub.global_qp_abs_hard_speed == 1.42
    assert dub.global_qp_soft_max_cps == 6.5
    assert dub.global_qp_hard_max_cps == 7.8
    assert dub.global_qp_smooth_pause_decay_ms == 850.0
    assert dub.global_qp_native_deadzone == 0.06
    assert dub.global_qp_w_continuation_gap == 4.2
    assert dub.global_qp_continuation_start_weight == 0.25
    assert dub.global_qp_continuation_gap_pad_ms == 220
    assert dub.pilot_speed_calibration is True
    assert dub.pilot_sample_size == 8
    assert dub.pilot_target_occupancy == 0.86
    assert dub.pilot_min_speed == 0.90
    assert dub.pilot_max_speed == 1.10
    assert dub.pause_aware_grouping is True
    assert dub.pause_vad_model_path == "silero.onnx"
    assert dub.pause_silence_break_ms == 410
    assert dub.source_audio_path == "source.mp4"


def test_build_dubbing_config_allows_disabling_perceptual_caps(tmp_path):
    config = build_config(
        config_path=tmp_path / "missing.toml",
        cli_overrides={
            "dubbing": {
                "global_qp_abs_soft_speed": "",
                "global_qp_abs_hard_speed": "",
                "global_qp_soft_max_cps": None,
                "global_qp_hard_max_cps": "",
            }
        },
    )
    dub = _build_dubbing_config(config, {})
    assert dub.global_qp_abs_soft_speed is None
    assert dub.global_qp_abs_hard_speed is None
    assert dub.global_qp_soft_max_cps is None
    assert dub.global_qp_hard_max_cps is None


def test_dub_cli_scheduler_and_pilot_flags_override_config_file(tmp_path):
    parser = build_parser()
    args = parser.parse_args(
        [
            "dub",
            "sub.srt",
            "--scheduler",
            "global_qp",
            "--pilot-speed-calibration",
        ]
    )
    overrides = _build_cli_overrides(args)
    assert overrides["dubbing"]["scheduler"] == "global_qp"
    assert overrides["dubbing"]["pilot_speed_calibration"] is True

    config_path = tmp_path / "config.toml"
    config_path.write_text(
        '[dubbing]\nscheduler = "global_qp"\npilot_speed_calibration = true\n',
        encoding="utf-8",
    )
    disabled = parser.parse_args(["dub", "sub.srt", "--no-pilot-speed-calibration"])
    merged = build_config(
        config_path=config_path,
        cli_overrides=_build_cli_overrides(disabled),
    )
    assert merged["dubbing"]["scheduler"] == "global_qp"
    assert merged["dubbing"]["pilot_speed_calibration"] is False

    omitted = parser.parse_args(["dub", "sub.srt"])
    omitted_overrides = _build_cli_overrides(omitted)
    assert "scheduler" not in omitted_overrides.get("dubbing", {})
    assert "pilot_speed_calibration" not in omitted_overrides.get("dubbing", {})


def test_dub_cli_pause_and_soft_cap_flags_override_config_file(tmp_path):
    parser = build_parser()
    args = parser.parse_args(
        [
            "dub",
            "sub.srt",
            "--pause-aware-grouping",
            "--pause-vad-model",
            "silero.onnx",
            "--source-audio",
            "source.mp4",
            "--soft-max-speed",
            "1.20",
        ]
    )
    overrides = _build_cli_overrides(args)
    assert overrides["dubbing"]["pause_aware_grouping"] is True
    assert overrides["dubbing"]["pause_vad_model_path"] == "silero.onnx"
    assert overrides["dubbing"]["source_audio_path"] == "source.mp4"
    assert overrides["dubbing"]["global_qp_soft_max_rate"] == 1.20

    config_path = tmp_path / "config.toml"
    config_path.write_text(
        '[dubbing]\npause_aware_grouping = true\nglobal_qp_soft_max_rate = 1.20\n',
        encoding="utf-8",
    )
    disabled = parser.parse_args(["dub", "sub.srt", "--no-pause-aware-grouping"])
    merged = build_config(
        config_path=config_path,
        cli_overrides=_build_cli_overrides(disabled),
    )
    assert merged["dubbing"]["pause_aware_grouping"] is False
    assert merged["dubbing"]["global_qp_soft_max_rate"] == 1.20

    omitted = parser.parse_args(["dub", "sub.srt"])
    omitted_overrides = _build_cli_overrides(omitted)
    for key in (
        "pause_aware_grouping",
        "pause_vad_model_path",
        "source_audio_path",
        "global_qp_soft_max_rate",
    ):
        assert key not in omitted_overrides.get("dubbing", {})
