"""Offline contracts for complete-input VAD chunking and P3 timestamp handling."""
import importlib

import pytest


@pytest.mark.parametrize("speech", [[], [(0, 960000)], [(10000, 20000), (30000, 50000)]])
def test_chunk_plan_keeps_every_sample_including_silence(speech):
    module = importlib.import_module("videocaptioner.core.asr.vad_chunking")
    chunks = module.plan_chunks(960123, speech, sample_rate=16000, max_chunk_seconds=30)
    assert chunks[0].start_sample == 0
    assert chunks[-1].end_sample == 960123
    assert all(a.end_sample == b.start_sample for a, b in zip(chunks, chunks[1:]))
    assert all(0 < c.end_sample - c.start_sample <= 480000 for c in chunks)
    assert sum(c.end_sample - c.start_sample for c in chunks) == 960123


def test_pause_boundary_is_selected_without_dropping_pause():
    module = importlib.import_module("videocaptioner.core.asr.vad_chunking")
    chunks = module.plan_chunks(640000, [(0, 400000), (448000, 640000)], sample_rate=16000,
                                max_chunk_seconds=30, padding_ms=0)
    assert 400000 <= chunks[0].end_sample <= 448000
    assert "pause" in chunks[0].boundary_reason
    assert chunks[1].start_sample == chunks[0].end_sample


def test_no_pause_has_explicit_hard_limit_and_reserves_short_tail():
    module = importlib.import_module("videocaptioner.core.asr.vad_chunking")
    chunks = module.plan_chunks(496000, [(0, 496000)], sample_rate=16000, max_chunk_seconds=30)
    assert "hard" in chunks[0].boundary_reason
    assert chunks[-1].end_sample - chunks[-1].start_sample >= 80000
    assert chunks[0].end_sample <= 480000


def test_short_input_and_invalid_limits():
    module = importlib.import_module("videocaptioner.core.asr.vad_chunking")
    assert module.plan_chunks(128, [], sample_rate=16000)[0].end_sample == 128
    with pytest.raises(ValueError, match="maximum"):
        module.plan_chunks(100, [], max_chunk_seconds=0)


def test_word_tail_does_not_extend_through_long_silence():
    module = importlib.import_module("videocaptioner.core.asr.vad_chunking")
    words = [{"text": "Thanks.", "start_ms": 1000, "last_token_ms": 1120, "end_ms": 8000}]
    result = module.fit_word_timings(words, 8000, tail_ms=400)
    assert result[0]["end_ms"] == 1520
    assert result[0]["raw_end_ms"] == 8000
    assert result[0]["end_source"] == "last_token_plus_tail_limit"
    assert words[0]["end_ms"] == 8000


def test_same_frame_and_outside_words_are_kept_and_mapped_once():
    module = importlib.import_module("videocaptioner.core.asr.vad_chunking")
    words = [{"text": "a", "start_ms": 100, "last_token_ms": 100, "end_ms": 100},
             {"text": "sprite", "start_ms": 100, "last_token_ms": 200, "end_ms": 300},
             {"text": "end", "start_ms": 1200, "last_token_ms": 1200, "end_ms": 1500}]
    fitted = module.fit_word_timings(words, 1000, offset_ms=2500)
    assert [w["text"] for w in fitted] == ["a", "sprite", "end"]
    assert all(2500 <= w["start_ms"] < w["end_ms"] <= 3500 for w in fitted)
    assert all(a["end_ms"] <= b["start_ms"] for a, b in zip(fitted, fitted[1:]))
    assert fitted[0]["start_ms"] == 2600
    assert fitted[-1]["raw_start_ms"] == 1200


def test_optional_runtime_failure_gives_install_action(monkeypatch):
    module = importlib.import_module("videocaptioner.core.asr.parakeet_v3")
    original = importlib.import_module

    def missing(name, *args, **kwargs):
        if name == "onnx_asr":
            raise ImportError("not installed")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", missing)
    with pytest.raises(RuntimeError, match="uv sync --extra parakeet"):
        module.load_runtime()


def test_explicit_cuda_rejects_cpu_fallback():
    from types import SimpleNamespace

    from videocaptioner.core.asr.parakeet_v3 import validate_sessions

    with pytest.raises(RuntimeError, match="no silent CPU fallback"):
        validate_sessions({"encoder": SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])}, "CUDAExecutionProvider")
    validate_sessions({"encoder": SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])}, "CUDAExecutionProvider")


def test_factory_uses_resident_parakeet_and_keeps_default_backend():
    from videocaptioner.core.asr.parakeet_v3 import ParakeetV3ASR
    from videocaptioner.core.asr.transcribe import _create_asr_instance
    from videocaptioner.core.entities import TranscribeConfig, TranscribeModelEnum

    instance = _create_asr_instance("input.wav", TranscribeConfig(transcribe_model=TranscribeModelEnum.PARAKEET_V3))
    assert isinstance(instance, ParakeetV3ASR)


def test_tdt_subwords_and_raw_starts_remain_available():
    from videocaptioner.core.asr.parakeet_v3 import ParakeetV3ASR

    words = ParakeetV3ASR._words({"tokens": ["An", " a", " sprite", "!"], "timestamps": [0, 0.1, 0.2, 0.3]}, 5000)
    assert [w["text"] for w in words] == ["An", "a", "sprite!"]
    assert words[-1]["last_token_ms"] == 300
    assert words[-1]["end_ms"] == 5000
    with pytest.raises(RuntimeError, match="counts differ"):
        ParakeetV3ASR._words({"tokens": ["An"], "timestamps": []}, 1000)


def test_vad_scans_silence_and_low_volume_without_filtering(tmp_path):
    from types import SimpleNamespace

    import numpy as np

    from videocaptioner.core.asr.parakeet_v3 import ParakeetV3ASR
    from videocaptioner.core.asr.vad_chunking import plan_chunks
    from videocaptioner.core.entities import ParakeetConfig

    class Session:
        def __init__(self, *args, **kwargs):
            assert kwargs["providers"] == ["CPUExecutionProvider"]

        def get_inputs(self):
            return [SimpleNamespace(name=n, shape=[]) for n in ["input", "state", "sr"]]

        def run(self, names, values):
            return np.array([[0.01]], dtype=np.float32), values["state"]

        def get_providers(self):
            return ["CPUExecutionProvider"]

    model = tmp_path / "silero.onnx"
    model.write_bytes(b"test seam, not real weights")
    config = ParakeetConfig(vad_model_path=str(model))
    asr = ParakeetV3ASR("input.wav", config)
    pcm = np.array([0.0] * 512 + [0.00001] * 513, dtype=np.float32)
    original = pcm.copy()
    ort = SimpleNamespace(SessionOptions=lambda: SimpleNamespace(), InferenceSession=Session)
    intervals = asr._vad(pcm, ort, np)
    assert intervals == []
    assert np.array_equal(pcm, original)
    frames = asr.report["vad"]["probabilities"]
    assert len(frames) == 3 and frames[-1]["end_sample"] == len(pcm)
    chunks = plan_chunks(len(pcm), intervals)
    assert sum(c.end_sample - c.start_sample for c in chunks) == len(pcm)


def test_failed_asr_restores_process_path(monkeypatch):
    import os

    from videocaptioner.core.asr.parakeet_v3 import ParakeetV3ASR
    from videocaptioner.core.entities import ParakeetConfig

    monkeypatch.setenv("PATH", "original-path")
    instance = ParakeetV3ASR("none.wav", ParakeetConfig())
    monkeypatch.setenv("PATH", "temporary-library-path")
    with pytest.raises(ValueError, match="model_dir"):
        instance.run()
    assert os.environ["PATH"] == "original-path"


@pytest.fixture
def report_failure_run(monkeypatch, tmp_path):
    import os
    from dataclasses import dataclass
    from types import SimpleNamespace

    import numpy as np

    import videocaptioner.core.asr.parakeet_v3 as module
    from videocaptioner.core.entities import ParakeetConfig

    @dataclass
    class Result:
        text: str
        tokens: list
        timestamps: list

    state = SimpleNamespace(primary=None, calls=0, closed=False)
    session = SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider"], get_provider_options=lambda: {})

    def recognize(*args, **kwargs):
        state.calls += 1
        if state.primary is not None:
            raise state.primary
        return Result("Hello", ["Hello"], [0.1])

    model = SimpleNamespace(asr=SimpleNamespace(_encoder=session, _decoder_joint=session), recognize=recognize)
    model.with_timestamps = lambda: model
    runtime = SimpleNamespace(__version__="0.12.0", load_model=lambda *args, **kwargs: model)
    ort = SimpleNamespace(__version__="1.23.2", SessionOptions=SimpleNamespace)
    monkeypatch.setattr(module, "load_runtime", lambda: (runtime, ort, np))
    directory = tmp_path / "model"
    directory.mkdir()
    monkeypatch.setenv("PATH", "original-path")
    instance = module.ParakeetV3ASR("input.wav", ParakeetConfig(model_dir=str(directory), vad_enabled=False,
                                                              report_path=str(tmp_path / "report.json")))
    monkeypatch.setattr(instance, "_verify_model", lambda: None)
    monkeypatch.setattr(instance, "_read_audio", lambda _: np.zeros(8000, dtype=np.float32))

    def libraries():
        os.environ["PATH"] = "temporary-CUDA-search-path"
        instance._dll_handles.append(SimpleNamespace(close=lambda: setattr(state, "closed", True)))

    monkeypatch.setattr(instance, "_cuda_libraries", libraries)
    state.report_error = PermissionError("report write denied")

    def denied_report():
        raise state.report_error

    monkeypatch.setattr(instance, "_save_report", denied_report)
    return instance, state


def test_successful_run_report_failure_still_restores_path_and_closes_dll(report_failure_run):
    import os

    instance, state = report_failure_run
    with pytest.raises(PermissionError, match="report write denied") as caught:
        instance.run()
    assert caught.value is state.report_error
    assert state.calls == 1 and instance.report["status"] == "completed"
    assert os.environ["PATH"] == "original-path"
    assert state.closed
    assert instance.report["report_write_error"]["error_type"] == "PermissionError"


def test_primary_run_failure_survives_report_failure_and_cleanup(report_failure_run, capsys):
    import os

    instance, state = report_failure_run
    state.primary = ValueError("primary inference failure")
    with pytest.raises(ValueError, match="primary inference failure") as caught:
        instance.run()
    assert caught.value is state.primary
    assert state.calls == 1 and instance.report["error"] == "primary inference failure"
    assert os.environ["PATH"] == "original-path"
    assert state.closed
    assert instance.report["report_write_error"]["error"] == "report write denied"
    assert caught.value.parakeet_report_write_error is state.report_error
    assert "report write denied" in capsys.readouterr().err


def test_relative_cuda_directory_is_absolute_for_windows_loader(monkeypatch, tmp_path):
    import os
    from pathlib import Path
    from types import SimpleNamespace

    import videocaptioner.core.asr.parakeet_v3 as module
    from videocaptioner.core.entities import ParakeetConfig

    (tmp_path / "cuda").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "original-path")
    config = ParakeetConfig(model_dir=str(tmp_path), cuda_lib_dir="cuda", vad_enabled=False)
    module.validate_paths(config)
    calls = []

    def add_directory(path):
        calls.append(("add_directory", path))
        assert Path(path).is_absolute(), "Windows DLL search directory must be absolute"
        return SimpleNamespace(close=lambda: None)

    def load_library(path):
        calls.append(("load_library", path))
        assert Path(path).is_absolute(), "Windows CUDA DLL filename must be absolute"
        return SimpleNamespace(cudaDeviceSynchronize=lambda: 0)

    monkeypatch.setattr(module.platform, "system", lambda: "Windows")
    monkeypatch.setattr(module.os, "add_dll_directory", add_directory, raising=False)
    monkeypatch.setattr(module.ctypes, "WinDLL", load_library, raising=False)
    instance = module.ParakeetV3ASR("input.wav", config)
    try:
        instance._cuda_libraries()
        absolute = str((tmp_path / "cuda").resolve())
        assert calls == [("add_directory", absolute), ("load_library", str(Path(absolute) / "cudart64_12.dll"))]
        assert os.environ["PATH"].split(os.pathsep)[0] == absolute
        assert config.cuda_lib_dir == "cuda"
    finally:
        os.environ["PATH"] = "original-path"
        for handle in instance._dll_handles:
            handle.close()
