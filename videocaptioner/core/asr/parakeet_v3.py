"""Local Parakeet TDT v3 with pause-aware, complete-input Silero chunking."""

import ctypes
import dataclasses
import hashlib
import importlib
import importlib.util
import json
import os
import platform
import sys
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

from videocaptioner.core.entities import ParakeetConfig

from .asr_data import ASRData, ASRDataSeg
from .vad_chunking import fit_word_timings, plan_chunks

MODEL_REPO = "istupakov/parakeet-tdt-0.6b-v3-onnx"
MODEL_REVISION = "8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce"
MODEL_HASHES = {
    "config.json": "666903c76b9798caf2c210afd4f6cd60b08a8dbf9800ec8d7a3bc0d2148ac466",
    "decoder_joint-model.onnx": "e978ddf6688527182c10fde2eb4b83068421648985ef23f7a86be732be8706c1",
    "encoder-model.onnx": "98a74b21b4cc0017c1e7030319a4a96f4a9506e50f0708f3a516d02a77c96bb1",
    "encoder-model.onnx.data": "9a22d372c51455c34f13405da2520baefb7125bd16981397561423ed32d24f36",
    "vocab.txt": "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_runtime():
    """Keep the optional runtime outside normal CLI/other-backend imports."""
    try:
        return tuple(importlib.import_module(name) for name in ("onnx_asr", "onnxruntime", "numpy"))
    except ImportError as exc:
        raise RuntimeError("Parakeet dependencies are missing; run: uv sync --extra parakeet") from exc


def validate_paths(config: ParakeetConfig) -> None:
    config.validate()
    if not config.model_dir or not Path(config.model_dir).is_dir():
        raise ValueError("Set transcribe.parakeet.model_dir to the downloaded Parakeet v3 ONNX model directory")
    if config.vad_enabled and (not config.vad_model_path or
                              Path(config.vad_model_path).suffix.lower() != ".onnx" or
                              not Path(config.vad_model_path).is_file()):
        raise ValueError("Set transcribe.parakeet.vad_model_path to a local Silero VAD .onnx file, or explicitly disable VAD")
    if config.cuda_lib_dir and not Path(config.cuda_lib_dir).is_dir():
        raise ValueError("Parakeet cuda_lib_dir must be a directory containing compatible CUDA 12/cuDNN 9 libraries")


def validate_sessions(sessions: dict, provider: str) -> None:
    if any(not s.get_providers() or s.get_providers()[0] != provider for s in sessions.values()):
        raise RuntimeError("Parakeet actual provider differs from requested device; no silent CPU fallback. Install compatible CUDA 12/cuDNN 9 or select explicit device=cpu")


class ParakeetV3ASR:
    """One resident model, serial chunks, raw starts and explicit derived word ends."""

    def __init__(self, audio_path: str, config: ParakeetConfig, need_word_time_stamp: bool = True):
        self.audio_path = audio_path
        self.config = config
        self.need_word_time_stamp = need_word_time_stamp
        self.report: dict = {"status": "starting", "chunks": [], "timings": {}, "no_asr_cache": True,
                             "no_prompt_context_hotwords": True, "all_input_samples_retained": True}
        self._dll_handles: list = []
        self._cuda = None
        self._original_path = os.environ.get("PATH")

    def _save_report(self) -> None:
        if self.config.report_path:
            path = Path(self.config.report_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.report, ensure_ascii=False, indent=2), encoding="utf-8")

    def _cuda_libraries(self) -> None:
        if self.config.device != "cuda" or platform.system() != "Windows":
            return
        directory = Path(self.config.cuda_lib_dir) if self.config.cuda_lib_dir else None
        if directory is None:
            spec = importlib.util.find_spec("torch")
            if spec and spec.origin:
                candidate = Path(spec.origin).parent / "lib"
                if candidate.is_dir():
                    directory = candidate
        if directory:
            directory = directory.resolve()
            self._dll_handles.append(os.add_dll_directory(str(directory)))
            # ORT's Windows provider loader also searches process PATH. Restore
            # it after ASR so later FFmpeg uses its independently chosen binary.
            os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")
        try:
            self._cuda = ctypes.WinDLL(str(directory / "cudart64_12.dll") if directory else "cudart64_12.dll")
        except OSError as exc:
            raise RuntimeError("Parakeet CUDA requires compatible CUDA 12/cuDNN 9 DLLs; set transcribe.parakeet.cuda_lib_dir or choose explicit device=cpu") from exc

    def _synchronize(self) -> None:
        if self._cuda and self._cuda.cudaDeviceSynchronize() != 0:
            raise RuntimeError("Parakeet CUDA synchronization failed")

    def _verify_model(self) -> None:
        directory = Path(self.config.model_dir)
        values = {}
        for name, expected in MODEL_HASHES.items():
            path = directory / name
            if not path.is_file():
                raise RuntimeError(f"Missing Parakeet model file {name}; download {MODEL_REPO} revision {MODEL_REVISION}")
            value = file_sha256(path)
            if value != expected:
                raise RuntimeError(f"Parakeet file {name} does not match the supported community v3 release {MODEL_REVISION}")
            values[name] = value
        self.report["model"] = {"repo": MODEL_REPO, "revision": MODEL_REVISION,
                                "community_conversion": True, "declared_parent": "nvidia/parakeet-tdt-0.6b-v3",
                                "conversion_parent_revision_verified": False, "file_sha256": values}

    def _read_audio(self, np):
        import wave

        path = Path(self.audio_path)
        try:
            with wave.open(str(path), "rb") as stream:
                if stream.getframerate() != 16000 or stream.getnchannels() != 1 or stream.getsampwidth() != 2:
                    raise ValueError("conversion required")
                data = stream.readframes(stream.getnframes())
        except (wave.Error, ValueError):
            from pydub import AudioSegment

            audio = AudioSegment.from_file(self.audio_path).set_frame_rate(16000).set_channels(1).set_sample_width(2)
            data = audio.raw_data
        pcm = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768
        self.report["input"] = {"path": str(path), "file_sha256": file_sha256(path), "pcm_sha256": hashlib.sha256(data).hexdigest(),
                                "sample_rate": 16000, "samples": len(pcm), "duration_seconds": len(pcm) / 16000}
        return pcm

    def _vad(self, pcm, ort, np) -> list[tuple[int, int]]:
        if not self.config.vad_enabled:
            self.report["vad"] = {"enabled": False, "audio_not_filtered": True}
            return []
        before = time.perf_counter()
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.config.cpu_threads
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(self.config.vad_model_path, sess_options=options, providers=["CPUExecutionProvider"])
        required = {x.name: x for x in session.get_inputs()}
        if not {"input", "state", "sr"}.issubset(required):
            raise RuntimeError("Silero VAD ONNX must expose input, state and sr tensors")
        self.report["timings"]["vad_model_load_seconds"] = time.perf_counter() - before
        before = time.perf_counter()
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros(64, dtype=np.float32)
        rate = np.array(16000, dtype=np.int64) if not required["sr"].shape else np.array([16000], dtype=np.int64)
        probabilities = []
        speech = []
        speech_start = None
        for offset in range(0, len(pcm), 512):
            piece = pcm[offset:offset + 512]
            padded = np.pad(piece, (0, 512 - len(piece)))
            output, state = session.run(["output", "stateN"], {
                "input": np.concatenate((context, padded))[None, :], "state": state, "sr": rate,
            })
            context = padded[-64:]
            probability = float(output.reshape(-1)[0])
            end = min(offset + 512, len(pcm))
            probabilities.append({"start_sample": offset, "end_sample": end, "probability": probability})
            if speech_start is None and probability >= self.config.vad_threshold:
                speech_start = offset
            elif speech_start is not None and probability < self.config.vad_negative_threshold:
                speech.append((speech_start, offset))
                speech_start = None
        if speech_start is not None:
            speech.append((speech_start, len(pcm)))
        self.report["timings"]["vad_inference_seconds"] = time.perf_counter() - before
        self.report["vad"] = {"enabled": True, "provider": session.get_providers(), "model_sha256": file_sha256(Path(self.config.vad_model_path)),
                              "frame_samples": 512, "context_samples": 64, "probabilities": probabilities,
                              "raw_speech_intervals_samples": speech, "audio_not_filtered": True}
        return speech

    @staticmethod
    def _words(result: dict, duration_ms: int) -> list[dict]:
        tokens, starts = result.get("tokens") or [], result.get("timestamps") or []
        if len(tokens) != len(starts):
            raise RuntimeError("Parakeet TDT token/start counts differ")
        words: list[dict] = []
        for token, start in zip(tokens, starts):
            value = round(start * 1000)
            if token.startswith(" ") or not words:
                words.append({"text": token.lstrip(), "start_ms": value, "last_token_ms": value})
            else:
                words[-1]["text"] += token
                words[-1]["last_token_ms"] = value
        for i, word in enumerate(words):
            word["end_ms"] = words[i + 1]["start_ms"] if i + 1 < len(words) else duration_ms
        return words

    def _profiles(self, model) -> None:
        if not self.config.profile:
            return
        directory = Path(self.config.report_path).with_suffix(".profiles")
        directory.mkdir(parents=True, exist_ok=True)
        profiles = {}
        for name, session in (("encoder", model.asr._encoder), ("decoder_joint", model.asr._decoder_joint)):
            vendor = Path(session.end_profiling())
            text = vendor.read_text(encoding="utf-8")
            # Capture while sessions still live; auxiliary ORT sessions may reuse a vendor filename on shutdown.
            events, _ = json.JSONDecoder().raw_decode(text.lstrip())
            copy = directory / f"{name}.json"
            copy.write_text(json.dumps(events, indent=2), encoding="utf-8")
            counts = {}
            for event in events:
                args = event.get("args", {})
                if args.get("provider"):
                    key = args["provider"] + "/" + args.get("op_name", "unknown")
                    counts[key] = counts.get(key, 0) + 1
            profiles[name] = {"path": str(copy), "sha256": file_sha256(copy), "executed_nodes": counts}
        self.report["execution_profiles"] = profiles

    def run(self, callback: Optional[Callable[[int, str], None]] = None) -> ASRData:
        callback = callback or (lambda progress, message: None)
        started = time.perf_counter()
        model = None
        primary_error: BaseException | None = None
        try:
            validate_paths(self.config)
            before = time.perf_counter()
            onnx_asr, ort, np = load_runtime()
            self.report["timings"]["runtime_import_seconds"] = time.perf_counter() - before
            self.report["runtime"] = {"onnx_asr": getattr(onnx_asr, "__version__", "unknown"),
                                      "onnxruntime": ort.__version__, "numpy": np.__version__}
            if self.config.device == "cuda" and ort.__version__ != "1.23.2":
                raise RuntimeError("Parakeet CUDA requires the tested ONNX Runtime GPU 1.23.2; run uv sync --extra parakeet in an isolated environment")
            callback(5, "Verifying Parakeet model")
            before = time.perf_counter()
            self._verify_model()
            self.report["timings"]["model_verify_seconds"] = time.perf_counter() - before
            before = time.perf_counter()
            pcm = self._read_audio(np)
            self.report["timings"]["audio_load_seconds"] = time.perf_counter() - before
            speech = self._vad(pcm, ort, np)
            chunks = plan_chunks(len(pcm), speech, max_chunk_seconds=self.config.max_chunk_seconds,
                                 min_chunk_seconds=self.config.min_chunk_seconds, search_window_seconds=self.config.search_window_seconds,
                                 min_silence_ms=self.config.min_silence_ms, padding_ms=self.config.speech_padding_ms)
            self.report["chunk_plan"] = [dataclasses.asdict(chunk) for chunk in chunks]
            self.report["settings"] = dataclasses.asdict(self.config)
            self._cuda_libraries()
            provider = "CUDAExecutionProvider" if self.config.device == "cuda" else "CPUExecutionProvider"
            options = ort.SessionOptions()
            options.intra_op_num_threads = self.config.cpu_threads
            options.inter_op_num_threads = 1
            if self.config.profile:
                if not self.config.report_path:
                    raise ValueError("Parakeet profiling requires a report_path")
                vendor_dir = Path(self.config.report_path).with_suffix(".profiles") / "vendor"
                vendor_dir.mkdir(parents=True, exist_ok=True)
                options.enable_profiling = True
                options.profile_file_prefix = str(vendor_dir / ("trace_" + uuid.uuid4().hex))
            before = time.perf_counter()
            model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", self.config.model_dir, quantization=None,
                                       sess_options=options, providers=[provider], provider_options=[{"use_tf32": "1"}],
                                       preprocessor_config={"use_numpy_preprocessors": True}).with_timestamps()
            sessions = {"encoder": model.asr._encoder, "decoder_joint": model.asr._decoder_joint}
            actual = {name: {"providers": s.get_providers(), "options": s.get_provider_options()} for name, s in sessions.items()}
            self.report["actual_sessions"] = actual
            validate_sessions(sessions, provider)
            self._synchronize()
            self.report["timings"]["model_load_seconds"] = time.perf_counter() - before
            self.report["device"] = self.config.device
            self.report["precision"] = "unquantized ONNX float32; CPU NumPy preprocessing"
            self.report["language_control"] = "v3 multilingual automatic detection; no forced language or prompt"
            segments = []
            before = time.perf_counter()
            for i, chunk in enumerate(chunks):
                piece = pcm[chunk.start_sample:chunk.end_sample]
                chunk_started = time.perf_counter()
                result = dataclasses.asdict(model.recognize(piece, sample_rate=16000))
                self._synchronize()
                offset_ms = round(chunk.start_sample * 1000 / 16000)
                duration_ms = round(chunk.end_sample * 1000 / 16000) - offset_ms
                raw_words = self._words(result, duration_ms)
                words = fit_word_timings(raw_words, duration_ms, tail_ms=self.config.word_tail_ms, offset_ms=offset_ms)
                entry = {**dataclasses.asdict(chunk), "offset_ms": offset_ms, "duration_samples": len(piece),
                         "tdt": result, "raw_local_words": raw_words, "words": words,
                         "inference_seconds": time.perf_counter() - chunk_started}
                self.report["chunks"].append(entry)
                if self.config.report_path:
                    chunk_dir = Path(self.config.report_path).with_suffix(".chunks")
                    chunk_dir.mkdir(parents=True, exist_ok=True)
                    (chunk_dir / f"{i:04d}.json").write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
                word_segments = [ASRDataSeg(w["text"], w["start_ms"], w["end_ms"], raw_text=w["text"]) for w in words]
                if self.need_word_time_stamp:
                    segments.extend(word_segments)
                elif result["text"].strip() and words:
                    segments.append(ASRDataSeg(result["text"], words[0]["start_ms"], words[-1]["end_ms"], words=word_segments))
                callback(40 + round(55 * (i + 1) / max(1, len(chunks))), f"Parakeet chunk {i+1}/{len(chunks)}")
            self.report["timings"]["asr_inference_seconds"] = time.perf_counter() - before
            self._profiles(model)
            self.report.update({"status": "completed", "segment_count": len(segments),
                                "input_samples_processed": sum(c.end_sample - c.start_sample for c in chunks),
                                "word_ends_are_derived": True, "human_quality_verified": False})
            callback(100, "Parakeet transcription complete")
            return ASRData(segments)
        except BaseException as exc:
            primary_error = exc
            self.report.update({"status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
            raise
        finally:
            self.report["timings"]["total_seconds"] = time.perf_counter() - started
            try:
                self._save_report()
            except Exception as report_error:
                self.report["report_write_error"] = {"error_type": type(report_error).__name__, "error": str(report_error)}
                if primary_error is None:
                    raise
                primary_error.__dict__["parakeet_report_write_error"] = report_error
                message = f"Parakeet report write failed: {type(report_error).__name__}: {report_error}"
                if hasattr(primary_error, "add_note"):
                    primary_error.add_note(message)
                try:
                    print(message, file=sys.stderr)
                except (OSError, ValueError):
                    pass  # A broken stderr must not replace the primary inference failure.
            finally:
                if model is not None:
                    del model
                if self._original_path is None:
                    os.environ.pop("PATH", None)
                else:
                    os.environ["PATH"] = self._original_path
                for handle in self._dll_handles:
                    handle.close()
