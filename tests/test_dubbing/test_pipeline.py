import json
from pathlib import Path

from pydub import AudioSegment
from pydub.generators import Sine

from videocaptioner.core.dubbing import DubbingConfig, DubbingPipeline
from videocaptioner.core.speech import SynthesisResult


class FakeSynthesizer:
    def __init__(self):
        self.calls = []

    def synthesize(self, request):
        self.calls.append(request.text)
        audio = AudioSegment.silent(duration=350, frame_rate=24000)
        Path(request.output_path).parent.mkdir(parents=True, exist_ok=True)
        audio.export(request.output_path, format="wav")
        return SynthesisResult(
            output_path=request.output_path,
            voice=request.voice or "fake",
            format="wav",
            provider_metadata={},
        )


class PaddedToneSynthesizer:
    """Simulates Edge TTS raw output: 220ms head silence + speech tone + 950ms tail silence + WordBoundary."""

    def __init__(self, speech_ms_per_char: int = 130):
        self.calls = []
        self.speech_ms_per_char = speech_ms_per_char

    def synthesize(self, request):
        self.calls.append(request.text)
        head_ms = 220
        speech_ms = max(200, len(request.text) * self.speech_ms_per_char)
        tail_ms = 950
        tone = Sine(220).to_audio_segment(duration=speech_ms, volume=-16.0).set_frame_rate(24000)
        clip = (
            AudioSegment.silent(duration=head_ms, frame_rate=24000)
            + tone
            + AudioSegment.silent(duration=tail_ms, frame_rate=24000)
        )
        out = Path(request.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        clip.export(out, format="wav")

        # Emit character-level WordBoundary events inside [head_ms, head_ms + speech_ms]
        boundaries = []
        n = max(1, len(request.text))
        step = speech_ms / n
        for idx, ch in enumerate(request.text):
            if ch.strip() and ch not in "，。！？":
                boundaries.append(
                    {
                        "text": ch,
                        "offset_ms": round(head_ms + idx * step, 2),
                        "duration_ms": round(step, 2),
                    }
                )
        return SynthesisResult(
            output_path=str(out),
            voice=request.voice or "zh-CN-YunxiNeural",
            format="wav",
            provider_metadata={},
            word_boundaries=boundaries,
        )


def test_dubbing_pipeline_creates_timeline_audio(tmp_path, monkeypatch):
    srt = tmp_path / "input.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n[Alice] Hello\n\n"
        "2\n00:00:01,200 --> 00:00:02,000\nBob: Hi\n",
        encoding="utf-8",
    )
    output = tmp_path / "dub.wav"

    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: FakeSynthesizer(),
    )

    config = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="gemini-3.1-flash-tts-preview",
        voice="Kore",
    )
    result = DubbingPipeline(config).run(str(srt), str(output), work_dir=str(tmp_path / "parts"))

    assert output.exists()
    assert result.duration_ms == 2000
    assert len(result.segments) == 2
    assert result.segments[0].speaker == "Alice"
    assert result.segments[1].speaker == "Bob"
    assert result.subtitle_path is not None and result.subtitle_path.exists()
    assert output.with_suffix(".dubbing.json").exists()


def test_dubbing_pipeline_uses_configured_workers(tmp_path, monkeypatch):
    srt = tmp_path / "input.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nOne.\n\n"
        "2\n00:00:01,000 --> 00:00:02,000\nTwo.\n\n"
        "3\n00:00:02,000 --> 00:00:03,000\nThree.\n",
        encoding="utf-8",
    )
    output = tmp_path / "dub.wav"
    seen_workers = []

    class CapturingExecutor:
        def __init__(self, max_workers):
            seen_workers.append(max_workers)
            from concurrent.futures import ThreadPoolExecutor

            self._executor = ThreadPoolExecutor(max_workers=max_workers)

        def __enter__(self):
            return self._executor.__enter__()

        def __exit__(self, exc_type, exc, tb):
            return self._executor.__exit__(exc_type, exc, tb)

    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: FakeSynthesizer(),
    )
    monkeypatch.setattr("videocaptioner.core.dubbing.pipeline.ThreadPoolExecutor", CapturingExecutor)

    config = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="gemini-3.1-flash-tts-preview",
        voice="Kore",
        tts_workers=2,
    )
    DubbingPipeline(config).run(str(srt), str(output), work_dir=str(tmp_path / "parts"))

    assert seen_workers == [2]


def test_no_duration_retry_and_index_independent_raw_cache(tmp_path, monkeypatch):
    """Short window (480ms) with long raw audio must synthesize ONCE (never 3x retry) and reuse cache across index shifts."""
    synth = PaddedToneSynthesizer(speech_ms_per_char=200)
    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: synth,
    )

    srt1 = tmp_path / "short.srt"
    srt1.write_text("1\n00:00:00,000 --> 00:00:00,480\n换句话说。\n", encoding="utf-8")

    cfg = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="test-model",
        voice="Kore",
        max_speed=2.0,
        use_cache=True,
    )
    work = tmp_path / "shared_parts"
    DubbingPipeline(cfg).run(str(srt1), str(tmp_path / "out1.wav"), work_dir=str(work))
    assert len(synth.calls) == 1  # Previously triggered 3 same-text attempts!

    # Prepend a new cue at index 1 so "换句话说。" shifts to index 2 -> must still hit raw cache!
    srt2 = tmp_path / "shifted.srt"
    srt2.write_text(
        "1\n00:00:00,000 --> 00:00:01,500\n新增前导句。\n\n"
        "2\n00:00:01,600 --> 00:00:02,080\n换句话说。\n",
        encoding="utf-8",
    )
    DubbingPipeline(cfg).run(str(srt2), str(tmp_path / "out2.wav"), work_dir=str(work))
    # Only the new first sentence should be synthesized; "换句话说。" is reused from cache!
    assert synth.calls == ["换句话说。", "新增前导句。"]


def test_phrase_grouping_silence_trim_and_word_boundary_subtitle_sync(tmp_path, monkeypatch):
    """Broken intra-sentence fragments merge into 1 phrase group, trim ~1.1s padding, avoid 2x rush, and map WordBoundary subtitles."""
    synth = PaddedToneSynthesizer(speech_ms_per_char=120)
    monkeypatch.setattr(
        "videocaptioner.core.dubbing.pipeline.create_speech_synthesizer",
        lambda _config: synth,
    )

    bilingual_json = tmp_path / "cues.json"
    bilingual_json.write_text(
        json.dumps(
            {
                "1": {
                    "start_time": 0,
                    "end_time": 1200,
                    "original_subtitle": "You get the most out of it",
                    "translated_subtitle": "想发挥它最大价值",
                },
                "2": {
                    "start_time": 1200,
                    "end_time": 3900,
                    "original_subtitle": "when you treat it like someone you would delegate to",
                    "translated_subtitle": "就把它当成团队里",
                },
                "3": {
                    "start_time": 3900,
                    "end_time": 4650,
                    "original_subtitle": "in your team.",
                    "translated_subtitle": "能分派任务的队友",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    cfg = DubbingConfig(
        provider="gemini",
        api_key="test",
        base_url="",
        model="test-model",
        voice="Kore",
        max_speed=2.0,
    )
    out_wav = tmp_path / "merged.wav"
    res = DubbingPipeline(cfg).run(str(bilingual_json), str(out_wav), work_dir=str(tmp_path / "parts"))

    # All 3 fragments merged into 1 single TTS request!
    assert len(synth.calls) == 1
    assert "就把它当成团队里能分派任务的队友" in synth.calls[0]
    # Because padding was trimmed and fragments merged across 4.65s, speed_factor stays near 1.0x!
    assert all(seg.speed_factor <= 1.15 for seg in res.segments)
    assert all(seg.boundary_source == "edge_word_boundary" for seg in res.segments)
    # Monotonic non-overlapping synced subtitle timings
    assert res.segments[0].dubbed_start_ms < res.segments[0].dubbed_end_ms <= res.segments[1].dubbed_start_ms
    assert res.segments[1].dubbed_end_ms <= res.segments[2].dubbed_start_ms < res.segments[2].dubbed_end_ms
    assert res.subtitle_path is not None and res.subtitle_path.exists()
