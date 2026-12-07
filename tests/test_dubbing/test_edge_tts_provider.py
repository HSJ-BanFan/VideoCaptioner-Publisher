from pathlib import Path

import pytest

from videocaptioner.core.speech import (
    EdgeTTSSpeechSynthesizer,
    SpeechProviderConfig,
    SynthesisRequest,
)


class FakeCommunicate:
    calls = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls.append(kwargs)

    async def save(self, audio_fname):
        Path(audio_fname).write_bytes(b"fake-mp3")


class FakeStreamingCommunicate:
    calls = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls.append(kwargs)

    async def stream(self):
        yield {"type": "audio", "data": b"part1-"}
        yield {"type": "WordBoundary", "text": "你好", "offset": 1000000, "duration": 2500000}
        yield {"type": "audio", "data": b"part2"}
        yield {"type": "WordBoundary", "text": "世界", "offset": 3600000, "duration": 3000000}


def test_edge_tts_synthesizer_writes_mp3(tmp_path, monkeypatch):
    monkeypatch.setattr("videocaptioner.core.speech.providers.edge_tts.Communicate", FakeCommunicate)

    config = SpeechProviderConfig(
        provider="edge",
        api_key="",
        model="edge-tts",
        default_voice="zh-CN-XiaoxiaoNeural",
        speed=1.2,
        gain=-10,
    )
    result = EdgeTTSSpeechSynthesizer(config).synthesize(
        SynthesisRequest(text="你好", output_path=str(tmp_path / "line.wav"))
    )

    assert result.output_path.endswith(".mp3")
    assert Path(result.output_path).read_bytes() == b"fake-mp3"
    assert result.voice == "zh-CN-XiaoxiaoNeural"
    assert FakeCommunicate.calls[-1]["rate"] == "+20%"
    assert FakeCommunicate.calls[-1]["volume"] == "-10%"
    assert FakeCommunicate.calls[-1]["boundary"] == "WordBoundary"


def test_edge_tts_synthesizer_captures_word_boundaries_from_stream(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "videocaptioner.core.speech.providers.edge_tts.Communicate", FakeStreamingCommunicate
    )
    config = SpeechProviderConfig(
        provider="edge",
        api_key="",
        model="edge-tts",
        default_voice="zh-CN-YunxiNeural",
    )
    result = EdgeTTSSpeechSynthesizer(config).synthesize(
        SynthesisRequest(text="你好世界", output_path=str(tmp_path / "stream.mp3"))
    )

    assert Path(result.output_path).read_bytes() == b"part1-part2"
    assert len(result.word_boundaries) == 2
    assert result.word_boundaries[0] == {"text": "你好", "offset_ms": 100.0, "duration_ms": 250.0}
    assert result.word_boundaries[1] == {"text": "世界", "offset_ms": 360.0, "duration_ms": 300.0}
    assert result.provider_metadata["boundary_count"] == 2


@pytest.mark.parametrize("request_speed,rate,speed", [(1.25, "+25%", 1.25), (None, "+20%", 1.2)])
def test_edge_request_speed_overrides_default(tmp_path, monkeypatch, request_speed, rate, speed):
    monkeypatch.setattr("videocaptioner.core.speech.providers.edge_tts.Communicate", FakeStreamingCommunicate)
    provider = EdgeTTSSpeechSynthesizer(SpeechProviderConfig(provider="edge", api_key="", model="edge-tts", speed=1.2))
    result = provider.synthesize(SynthesisRequest(text="你好世界", output_path=str(tmp_path / "rate.mp3"), speed=request_speed))
    assert provider.supports_request_speed is True
    assert FakeStreamingCommunicate.calls[-1]["rate"] == rate
    assert result.provider_metadata["speed"] == speed
    assert result.provider_metadata["rate"] == rate


def test_siliconflow_request_speed_and_capabilities(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from videocaptioner.core.speech.providers import (
        GeminiSpeechSynthesizer,
        SiliconFlowSpeechSynthesizer,
    )

    provider = SiliconFlowSpeechSynthesizer(SpeechProviderConfig(provider="siliconflow", api_key="test", model="test", speed=1.1))
    payloads = []

    def fake_post(payload):
        payloads.append(payload)
        return SimpleNamespace(content=b"audio", headers={})

    monkeypatch.setattr(provider, "_post_speech", fake_post)
    for speed in (1.25, None):
        provider.synthesize(SynthesisRequest(text="hello", output_path=str(tmp_path / "speech.mp3"), speed=speed))
    assert [p["speed"] for p in payloads] == [1.25, 1.1]
    assert provider.supports_request_speed is True
    assert GeminiSpeechSynthesizer.supports_request_speed is False
