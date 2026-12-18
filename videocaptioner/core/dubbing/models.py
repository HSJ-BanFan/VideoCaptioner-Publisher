"""Data models for subtitle dubbing."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

DubbingProvider = Literal["siliconflow", "gemini", "edge"]
FitMode = Literal["none", "tempo"]
SchedulerMode = Literal["legacy", "global_qp"]


@dataclass(frozen=True)
class AudioMixConfig:
    """Linear gains and full-track sidechain settings; no stem separation."""

    orig_weight: float = 0.14
    orig_vocal_cut_db: float = -5.0
    duck_threshold: float = 0.012
    duck_ratio: float = 12.0
    duck_attack_ms: float = 12.0
    duck_release_ms: float = 750.0
    duck_knee: float = 4.0
    dub_weight: float = 1.0
    target_lufs: Optional[float] = -16.0
    limiter_limit: Optional[float] = None


AUDIO_MIX_PRESET_ALIASES = {"discovery": "wilderness", "dub-only": "clean"}
AUDIO_MIX_PRESETS = {
    "wilderness": AudioMixConfig(),
    "balanced": AudioMixConfig(orig_weight=0.22, orig_vocal_cut_db=-2.5,
                               duck_ratio=8.0, duck_release_ms=450.0),
    "subtle": AudioMixConfig(orig_weight=0.08, orig_vocal_cut_db=-7.0,
                             duck_ratio=14.0, duck_release_ms=900.0),
    "clean": AudioMixConfig(orig_weight=0.0, orig_vocal_cut_db=0.0),
    "clean-tech": AudioMixConfig(orig_weight=0.45, dub_weight=1.38, orig_vocal_cut_db=0.0,
                                 duck_threshold=0.015, duck_ratio=8.0, duck_attack_ms=20.0,
                                 duck_release_ms=380.0, target_lufs=None, limiter_limit=0.95),
}


def get_audio_mix_preset(name: str) -> AudioMixConfig:
    try:
        return AUDIO_MIX_PRESETS[AUDIO_MIX_PRESET_ALIASES.get(name, name)]
    except KeyError:
        raise ValueError(f"Unknown audio mix preset: {name}") from None


@dataclass
class SpeakerProfile:
    """Voice settings for one speaker."""

    name: str
    voice: Optional[str] = None
    clone_audio_path: Optional[str] = None
    clone_audio_text: Optional[str] = None
    style_prompt: Optional[str] = None


@dataclass
class DubbingSegment:
    """One timed utterance to synthesize and place on the output timeline."""

    index: int
    start_ms: int
    end_ms: int
    text: str
    speaker: str = "default"
    source_text: str = ""
    voice: Optional[str] = None
    style_prompt: Optional[str] = None
    clone_audio_path: Optional[str] = None
    clone_audio_text: Optional[str] = None
    synthesized_path: str = ""
    fitted_path: str = ""
    synthesized_duration_ms: int = 0
    fitted_duration_ms: int = 0
    dubbed_start_ms: int = 0
    dubbed_end_ms: int = 0
    group_id: int = 0
    boundary_source: str = ""
    rewritten_text: Optional[str] = None
    speed_factor: float = 1.0
    warning: Optional[str] = None
    provenance: Optional[dict[str, Any]] = None

    @property
    def target_duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)

    @property
    def text_for_tts(self) -> str:
        return self.rewritten_text or self.text


@dataclass
class DubbingConfig:
    """Runtime configuration for dubbing."""

    provider: DubbingProvider
    api_key: str
    base_url: str
    model: str
    voice: str = ""
    response_format: Literal["mp3", "opus", "aac", "flac", "wav", "pcm"] = "mp3"
    sample_rate: int = 32000
    speed: float = 1.05
    gain: float = 0
    timeout: int = 90
    use_cache: bool = True
    tts_workers: int = 5
    speaker_profiles: dict[str, SpeakerProfile] = field(default_factory=dict)
    style_prompt: str = ""
    fit_mode: FitMode = "tempo"
    max_speed: float = 1.20  # Hard effective shortening limit, including native rate and atempo.
    target_padding_ms: int = 80
    merge_phrases: bool = True
    trim_silence: bool = True
    min_inter_group_gap_ms: int = 140
    max_group_duration_ms: int = 6200
    max_shift_ms: int = 220
    rewrite_too_long: bool = False
    rewrite_threshold: float = 1.15
    llm_api_key: str = ""
    llm_api_base: str = ""
    llm_model: str = ""
    mix_original_audio: bool = False
    original_audio_volume: float = 0.25
    dubbed_audio_volume: float = 1.0
    display_max_cjk: int = 24
    display_soft_tolerance: int = 2
    max_early_borrow_ms: int = 450
    max_lookahead_push_ms: int = 650
    native_rate_resynthesis: bool = True
    native_rate_min_speed: float = 1.15
    native_rate_max_speed: float = 1.40
    scheduler: SchedulerMode = "legacy"
    global_qp_min_rate: float = 1.0
    global_qp_soft_max_rate: Optional[float] = None
    global_qp_w_soft_speed: float = 250.0
    global_qp_w_soft_speed_l1: float = 12.0
    global_qp_abs_soft_speed: Optional[float] = 1.28
    global_qp_abs_hard_speed: Optional[float] = 1.40
    global_qp_soft_max_cps: Optional[float] = 6.8
    global_qp_hard_max_cps: Optional[float] = 8.0
    global_qp_smooth_pause_decay_ms: float = 1000.0
    global_qp_native_deadzone: float = 0.12
    global_qp_w_continuation_gap: float = 3.5
    global_qp_continuation_start_weight: float = 0.35
    global_qp_continuation_gap_pad_ms: int = 260
    pilot_speed_calibration: bool = False
    pilot_sample_size: int = 20
    pilot_target_occupancy: float = 0.88
    pilot_min_speed: float = 0.92
    pilot_max_speed: float = 1.12
    pause_aware_grouping: bool = False
    pause_vad_model_path: str = ""
    pause_silence_break_ms: int = 380
    source_audio_path: str = ""
    audio_mode: str = "replace"
    audio_mix_preset: Optional[str] = None
    audio_mix_original_volume: Optional[float] = None
    audio_mix_dubbed_volume: Optional[float] = None


@dataclass
class DubbingResult:
    """Outputs and per-segment metadata from a dubbing run."""

    audio_path: Path
    video_path: Optional[Path]
    segments: list[DubbingSegment]
    duration_ms: int
    warnings: list[str] = field(default_factory=list)
    subtitle_path: Optional[Path] = None
