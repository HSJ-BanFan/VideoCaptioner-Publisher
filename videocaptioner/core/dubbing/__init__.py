"""Subtitle dubbing pipeline."""

from typing import TYPE_CHECKING

from .models import DubbingConfig, DubbingResult, DubbingSegment, SpeakerProfile
from .presets import available_dubbing_presets, get_dubbing_preset

if TYPE_CHECKING:
    from .pipeline import DubbingPipeline

__all__ = [
    "DubbingConfig",
    "DubbingPipeline",
    "DubbingResult",
    "DubbingSegment",
    "SpeakerProfile",
    "available_dubbing_presets",
    "get_dubbing_preset",
]


def __getattr__(name: str):
    # Parser imports presets/models without loading speech engines or GUI dependencies.
    if name == "DubbingPipeline":
        from .pipeline import DubbingPipeline
        return DubbingPipeline
    raise AttributeError(name)
