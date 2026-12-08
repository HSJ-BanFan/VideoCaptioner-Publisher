"""Opt-in production defaults. Explicit settings in the same config layer win."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ProductionMode:
    name: str
    dub: bool
    layout: str = "target-above"
    style: str = "bilingual-clean"
    subtitle_mode: str = "hard"
    audio_mode: str = "replace"
    audio_mix_preset: str = "clean"

    def config_defaults(self) -> dict:
        return {
            "production": {"mode": self.name, "dub": self.dub},
            "subtitle": {"translate": True},
            "translate": {"target_language": "zh-Hans"},
            "synthesize": {
                "subtitle_mode": self.subtitle_mode, "layout": self.layout, "style": self.style,
                "render_mode": "ass",
            },
            "dubbing": {"audio_mode": self.audio_mode, "audio_mix_preset": self.audio_mix_preset,
                        "mix_original_audio": self.audio_mode != "replace"},
        }


PRODUCTION_MODES = {
    "subtitle-bilingual": ProductionMode("subtitle-bilingual", False),
    "dub-clean": ProductionMode("dub-clean", True),
    "dub-wilderness": ProductionMode("dub-wilderness", True, layout="target-only",
                                     audio_mode="duck", audio_mix_preset="wilderness"),
    "dub-wilderness-bilingual": ProductionMode("dub-wilderness-bilingual", True,
                                               audio_mode="duck", audio_mix_preset="wilderness"),
}
PRODUCTION_MODE_ALIASES = {
    "voiceover": "dub-wilderness", "discovery": "dub-wilderness",
    "voiceover-bilingual": "dub-wilderness-bilingual",
}


def available_production_modes() -> list[str]:
    return sorted(PRODUCTION_MODES.keys() | PRODUCTION_MODE_ALIASES.keys())


def get_production_mode(name: str) -> ProductionMode:
    canonical = PRODUCTION_MODE_ALIASES.get(name, name)
    try:
        return PRODUCTION_MODES[canonical]
    except KeyError:
        raise ValueError(f"Unknown production mode: {name}") from None
