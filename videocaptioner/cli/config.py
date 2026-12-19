"""CLI configuration management.

Config priority (highest to lowest):
  1. Command-line arguments
  2. Environment variables (VIDEOCAPTIONER_*)
  3. User config file (~/.config/videocaptioner/config.toml)
  4. Built-in defaults
"""

import os
import sys
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

from platformdirs import user_config_dir

from videocaptioner.core.entities import ParakeetConfig

if sys.version_info >= (3, 11):
    import tomllib
else:
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib  # type: ignore[no-redef]

APP_NAME = "videocaptioner"

# Default config directory
CONFIG_DIR = Path(user_config_dir(APP_NAME))
CONFIG_FILE = CONFIG_DIR / "config.toml"

# Environment variable mappings: env var name → config dotted key
# Supports both OpenAI standard names and VIDEOCAPTIONER_ prefixed names
ENV_MAP: Dict[str, str] = {
    "VIDEOCAPTIONER_PARAKEET_MODEL_DIR": "transcribe.parakeet.model_dir",
    "VIDEOCAPTIONER_PARAKEET_DEVICE": "transcribe.parakeet.device",
    "VIDEOCAPTIONER_PARAKEET_CUDA_LIB_DIR": "transcribe.parakeet.cuda_lib_dir",
    "VIDEOCAPTIONER_PARAKEET_VAD_MODEL_PATH": "transcribe.parakeet.vad_model_path",
    "VIDEOCAPTIONER_PARAKEET_VAD_ENABLED": "transcribe.parakeet.vad_enabled",
    "VIDEOCAPTIONER_PARAKEET_VAD_THRESHOLD": "transcribe.parakeet.vad_threshold",
    "VIDEOCAPTIONER_PARAKEET_MAX_CHUNK_SECONDS": "transcribe.parakeet.max_chunk_seconds",
    "VIDEOCAPTIONER_PARAKEET_REPORT_PATH": "transcribe.parakeet.report_path",
    "VIDEOCAPTIONER_PRODUCTION_MODE": "production.mode",
    "VIDEOCAPTIONER_AUDIO_MIX_PRESET": "dubbing.audio_mix_preset",
    # OpenAI standard (most tools recognize these)
    "OPENAI_API_KEY": "llm.api_key",
    "OPENAI_BASE_URL": "llm.api_base",
    "OPENAI_MODEL": "llm.model",
    # VIDEOCAPTIONER_ prefixed (take precedence over standard)
    "VIDEOCAPTIONER_LLM_API_KEY": "llm.api_key",
    "VIDEOCAPTIONER_LLM_API_BASE": "llm.api_base",
    "VIDEOCAPTIONER_LLM_MODEL": "llm.model",
    "VIDEOCAPTIONER_LLM_TIMEOUT": "llm.timeout",
    "VIDEOCAPTIONER_WHISPER_API_KEY": "whisper_api.api_key",
    "VIDEOCAPTIONER_WHISPER_API_BASE": "whisper_api.api_base",
    "VIDEOCAPTIONER_DEEPLX_ENDPOINT": "translate.deeplx_endpoint",
    "VIDEOCAPTIONER_TARGET_LANG": "translate.target_language",
    "VIDEOCAPTIONER_GLOSSARY_FILE": "translate.glossary_file",
    "VIDEOCAPTIONER_DUBBING_PROVIDER": "dubbing.provider",
    "VIDEOCAPTIONER_DUB_PRESET": "dubbing.preset",
    "VIDEOCAPTIONER_TTS_API_KEY": "dubbing.api_key",
    "VIDEOCAPTIONER_TTS_API_BASE": "dubbing.api_base",
    "VIDEOCAPTIONER_TTS_MODEL": "dubbing.model",
    "VIDEOCAPTIONER_TTS_VOICE": "dubbing.voice",
    "VIDEOCAPTIONER_TTS_STYLE_PROMPT": "dubbing.style_prompt",
    "VIDEOCAPTIONER_TTS_WORKERS": "dubbing.tts_workers",
    "VIDEOCAPTIONER_TTS_USE_CACHE": "dubbing.use_cache",
    "VIDEOCAPTIONER_TTS_FIT_MODE": "dubbing.fit_mode",
    "VIDEOCAPTIONER_DUB_TIMING": "dubbing.timing",
    "VIDEOCAPTIONER_DUB_AUDIO_MODE": "dubbing.audio_mode",
    "VIDEOCAPTIONER_TTS_MAX_SPEED": "dubbing.max_speed",
    "VIDEOCAPTIONER_TTS_REWRITE_TOO_LONG": "dubbing.rewrite_too_long",
    "VIDEOCAPTIONER_TTS_MIX_ORIGINAL_AUDIO": "dubbing.mix_original_audio",
    "VIDEOCAPTIONER_BILI_COOKIE_FILE": "publish.bilibili.cookie_file",
    "VIDEOCAPTIONER_BILIUP_BIN": "publish.bilibili.executable",
    "VIDEOCAPTIONER_BILI_PROXY": "publish.bilibili.proxy",
    "VIDEOCAPTIONER_BILI_TID": "publish.bilibili.default_tid",
    "VIDEOCAPTIONER_BILI_LINE": "publish.bilibili.line",
    "VIDEOCAPTIONER_BILI_LIMIT": "publish.bilibili.limit",
}

DEFAULTS: Dict[str, Any] = {
    "production": {"mode": "", "dub": False},
    "llm": {
        "api_key": "",
        "api_base": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "timeout": 90.0,
    },
    "whisper_api": {
        "api_key": "",
        "api_base": "https://api.openai.com/v1",
        "model": "whisper-1",
        "prompt": "",
    },
    "transcribe": {
        "asr": "bijian",
        "language": "auto",
        "parakeet": asdict(ParakeetConfig()),
        "faster_whisper": {
            "model": "large-v3",
            "device": "auto",
            "vad_filter": True,
            "vad_method": "silero-v4-fw",
            "vad_threshold": 0.5,
            "voice_extraction": False,
            "prompt": "",
        },
        "whisper_cpp": {
            "model": "large-v2",
        },
    },
    "subtitle": {
        "optimize": True,
        "translate": False,
        "split": True,
        "sentence_first": False,
        "display_split": False,
        "display_max_cjk": 24,
        "max_sentence_words_english": 28,
        "max_sentence_chars_cjk": 42,
        "max_sentence_duration_ms": 10000,
        "max_word_count_cjk": 26,
        "max_word_count_english": 20,
        "thread_num": 4,
        "batch_size": 20,
    },
    "translate": {
        "service": "bing",
        "target_language": "zh-Hans",
        "reflect": False,
        "deeplx_endpoint": "",
        "auto_glossary": True,
        "glossary_file": "",
        "metadata_file": "",
        "context_file": "",
        "chapter_minutes": 15,
        "echo_anchoring": True,
        "targeted_repair": True,
        "max_repair_ratio": 0.05,
        "pacing_hint": True,
    },
    "synthesize": {
        "subtitle_mode": "soft",
        "quality": "medium",
        "layout": "target-above",
        "render_mode": "ass",
        "style": "default",
    },
    "dubbing": {
        "provider": "edge",
        "preset": "edge-cn-female",
        "api_key": "",
        "api_base": "",
        "model": "edge-tts",
        "voice": "zh-CN-XiaoxiaoNeural",
        "response_format": "mp3",
        "sample_rate": 32000,
        "speed": 1.05,
        "gain": 0,
        "tts_workers": 5,
        "use_cache": True,
        "style_prompt": "",
        "timing": "balanced",
        "audio_mode": "replace",
        "fit_mode": "tempo",
        "max_speed": 1.20,
        "native_rate_resynthesis": True,
        "scheduler": "legacy",
        "global_qp_min_rate": 1.0,
        "global_qp_soft_max_rate": None,
        "global_qp_w_soft_speed": 250.0,
        "global_qp_w_soft_speed_l1": 12.0,
        "global_qp_abs_soft_speed": 1.28,
        "global_qp_abs_hard_speed": 1.40,
        "global_qp_soft_max_cps": 6.8,
        "global_qp_hard_max_cps": 8.0,
        "global_qp_smooth_pause_decay_ms": 1000.0,
        "global_qp_native_deadzone": 0.12,
        "global_qp_w_continuation_gap": 3.5,
        "global_qp_continuation_start_weight": 0.35,
        "global_qp_continuation_gap_pad_ms": 260,
        "pilot_speed_calibration": False,
        "pilot_sample_size": 20,
        "pilot_target_occupancy": 0.88,
        "pilot_min_speed": 0.92,
        "pilot_max_speed": 1.12,
        "pause_aware_grouping": False,
        "pause_vad_model_path": "",
        "pause_silence_break_ms": 380,
        "source_audio_path": "",
        "max_early_borrow_ms": 450,
        "max_lookahead_push_ms": 650,
        "target_padding_ms": 80,
        "rewrite_too_long": False,
        "rewrite_threshold": 1.15,
        "mix_original_audio": False,
        "original_audio_volume": 0.25,
        "dubbed_audio_volume": 1.0,
        "display_max_cjk": 24,
    },
    "publish": {
        "bilibili": {
            "cookie_file": "",
            "executable": "biliup",
            "proxy": "",
            "default_tid": 171,
            "line": "",
            "limit": 3,
        },
    },
    "output": {
        "format": "srt",
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge override into base recursively. Override values take precedence."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _set_nested(d: dict, dotted_key: str, value: Any) -> None:
    """Set a value in a nested dict using dotted key notation (e.g. 'llm.api_key')."""
    keys = dotted_key.split(".")
    for key in keys[:-1]:
        d = d.setdefault(key, {})
    d[keys[-1]] = value


_MISSING = object()


def _get_nested(d: dict, dotted_key: str, default: Any = None) -> Any:
    """Get a value from a nested dict using dotted key notation."""
    keys = dotted_key.split(".")
    for key in keys:
        if not isinstance(d, dict) or key not in d:
            return default
        d = d[key]
    return d


def has_key(config: dict, key: str) -> bool:
    """Return whether a dotted key exists, even when its value is None."""
    return _get_nested(config, key, _MISSING) is not _MISSING


def load_config_file(path: Optional[Path] = None) -> dict:
    """Load and parse a TOML config file. Returns empty dict if file doesn't exist."""
    path = path or CONFIG_FILE
    if not path.exists():
        return {}
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except Exception as e:
        import sys
        print(f"! Warning: Failed to parse config file {path}: {e}", file=sys.stderr)
        print("  Run 'videocaptioner config init' to recreate it.", file=sys.stderr)
        return {}


def load_env_overrides() -> dict:
    """Read environment variables and map them to config keys.

    Supports both OpenAI standard names (OPENAI_API_KEY) and
    VIDEOCAPTIONER_ prefixed names. Prefixed names take precedence.
    """
    overrides: Dict[str, Any] = {}
    for env_var, dotted_key in ENV_MAP.items():
        value = os.environ.get(env_var)
        if value is not None:
            try:
                parsed_value = _parse_value(value, dotted_key)
            except ValueError as exc:
                print(f"! Warning: Invalid environment value {env_var}: {exc}", file=sys.stderr)
                continue
            _set_nested(overrides, dotted_key, parsed_value)
    return overrides


def build_config(
    cli_overrides: Optional[dict] = None,
    config_path: Optional[Path] = None,
) -> dict:
    """Build final config by merging all sources (priority: cli > env > file > defaults)."""
    config = deepcopy(DEFAULTS)
    # Layer 1: config file
    file_config = load_config_file(config_path)
    config = merge_production_layer(config, file_config)
    # Layer 2: environment variables
    env_config = load_env_overrides()
    config = merge_production_layer(config, env_config)
    # Layer 3: CLI argument overrides
    if cli_overrides:
        config = merge_production_layer(config, cli_overrides)
    return config


def merge_production_layer(config: dict, layer: dict) -> dict:
    """Recipes supply defaults at their layer; explicit fields in that layer win."""
    name = get(layer, "production.mode", "")
    if name:
        from videocaptioner.core.production.modes import get_production_mode
        config = _deep_merge(config, get_production_mode(name).config_defaults())
    dubbing = layer.get("dubbing", {})
    preset = dubbing.get("audio_mix_preset")
    if name or preset:
        # Selecting a new recipe resets inherited explicit gains. Assign the
        # empty mapping directly: recursive merging would retain its old keys.
        config = {**config, "dubbing": {**config.get("dubbing", {}), "audio_mix_gains": {}}}
    if preset and "audio_mode" not in dubbing:
        from videocaptioner.core.dubbing.models import get_audio_mix_preset
        keep_original = get_audio_mix_preset(preset).orig_weight > 0
        config = _deep_merge(config, {"dubbing": {
            "audio_mode": "duck" if keep_original else "replace",
            "mix_original_audio": keep_original,
        }})
    if "audio_mode" in dubbing and "mix_original_audio" not in dubbing:
        config = _deep_merge(config, {"dubbing": {
            "mix_original_audio": dubbing["audio_mode"] in {"duck", "mix"},
        }})
    # Built-in legacy volume defaults are not explicit preset gain overrides.
    gains = {}
    for field, weight in (("original_audio_volume", "orig_weight"), ("dubbed_audio_volume", "dub_weight")):
        if field in dubbing:
            gains[weight] = dubbing[field]
    if gains:
        config = _deep_merge(config, {"dubbing": {"audio_mix_gains": gains}})
    return _deep_merge(config, layer)


def get(config: dict, key: str, default: Any = None) -> Any:
    """Convenience accessor for dotted keys."""
    return _get_nested(config, key, default)


def ensure_config_dir() -> Path:
    """Ensure the config directory exists and return its path."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    return CONFIG_DIR


def _parse_value(raw: str, key: str) -> Any:
    """Parse a string value into the correct Python type based on DEFAULTS."""
    # Infer type from defaults
    default_val = _get_nested(DEFAULTS, key)
    if isinstance(default_val, bool):
        if raw.lower() in ("true", "1", "yes"):
            return True
        if raw.lower() in ("false", "0", "no"):
            return False
        raise ValueError(f"Expected boolean for '{key}', got '{raw}' (use true/false)")
    if isinstance(default_val, int):
        try:
            return int(raw)
        except ValueError:
            raise ValueError(f"Expected integer for '{key}', got '{raw}'")
    if isinstance(default_val, float):
        try:
            return float(raw)
        except ValueError:
            raise ValueError(f"Expected number for '{key}', got '{raw}'")
    if default_val is None and has_key(DEFAULTS, key):
        # Nullable defaults carry no type; accept TOML scalar literals
        # (numbers/booleans) and fall back to plain strings.
        try:
            return tomllib.loads(f"value = {raw}")["value"]
        except tomllib.TOMLDecodeError:
            return raw
    return raw


def save_config_value(key: str, value: str, config_path: Optional[Path] = None) -> None:
    """Set a single value in the config file. Creates the file if it doesn't exist."""
    path = config_path or CONFIG_FILE
    ensure_config_dir()

    existing = load_config_file(path)
    _set_nested(existing, key, _parse_value(value, key))

    with open(path, "w", encoding="utf-8") as f:
        _write_toml(f, existing)
    # Restrict permissions — config may contain API keys
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _write_toml(f, data: dict, parent_key: str = "") -> None:
    """Write a dict as valid TOML, handling arbitrary nesting depth."""
    # Write scalar values at this level first
    for key, value in data.items():
        if not isinstance(value, dict):
            f.write(f"{key} = {_toml_value(value)}\n")

    # Write sub-tables recursively
    for key, value in data.items():
        if isinstance(value, dict):
            full_key = f"{parent_key}.{key}" if parent_key else key
            f.write(f"\n[{full_key}]\n")
            _write_toml(f, value, full_key)


def _toml_value(value: Any) -> str:
    """Convert a Python value to TOML representation."""
    if value is None:
        return '""'
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        escaped = (value
            .replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\n", "\\n")
            .replace("\r", "\\r")
            .replace("\t", "\\t"))
        return f'"{escaped}"'
    return f'"{value!s}"'


def _redact_url_userinfo(value: str, *, key: str = "") -> str:
    """Mask embedded URL userinfo (user:pass@host) for display without mutating config."""
    if "@" not in value:
        return value
    if "://" in value:
        from urllib.parse import urlsplit, urlunsplit

        try:
            parts = urlsplit(value)
        except ValueError:
            parts = None
        if parts is not None and parts.scheme and parts.netloc and "@" in parts.netloc:
            _, hostport = parts.netloc.rsplit("@", 1)
            return urlunsplit((parts.scheme, f"[REDACTED]@{hostport}", parts.path, parts.query, parts.fragment))
        scheme, rest = value.split("://", 1)
        authority, sep, suffix = rest.partition("/")
        if "@" in authority:
            _, hostport = authority.rsplit("@", 1)
            return f"{scheme}://[REDACTED]@{hostport}{sep}{suffix}"
    if "proxy" in key.lower():
        _, hostport = value.rsplit("@", 1)
        return f"[REDACTED]@{hostport}"
    return value


def format_config(config: dict, indent: int = 0) -> str:
    """Format config dict for display."""
    lines = []
    prefix = "  " * indent
    for key, value in config.items():
        if isinstance(value, dict):
            lines.append(f"{prefix}{key}:")
            lines.append(format_config(value, indent + 1))
        elif isinstance(value, str) and any(k in key for k in ("key", "token", "cookie")) and value:
            # Mask sensitive values (and external cookie paths)
            if "cookie" in key:
                masked = "[REDACTED]"
            else:
                masked = f"{value[:4]}...{value[-4:]}" if len(value) > 8 else "****"
            lines.append(f"{prefix}{key} = {masked}")
        elif isinstance(value, str) and value:
            lines.append(f"{prefix}{key} = {_redact_url_userinfo(value, key=key)}")
        else:
            lines.append(f"{prefix}{key} = {value}")
    return "\n".join(lines)
