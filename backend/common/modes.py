"""Shared encoder mode contract."""

VALID_MODES = ("ultra_light", "balanced")
DEFAULT_MODE = "ultra_light"


def normalize_mode(value: str | None, default: str = DEFAULT_MODE) -> str:
    """Return a validated mode or raise instead of silently falling back."""
    mode = (value or default).strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid mode {value!r}. Expected one of: {list(VALID_MODES)}")
    return mode


def get_mode_config(config, mode: str) -> dict:
    """Return the complete model configuration for a validated mode."""
    normalized = normalize_mode(mode)
    mode_config = config.models.get(normalized)
    if not mode_config:
        raise ValueError(f"Missing models.{normalized} configuration")
    return mode_config


def mode_topic(base_topic: str, mode: str) -> str:
    """Build a Kafka topic that isolates consumer groups by encoder mode."""
    return f"{base_topic}-{normalize_mode(mode).replace('_', '-')}"
