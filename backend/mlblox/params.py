"""Read a block's parameters as typed values, and reject a value that is missing or out of range."""

from typing import Any

from mlblox.errors import BlockError


def as_int(params: dict[str, Any], key: str, default: int, low: int, high: int) -> int:
    raw = params.get(key, default)
    if raw is None or raw == "":
        raw = default
    try:
        value = int(float(raw))
    except (TypeError, ValueError) as exc:
        raise BlockError(f"{key} should be a whole number.") from exc
    if value < low or value > high:
        raise BlockError(f"{key} must be between {low} and {high}.")
    return value


def as_float(params: dict[str, Any], key: str, default: float, low: float, high: float) -> float:
    raw = params.get(key, default)
    if raw is None or raw == "":
        raw = default
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise BlockError(f"{key} should be a number.") from exc
    if value < low or value > high:
        raise BlockError(f"{key} must be between {low} and {high}.")
    return value


def as_bool(params: dict[str, Any], key: str, default: bool) -> bool:
    raw = params.get(key, default)
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return default
    if isinstance(raw, str):
        if raw.lower() in {"true", "1", "yes", "on"}:
            return True
        if raw.lower() in {"false", "0", "no", "off"}:
            return False
    return bool(raw)


def as_choice(params: dict[str, Any], key: str, default: str, options: list[str]) -> str:
    raw = params.get(key, default)
    if raw is None or raw == "":
        raw = default
    value = str(raw)
    if value not in options:
        raise BlockError(f"{key} should be one of: {', '.join(options)}.")
    return value


def as_str_list(params: dict[str, Any], key: str) -> list[str]:
    raw = params.get(key, [])
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        return [part.strip() for part in raw.split(",") if part.strip()]
    if isinstance(raw, list):
        return [str(item) for item in raw if str(item).strip()]
    raise BlockError("Features should be a list of names.")
