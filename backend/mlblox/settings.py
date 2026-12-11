"""Settings read from environment variables, which `make` loads from the .env file at the repository root."""

import os


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} should be a whole number, not {raw!r}.") from exc


def _origins() -> list[str]:
    raw = os.environ.get("MLBLOX_CORS_ORIGINS", "").strip()
    if raw:
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    port = _int("FRONTEND_PORT", 5173)
    return [f"http://localhost:{port}", f"http://127.0.0.1:{port}"]


CORS_ORIGINS = _origins()
LOG_LEVEL = os.environ.get("MLBLOX_LOG_LEVEL", "").strip().upper() or "INFO"
MAX_UPLOAD_MB = _int("MLBLOX_MAX_UPLOAD_MB", 50)
MAX_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_ROWS = _int("MLBLOX_MAX_ROWS", 100_000)
RUNS_KEPT = max(1, _int("MLBLOX_RUNS_KEPT", 8))
PARALLEL_ROWS = _int("MLBLOX_PARALLEL_ROWS", 8000)
SVM_MAX_ROWS = _int("MLBLOX_SVM_MAX_ROWS", 5000)
