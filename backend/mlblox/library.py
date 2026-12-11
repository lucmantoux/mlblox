"""Read tables the user put in the data folder at the repository root."""

import tempfile
from pathlib import Path

import pandas as pd

from mlblox.errors import UserDataError
from mlblox.ingest import Loaded, ingest_file, run_select

_ALLOWED = {".csv", ".tsv", ".txt", ".json", ".jsonl", ".xlsx", ".xls", ".sqlite", ".db", ".sqlite3", ".sql"}


def library_root() -> Path:
    return Path(__file__).resolve().parents[2] / "data"


def list_library() -> list[dict[str, object]]:
    root = library_root()
    root.mkdir(exist_ok=True)
    files = []
    for path in sorted(root.iterdir(), key=lambda item: item.name.casefold()):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix.lower() not in _ALLOWED:
            continue
        files.append({"name": path.name, "size": path.stat().st_size})
    return files


def load_library(name: str, sheet: str | None = None, query: str = "") -> tuple[pd.DataFrame, list[str], Loaded]:
    path = _resolve(name)
    loaded = ingest_file(path.name, path.read_bytes(), sheet)
    if loaded.kind == "sqlite":
        if loaded.database is None or loaded.frame is None:
            raise UserDataError(f"Could not read a table from {path.name}.")
        if not query.strip():
            return loaded.frame, list(loaded.warnings), loaded
        with tempfile.TemporaryDirectory() as folder:
            database = Path(folder) / "library.sqlite"
            database.write_bytes(loaded.database)
            result = run_select(database, query)
        return result.frame, result.warnings, loaded
    if loaded.frame is None:
        raise UserDataError(f"Could not read a table from {path.name}.")
    return loaded.frame, list(loaded.warnings), loaded


def _resolve(name: str) -> Path:
    if not name or name != Path(name).name or name.startswith("."):
        raise UserDataError("Choose a file in the data folder.")
    root = library_root().resolve()
    path = (root / name).resolve()
    if path.parent != root or not path.is_file():
        raise UserDataError(f"No file named {name} in the data folder.")
    if path.suffix.lower() not in _ALLOWED:
        raise UserDataError(f"{path.name} is not a table file.")
    return path
