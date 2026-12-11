"""Keep uploaded tables, databases, and trained models in a local cache, and drop old runs."""

import json
import os
import pickle
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd

from mlblox.errors import UserDataError
from mlblox.settings import RUNS_KEPT

_ID = re.compile(r"[a-f0-9]{16}")


class Store:
    def save_table(
        self,
        filename: str,
        content: bytes,
        frame: pd.DataFrame,
        warnings: list[str],
        sheets: list[str],
        sheet: str | None,
    ) -> str:
        dataset_id = _new_id()
        meta = {
            "id": dataset_id,
            "filename": filename,
            "kind": "table",
            "warnings": warnings,
            "sheets": sheets,
            "sheet": sheet,
            "tables": [],
        }
        self._write_meta(dataset_id, meta)
        frame.to_pickle(self._frame_path(dataset_id))
        self._raw_path(dataset_id).write_bytes(content)
        return dataset_id

    def save_database(self, filename: str, content: bytes, tables: list[str], warnings: list[str]) -> str:
        dataset_id = _new_id()
        meta = {
            "id": dataset_id,
            "filename": filename,
            "kind": "sqlite",
            "warnings": warnings,
            "sheets": [],
            "sheet": None,
            "tables": tables,
        }
        self._write_meta(dataset_id, meta)
        self._database_path(dataset_id).write_bytes(content)
        return dataset_id

    def meta(self, dataset_id: str) -> dict[str, Any]:
        path = self._meta_path(dataset_id)
        if not path.exists():
            raise UserDataError("That file is no longer in the session. Upload it again.")
        loaded = json.loads(path.read_text())
        if not isinstance(loaded, dict):
            raise UserDataError("That file is no longer in the session. Upload it again.")
        return loaded

    def frame(self, dataset_id: str) -> pd.DataFrame:
        path = self._frame_path(dataset_id)
        if not path.exists():
            raise UserDataError("That table is no longer in the session. Upload it again.")
        loaded = pd.read_pickle(path)
        if not isinstance(loaded, pd.DataFrame):
            raise UserDataError("That table is no longer in the session. Upload it again.")
        return loaded

    def raw(self, dataset_id: str) -> bytes:
        path = self._raw_path(dataset_id)
        if not path.exists():
            raise UserDataError("The original file is no longer available. Upload it again.")
        return path.read_bytes()

    def database_path(self, dataset_id: str) -> Path:
        path = self._database_path(dataset_id)
        if not path.exists():
            raise UserDataError("That database is no longer in the session. Upload it again.")
        return path

    def replace_frame(
        self,
        dataset_id: str,
        frame: pd.DataFrame,
        sheet: str,
        warnings: list[str],
    ) -> None:
        meta = self.meta(dataset_id)
        meta["sheet"] = sheet
        meta["warnings"] = warnings
        frame.to_pickle(self._frame_path(dataset_id))
        self._write_meta(dataset_id, meta)

    def save_run(self, models: dict[str, Any]) -> str:
        run_id = _new_id()
        path = self._root() / "runs" / f"{run_id}.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(models, handle, protocol=pickle.HIGHEST_PROTOCOL)
        self._prune_runs()
        return run_id

    def model(self, run_id: str, node_id: str) -> Any:
        path = self._root() / "runs" / f"{_check_id(run_id)}.pkl"
        if not path.exists():
            raise UserDataError("That run expired. Run the graph again.")
        with path.open("rb") as handle:
            models = pickle.load(handle)
        if not isinstance(models, dict) or node_id not in models:
            raise UserDataError("That block has no trained model. Run the graph again.")
        return models[node_id]

    def _root(self) -> Path:
        raw = os.environ.get("MLBLOX_CACHE")
        root = Path(raw) if raw else Path(__file__).resolve().parents[2] / ".cache" / "mlblox"
        (root / "runs").mkdir(parents=True, exist_ok=True)
        return root

    def _write_meta(self, dataset_id: str, meta: dict[str, Any]) -> None:
        self._meta_path(dataset_id).write_text(json.dumps(meta))

    def _meta_path(self, dataset_id: str) -> Path:
        return self._root() / f"{_check_id(dataset_id)}.json"

    def _frame_path(self, dataset_id: str) -> Path:
        return self._root() / f"{_check_id(dataset_id)}.frame.pkl"

    def _raw_path(self, dataset_id: str) -> Path:
        return self._root() / f"{_check_id(dataset_id)}.raw"

    def _database_path(self, dataset_id: str) -> Path:
        return self._root() / f"{_check_id(dataset_id)}.sqlite"

    def _prune_runs(self) -> None:
        folder = self._root() / "runs"
        files = sorted(folder.glob("*.pkl"), key=lambda path: path.stat().st_mtime, reverse=True)
        for old in files[RUNS_KEPT:]:
            old.unlink(missing_ok=True)


def _new_id() -> str:
    return uuid4().hex[:16]


def _check_id(value: str) -> str:
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise UserDataError("That file is no longer in the session. Upload it again.")
    return value
