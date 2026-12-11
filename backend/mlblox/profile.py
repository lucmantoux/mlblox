"""Describe a table: column kinds, missing values, a suggested target, and the task that suggestion implies."""

import re
from typing import Any

import pandas as pd

from mlblox.compat import assess_target
from mlblox.preview import clean_float, json_cell

_ID_NAME = re.compile(r"(^id$|_id$|^uuid$|^guid$)", re.IGNORECASE)
_PREFERRED_TARGETS = {
    "target",
    "label",
    "labels",
    "class",
    "classes",
    "y",
    "species",
    "diagnosis",
    "outcome",
    "progression",
    "price",
    "category",
}


def profile_frame(frame: pd.DataFrame) -> dict[str, Any]:
    rows = int(len(frame))
    columns = [_column_profile(str(name), frame[name], rows) for name in frame.columns]
    target = _suggest_target(columns)
    task = "clustering"
    reason = "No target feature stood out. K-means can still group the rows."
    warnings = _warnings(frame, columns)
    if target is not None:
        assessment = assess_target(target, frame[target])
        task = assessment.natural
        reason = assessment.reason
        if not assessment.usable:
            warnings.append(assessment.reason)
    return {
        "rows": rows,
        "column_count": len(columns),
        "columns": columns,
        "suggested_target": target,
        "suggested_task": task,
        "task_reason": reason,
        "warnings": warnings,
    }


def _column_profile(name: str, series: pd.Series, rows: int) -> dict[str, Any]:
    missing = int(series.isna().sum())
    unique = int(series.nunique(dropna=True))
    kind = _kind(name, series, rows, unique)
    samples = _samples(series, kind)
    minimum = maximum = mean = None
    if kind == "numeric":
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().any():
            minimum = clean_float(numeric.min())
            maximum = clean_float(numeric.max())
            mean = clean_float(numeric.mean())
    return {
        "name": name,
        "kind": kind,
        "dtype": str(series.dtype),
        "missing": missing,
        "unique": unique,
        "samples": samples,
        "minimum": minimum,
        "maximum": maximum,
        "mean": mean,
    }


def _kind(name: str, series: pd.Series, rows: int, unique: int) -> str:
    if rows > 20 and unique == rows and _ID_NAME.search(name.strip()):
        return "identifier"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    non_null = series.dropna()
    if non_null.empty:
        return "categorical"
    if rows > 20 and unique == len(non_null) and _ID_NAME.search(name.strip()):
        return "identifier"
    average = float(non_null.astype(str).str.len().mean())
    if average > 48 and unique > 20:
        return "text"
    return "categorical"


def _samples(series: pd.Series, kind: str) -> list[str]:
    if kind in {"categorical", "boolean", "identifier", "text"}:
        counts = series.dropna().astype(str).value_counts().head(3)
        return [_short(value) for value in counts.index]
    values = []
    for value in series.dropna().head(3):
        cell = json_cell(value)
        if cell is not None:
            values.append(_short(cell))
    return values


def _short(value: object) -> str:
    text = str(value)
    if len(text) <= 42:
        return text
    return text[:41] + "…"


def _suggest_target(columns: list[dict[str, Any]]) -> str | None:
    for column in columns:
        if column["name"].casefold() in _PREFERRED_TARGETS and column["kind"] not in {"identifier", "text"}:
            return str(column["name"])
    for column in reversed(columns):
        if column["kind"] not in {"identifier", "text"}:
            return str(column["name"])
    return None


def _warnings(frame: pd.DataFrame, columns: list[dict[str, Any]]) -> list[str]:
    warnings: list[str] = []
    if len(frame) == 0:
        warnings.append("This table has no rows.")
    missing = int(frame.isna().sum().sum())
    if missing:
        warnings.append(f"{missing} empty cells.")
    text = [column["name"] for column in columns if column["kind"] == "text"]
    if text:
        warnings.append("Free-text features are left out of models: " + ", ".join(text) + ".")
    identifiers = [column["name"] for column in columns if column["kind"] == "identifier"]
    if identifiers:
        warnings.append("These features look like identifiers: " + ", ".join(identifiers) + ".")
    return warnings
