"""Turn a table into JSON-safe cells, a short preview, and the column list shown on a block."""

import math
from typing import Any

import numpy as np
import pandas as pd


def clean_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return round(number, 4)


def json_cell(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return clean_float(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, str):
        return value
    return str(value)


_COLOR_NAMES = {"species", "cultivar", "diagnosis", "class", "label", "target", "category", "outcome"}
_PLOT_CAP = 400


def plot_frame(frame: pd.DataFrame) -> dict[str, Any]:
    """Points for the data block chart: every numeric feature, plus one class column to color by."""
    numeric = [
        str(name)
        for name in frame.columns
        if not pd.api.types.is_bool_dtype(frame[name]) and pd.api.types.is_numeric_dtype(frame[name])
    ]
    color = _color_column(frame, set(numeric))
    fields = [*numeric, *([color] if color else [])]
    if not fields:
        return {"numeric": [], "color": None, "rows": [], "row_count": int(len(frame)), "sampled": False}
    view = frame.loc[:, fields]
    if numeric:
        view = view.dropna(subset=numeric, how="all")
    sampled = False
    if len(view) > _PLOT_CAP:
        view = view.sample(_PLOT_CAP, random_state=0)
        sampled = True
    rows = [[json_cell(row[column]) for column in fields] for _, row in view.iterrows()]
    return {
        "numeric": numeric,
        "color": color,
        "rows": rows,
        "row_count": int(len(frame)),
        "sampled": sampled,
    }


def _color_column(frame: pd.DataFrame, numeric: set[str]) -> str | None:
    candidates: list[str] = []
    for name in frame.columns:
        label = str(name)
        if label in numeric or pd.api.types.is_datetime64_any_dtype(frame[name]):
            continue
        unique = int(frame[name].nunique(dropna=True))
        if 2 <= unique <= 12:
            candidates.append(label)
    if not candidates:
        return None
    for name in candidates:
        if name.casefold() in _COLOR_NAMES:
            return name
    return candidates[-1]


def table_preview(frame: pd.DataFrame, rows: int = 12) -> dict[str, Any]:
    view = frame.head(rows)
    columns = [str(column) for column in frame.columns]
    records: list[list[Any]] = []
    for _, row in view.iterrows():
        records.append([json_cell(row[column]) for column in frame.columns])
    return {
        "columns": columns,
        "rows": records,
        "row_count": int(len(frame)),
        "column_count": int(len(columns)),
    }


def quick_schema(frame: pd.DataFrame) -> list[dict[str, object]]:
    columns: list[dict[str, object]] = []
    for name in frame.columns:
        series = frame[name]
        if pd.api.types.is_bool_dtype(series):
            kind = "boolean"
        elif pd.api.types.is_datetime64_any_dtype(series):
            kind = "datetime"
        elif pd.api.types.is_numeric_dtype(series):
            kind = "numeric"
        else:
            kind = "categorical"
        columns.append(
            {
                "name": str(name),
                "kind": kind,
                "unique": int(series.nunique(dropna=True)),
            }
        )
    return columns
