"""Draw a trained model in two dimensions: class regions, or a regression curve."""

from typing import Any

import numpy as np
import pandas as pd

from mlblox.errors import BlockError, UserDataError
from mlblox.modeling import FittedModel
from mlblox.preview import json_cell

_GRID = 32
_CURVE = 64
_NEAREST = 15


def draw_surface(model: FittedModel, x_name: str, y_name: str) -> dict[str, Any]:
    plane = getattr(model, "plane", None)
    if not isinstance(plane, dict) or not plane.get("columns") or not plane.get("rows"):
        raise UserDataError("Run the graph again to draw this model.")
    columns = [str(column) for column in plane["columns"]]
    rows = list(plane["rows"])
    spans = plane.get("spans") if isinstance(plane.get("spans"), dict) else {}
    numeric = [name for name in model.features if model.feature_kinds.get(name) == "numeric"]
    if model.task == "regression":
        return _curve(model, x_name, numeric, columns, rows, spans)
    return _regions(model, x_name, y_name, numeric, columns, rows, spans)


def _regions(
    model: FittedModel,
    x_name: str,
    y_name: str,
    numeric: list[str],
    columns: list[str],
    rows: list[list[Any]],
    spans: dict[str, Any],
) -> dict[str, Any]:
    if len(numeric) < 2:
        raise BlockError("This model needs two numeric features to draw class regions.")
    _require(x_name, numeric)
    _require(y_name, numeric)
    if x_name == y_name:
        raise BlockError("Choose two different features.")
    x0, x1 = _limits(spans, columns, rows, x_name)
    y0, y1 = _limits(spans, columns, rows, y_name)
    xs = np.linspace(x0, x1, _GRID)
    ys = np.linspace(y1, y0, _GRID)
    grid_x, grid_y = np.meshgrid(xs, ys)
    frame = _grid_frame(model, columns, rows, {x_name: grid_x.ravel(), y_name: grid_y.ravel()})
    predicted = model.predict_frame(frame, None)
    labels: list[str] = [str(label) for label in model.classes] if model.task == "classification" else []
    index = {label: position for position, label in enumerate(labels)}
    cells: list[int] = []
    for value in predicted:
        key = str(json_cell(value))
        if key not in index:
            index[key] = len(labels)
            labels.append(key)
        cells.append(index[key])
    points = _points(columns, rows, x_name, y_name, model.target if model.task == "classification" else None)
    for point in points:
        group = point["group"]
        if group and group not in index:
            index[group] = len(labels)
            labels.append(group)
    held = [name for name in model.features if name not in {x_name, y_name}]
    if model.task == "classification":
        missed = _mark_misses(model, columns, rows, points)
        note = "Color is the predicted class. Dots are training rows, colored by their real class."
        if missed == 0:
            note += " The model gets every one of these rows right."
        elif missed is not None:
            row_word = "row" if missed == 1 else "rows"
            note += f" A dark ring marks the {missed} {row_word} the model gets wrong."
    else:
        note = "Color is the cluster. Dots are the training rows."
    if held:
        note += " The other features take the values of the nearest training rows, so each area shows what the model does with real rows there."
    return {
        "task": model.task,
        "x": x_name,
        "y": y_name,
        "numeric": numeric,
        "classes": labels,
        "width": _GRID,
        "height": _GRID,
        "x_min": x0,
        "x_max": x1,
        "y_min": y0,
        "y_max": y1,
        "cells": cells,
        "curve": [],
        "points": points,
        "note": note,
    }


def _curve(
    model: FittedModel,
    x_name: str,
    numeric: list[str],
    columns: list[str],
    rows: list[list[Any]],
    spans: dict[str, Any],
) -> dict[str, Any]:
    if not numeric:
        raise BlockError("This model has no numeric feature to plot.")
    if not model.target or model.target not in columns:
        raise BlockError("This model has no numeric target to plot.")
    chosen = x_name if x_name in numeric else numeric[0]
    x0, x1 = _limits(spans, columns, rows, chosen)
    xs = np.linspace(x0, x1, _CURVE)
    frame = _grid_frame(model, columns, rows, {chosen: xs})
    predicted = model.predict_frame(frame, None)
    curve: list[list[float]] = []
    curve_y: list[float] = []
    for raw_x, value in zip(xs, predicted, strict=True):
        number = _num(value)
        if number is None:
            continue
        curve.append([round(float(raw_x), 4), round(number, 4)])
        curve_y.append(number)
    if len(curve) < 2:
        raise BlockError("Could not draw a prediction for this feature.")
    points = _points(columns, rows, chosen, model.target, None)
    y_values = curve_y + [point["y"] for point in points]
    y0, y1 = _pad(min(y_values), max(y_values))
    return {
        "task": "regression",
        "x": chosen,
        "y": model.target,
        "numeric": numeric,
        "classes": [],
        "width": 0,
        "height": 0,
        "x_min": x0,
        "x_max": x1,
        "y_min": y0,
        "y_max": y1,
        "cells": [],
        "curve": curve,
        "points": points,
        "note": (
            "The line is the prediction. Dots are the training rows."
            + (
                " The other features take the values of the nearest training rows along this axis."
                if len(model.features) > 1
                else ""
            )
        ),
    }


def _require(name: str, numeric: list[str]) -> None:
    if not name:
        raise BlockError("Choose a numeric feature.")
    if name not in numeric:
        raise BlockError(f"{name} is not a numeric feature of this model.")


def _limits(spans: dict[str, Any], columns: list[str], rows: list[list[Any]], name: str) -> tuple[float, float]:
    stored = spans.get(name)
    if isinstance(stored, list) and len(stored) == 2 and _num(stored[0]) is not None and _num(stored[1]) is not None:
        low = float(stored[0])
        high = float(stored[1])
        return _pad(low, high)
    if name not in columns:
        raise BlockError(f"{name} is not in the training rows.")
    index = columns.index(name)
    values = [number for row in rows if (number := _num(row[index])) is not None]
    if len(values) < 2:
        raise BlockError(f"{name} does not have enough numbers to plot.")
    return _pad(min(values), max(values))


def _pad(low: float, high: float) -> tuple[float, float]:
    if high - low < 1e-9:
        return low - 1, high + 1
    extra = (high - low) * 0.08
    return low - extra, high + extra


def _grid_frame(
    model: FittedModel,
    columns: list[str],
    rows: list[list[Any]],
    overrides: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Grid rows: the plotted features sweep the plane, the others copy the nearest training rows."""
    count = len(next(iter(overrides.values())))
    baseline = _baseline(model, columns, rows)
    table = pd.DataFrame(rows, columns=columns)
    nearest = _nearest_rows(table, overrides)
    data: dict[str, Any] = {}
    for feature in model.features:
        if feature in overrides:
            data[feature] = overrides[feature]
        elif nearest is None or feature not in table.columns:
            data[feature] = [baseline[feature]] * count
        elif model.feature_kinds.get(feature) == "numeric":
            data[feature] = _nearby_median(table[feature], nearest, baseline[feature])
        else:
            data[feature] = _nearby_mode(table[feature], nearest, baseline[feature])
    return pd.DataFrame(data)


def _nearest_rows(table: pd.DataFrame, overrides: dict[str, np.ndarray]) -> np.ndarray | None:
    """For each grid point, the indexes of the closest training rows on the plotted features."""
    names = [name for name in overrides if name in table.columns]
    if not names or len(table) == 0:
        return None
    count = len(overrides[names[0]])
    distance = np.zeros((count, len(table)))
    for name in names:
        values = pd.to_numeric(table[name], errors="coerce").to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if len(finite) < 2:
            return None
        spread = float(finite.std()) or 1.0
        gap = (np.asarray(overrides[name], dtype=float)[:, None] - values[None, :]) / spread
        distance += np.where(np.isfinite(gap), gap**2, np.inf)
    k = min(_NEAREST, len(table))
    return np.argpartition(distance, k - 1, axis=1)[:, :k]


def _nearby_median(series: pd.Series, nearest: np.ndarray, fallback: Any) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)[nearest]
    with np.errstate(all="ignore"):
        present = np.isfinite(values).any(axis=1)
        medians = np.full(len(values), float(fallback))
        medians[present] = np.nanmedian(values[present], axis=1)
    return medians


def _nearby_mode(series: pd.Series, nearest: np.ndarray, fallback: Any) -> list[Any]:
    values = series.to_numpy(dtype=object)
    found: list[Any] = []
    for picks in nearest:
        nearby = pd.Series(values[picks]).dropna()
        found.append(nearby.mode().iloc[0] if not nearby.empty else fallback)
    return found


def _mark_misses(model: FittedModel, columns: list[str], rows: list[list[Any]], points: list[dict[str, Any]]) -> int | None:
    """Flag each plotted training row the model predicts wrongly. Returns how many, or None if it cannot tell."""
    table = pd.DataFrame(rows, columns=columns)
    if not model.target or model.target not in table.columns or len(points) != len(table):
        return None
    if any(feature not in table.columns for feature in model.features):
        return None
    try:
        predicted = model.predict_frame(table.loc[:, model.features], None)
    except Exception:
        return None
    missed = 0
    for point, guess in zip(points, predicted, strict=True):
        wrong = point["group"] is not None and str(json_cell(guess)) != point["group"]
        point["wrong"] = wrong
        missed += int(wrong)
    return missed


def _baseline(model: FittedModel, columns: list[str], rows: list[list[Any]]) -> dict[str, Any]:
    table = pd.DataFrame(rows, columns=columns)
    found: dict[str, Any] = {}
    for feature in model.features:
        if feature not in table.columns:
            found[feature] = 0.0 if model.feature_kinds.get(feature) == "numeric" else ""
            continue
        series = table[feature]
        if model.feature_kinds.get(feature) == "numeric":
            numeric = pd.to_numeric(series, errors="coerce")
            value = numeric.median()
            found[feature] = 0.0 if pd.isna(value) else float(value)
        else:
            present = series.dropna()
            found[feature] = "" if present.empty else present.mode().iloc[0]
    return found


def _points(
    columns: list[str],
    rows: list[list[Any]],
    x_name: str,
    y_name: str,
    group_name: str | None,
) -> list[dict[str, Any]]:
    x_index = columns.index(x_name)
    y_index = columns.index(y_name)
    group_index = columns.index(group_name) if group_name and group_name in columns else None
    points: list[dict[str, Any]] = []
    for row in rows:
        x = _num(row[x_index])
        y = _num(row[y_index])
        if x is None or y is None:
            continue
        group = None
        if group_index is not None and row[group_index] is not None:
            group = str(row[group_index])
        points.append({"x": round(x, 4), "y": round(y, 4), "group": group})
    return points


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number
