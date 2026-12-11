"""Score a fitted model with the metrics that match its task: classification, regression, or clustering."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)

from mlblox.compat import assert_task_fits
from mlblox.errors import BlockError
from mlblox.modeling import FittedModel, original_labels
from mlblox.preview import clean_float, json_cell
from mlblox.tables import Table, as_table


def remember_training(model: FittedModel, data: Table | pd.DataFrame) -> None:
    """Score the rows the model just trained on and keep that beside the test score."""
    if model.task == "clustering":
        stats = model.cluster_stats
        model.train_metrics = {
            "scores": [
                {"label": "Silhouette", "value": stats.get("silhouette")},
                {"label": "Inertia", "value": stats.get("inertia")},
            ],
            "rows": model.rows,
        }
        return
    view, _notes = _score_table(model, as_table(data))
    model.train_metrics = {"scores": view["scores"], "rows": view["rows"]}


def score_model(model: FittedModel, data: Table | pd.DataFrame | None) -> tuple[dict[str, Any], list[str]]:
    table = None if data is None else as_table(data)
    if model.task == "clustering":
        view, notes = _clustering(model, table)
        return _with_training(view, model), notes
    if table is None:
        train = _stored_training(model)
        if not train:
            raise BlockError("Connect a table that still has the target feature. Use the test rows, not the training rows.")
        view = _view(model.task, train["scores"][0]["label"] if train["scores"] else "Score", [], None, 0)
        view["primary_value"] = None
        return _with_training(view, model), ["Connect the test rows to see the test score."]
    view, extra = _score_table(model, table)
    scored = int(view["rows"])
    train_rows = _stored_training(model).get("rows")
    if train_rows and scored == train_rows:
        notes = [
            f"Test score used {scored} rows, the same number the model trained on. Connect the test split if these are the training rows."
        ]
    else:
        trained = train_rows or model.rows
        notes = [f"Train score is on {trained} rows. Test score is on {scored} rows."]
    notes.extend(extra)
    if model.estimator == "knn":
        notes.append(
            "The training score counts each row as its own neighbor. With distance weights that score is 100%. The test score is the one on held-out rows."
        )
    return _with_training(view, model), notes


def _score_table(model: FittedModel, table: Table) -> tuple[dict[str, Any], list[str]]:
    frame = table.frame
    if not model.target or model.target not in frame.columns:
        name = model.target or "the target"
        raise BlockError(f"The table needs the feature {name} so the predictions can be scored.")
    target = frame[model.target]
    present = target.notna()
    if int(present.sum()) < 2:
        raise BlockError("The table does not have enough rows with a target to score.")
    actual = target.loc[present]
    recipe = getattr(model, "scale", None)
    if recipe is not None and recipe.stat(model.target) is not None and table.scale is not None:
        if model.task == "classification":
            actual = original_labels(actual, model.target, recipe)
        else:
            actual = recipe.invert(frame.loc[present, [model.target]])[model.target]
    assert_task_fits(model.task, model.target, actual)
    predicted = model.predict_frame(frame.loc[present], table.scale)
    notes: list[str] = []
    if recipe is not None and table.scale is None:
        notes.append("The rows were raw, so they were normalised with the training scale before scoring.")
    elif recipe is not None and model.task == "regression" and model.target and recipe.stat(model.target) is not None:
        notes.append("The target had been normalised, so the error is in the original units.")
    if model.task == "classification":
        view, extra = _classification(actual, predicted, model)
    else:
        view, extra = _regression(actual, predicted)
    notes.extend(extra)
    return view, notes


def _stored_training(model: FittedModel) -> dict[str, Any]:
    stored = getattr(model, "train_metrics", None)
    return stored if isinstance(stored, dict) else {}


def _with_training(view: dict[str, Any], model: FittedModel) -> dict[str, Any]:
    stored = _stored_training(model)
    view["train_scores"] = list(stored.get("scores") or [])
    view["train_rows"] = stored.get("rows")
    return view


def _classification(actual: pd.Series, predicted: pd.Series, model: FittedModel) -> tuple[dict[str, Any], list[str]]:
    notes: list[str] = []
    y_true, y_pred = _labels(actual, predicted)
    trained = {str(label) for label in model.classes}
    novel = sorted({str(label) for label in y_true.unique()} - trained)
    if novel:
        notes.append("The test rows include classes the model never saw: " + ", ".join(novel[:5]) + ".")
    scores = [
        ("Accuracy", clean_float(accuracy_score(y_true, y_pred))),
        ("F1", clean_float(f1_score(y_true, y_pred, average="weighted", zero_division=0))),
        ("Precision", clean_float(precision_score(y_true, y_pred, average="weighted", zero_division=0))),
        ("Recall", clean_float(recall_score(y_true, y_pred, average="weighted", zero_division=0))),
    ]
    labels = sorted({str(label) for label in pd.concat([y_true, y_pred], ignore_index=True)})
    confusion = None
    if 1 < len(labels) <= 12:
        matrix = confusion_matrix(y_true, y_pred, labels=labels).tolist()
        confusion = {"labels": [str(label) for label in labels], "matrix": matrix}
    return _view("classification", "Accuracy", scores, confusion, len(y_true)), notes


def _regression(actual: pd.Series, predicted: pd.Series) -> tuple[dict[str, Any], list[str]]:
    y_true = pd.to_numeric(actual, errors="coerce")
    y_pred = pd.to_numeric(predicted, errors="coerce")
    mask = y_true.notna() & y_pred.notna()
    if int(mask.sum()) < 2:
        raise BlockError("Regression metrics need numeric predictions and a numeric target.")
    truth = y_true.loc[mask]
    guess = y_pred.loc[mask]
    scores = [
        ("R²", clean_float(r2_score(truth, guess))),
        ("MAE", clean_float(mean_absolute_error(truth, guess))),
        ("RMSE", clean_float(np.sqrt(mean_squared_error(truth, guess)))),
    ]
    return _view("regression", "R²", scores, None, int(mask.sum())), []


def _clustering(model: FittedModel, table: Table | None) -> tuple[dict[str, Any], list[str]]:
    notes = ["K-means has no target, so this is not accuracy. Silhouette is 1 when clusters are cleanly separated."]
    if table is None:
        view = _view("clustering", "Silhouette", [], None, 0)
        view["primary_value"] = None
        notes.append("Connect a table to see the test silhouette.")
        return view, notes
    frame = table.frame
    silhouette = model.cluster_stats.get("silhouette")
    try:
        subset = model.prepare_frame(frame, table.scale)
        labels = np.asarray(model.pipeline.predict(subset))
        matrix = np.asarray(model.pipeline[:-1].transform(subset))
        if len(labels) > 2000:
            pick = np.random.default_rng(0).choice(len(labels), 2000, replace=False)
            labels = labels[pick]
            matrix = matrix[pick]
        if len(set(labels.tolist())) > 1:
            silhouette = clean_float(silhouette_score(matrix, labels))
        notes.append("Silhouette was measured on the connected table.")
    except Exception:
        notes.append("Used the silhouette measured during training.")
    return _view("clustering", "Silhouette", [("Silhouette", silhouette)], None, int(len(frame))), notes


def _view(
    task: str,
    primary: str,
    scores: list[tuple[str, float | None]],
    confusion: dict[str, Any] | None,
    rows: int,
) -> dict[str, Any]:
    primary_value = next((value for label, value in scores if label == primary), None)
    return {
        "task": task,
        "primary_label": primary,
        "primary_value": primary_value,
        "scores": [{"label": label, "value": value} for label, value in scores],
        "confusion": confusion,
        "rows": rows,
    }


def _labels(actual: pd.Series, predicted: pd.Series) -> tuple[pd.Series, pd.Series]:
    y_true = pd.Series(actual).reset_index(drop=True)
    y_pred = pd.Series(predicted).reset_index(drop=True).map(lambda value: json_cell(value))
    y_true = y_true.map(lambda value: json_cell(value))
    if _numeric_pair(y_true, y_pred):
        return pd.to_numeric(y_true), pd.to_numeric(y_pred)
    return y_true.astype(str), y_pred.astype(str)


def _numeric_pair(left: pd.Series, right: pd.Series) -> bool:
    left_num = pd.to_numeric(left, errors="coerce")
    right_num = pd.to_numeric(right, errors="coerce")
    return bool(left_num.notna().all() and right_num.notna().all())
