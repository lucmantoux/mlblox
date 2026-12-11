"""Decide whether a target column can be classified, regressed, or neither, and refuse a task that does not fit."""

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mlblox.errors import BlockError

_CLASS_NAME = re.compile(
    r"(^|_)(class|classes|label|labels|species|diagnosis|category|outcome|gender|sex|type|variety|cultivar)($|_)"
)
_QUANTITY_NAME = re.compile(
    r"(^|_)(price|age|score|rating|count|amount|progression|year|size|length|width|height|weight|temperature|sales|wage|income|cost|duration)($|_)"
)
_ID_NAME = re.compile(r"(^|_)(id|uuid|guid)($|_)")


@dataclass(frozen=True)
class TargetAssessment:
    natural: str
    allow_classification: bool
    allow_regression: bool
    reason: str
    distinct: int

    @property
    def usable(self) -> bool:
        return self.allow_classification or self.allow_regression


def assess_target(name: str, series: pd.Series) -> TargetAssessment:
    """Decide which tasks are legal for this column.

    Classification and regression are not interchangeable. A column of class
    labels cannot be regressed, and a measurement with many different numbers
    cannot be classified. Some coarse scores are allowed to go either way.
    """
    observed = series.dropna()
    if observed.empty:
        return _unusable(name, f"{name} is empty, so it cannot be a target.")

    distinct = int(observed.nunique())
    if distinct == len(observed) and len(observed) > 20 and _named(name, _ID_NAME):
        return _unusable(
            name,
            f"{name} looks like an identifier, with a different value on every row. It cannot be a target.",
            distinct,
        )

    if pd.api.types.is_bool_dtype(series):
        return _labels(name, observed, distinct)
    if pd.api.types.is_datetime64_any_dtype(series):
        if distinct <= 1:
            return _unusable(name, f"{name} never changes, so there is nothing to predict.", distinct)
        return TargetAssessment(
            natural="regression",
            allow_classification=False,
            allow_regression=True,
            reason=f"{name} is a date. It can be predicted as a point in time, not as a class.",
            distinct=distinct,
        )
    if pd.api.types.is_numeric_dtype(series):
        return _numbers(name, observed)
    return _labels(name, observed, distinct)


def resolve_task(requested: str | None, assessment: TargetAssessment) -> str:
    choice = (requested or "auto").strip().lower() or "auto"
    if choice not in {"auto", "classification", "regression"}:
        raise BlockError("Task should be auto, classification, or regression.")
    if not assessment.usable:
        raise BlockError(assessment.reason)
    if choice == "auto":
        return assessment.natural
    if choice == "classification" and not assessment.allow_classification:
        raise BlockError(
            "Classification is refused. "
            + assessment.reason
            + " Set the task to regression, or choose a class feature."
        )
    if choice == "regression" and not assessment.allow_regression:
        raise BlockError(
            "Regression is refused. " + assessment.reason + " Set the task to classification."
        )
    return choice


def decision_note(requested: str | None, task: str, assessment: TargetAssessment) -> str:
    choice = (requested or "auto").strip().lower() or "auto"
    if choice == "auto":
        return f"Chose {task}. {assessment.reason}"
    return f"Using {task}, as set on the block. {assessment.reason}"


def assert_task_fits(task: str, name: str, series: pd.Series) -> TargetAssessment:
    assessment = assess_target(name, series)
    if task == "classification" and not assessment.allow_classification:
        raise BlockError(
            f"This model classifies, but it cannot score {name}. {assessment.reason}"
        )
    if task == "regression" and not assessment.allow_regression:
        raise BlockError(
            f"This model predicts a number, but it cannot score {name}. {assessment.reason}"
        )
    if task == "clustering":
        raise BlockError("Cluster models do not have a target to score as accuracy or error.")
    return assessment


def _labels(name: str, observed: pd.Series, distinct: int) -> TargetAssessment:
    examples = _examples(observed)
    if distinct <= 1:
        shown = examples or "one value"
        return _unusable(name, f"{name} has only one value ({shown}), so there is nothing to predict.", distinct)
    average = float(observed.astype(str).str.len().mean())
    if average > 40 and distinct > 8:
        return _unusable(
            name,
            f"{name} looks like free text, not a class label or a number.",
            distinct,
        )
    if distinct > 30:
        return _unusable(
            name,
            f"{name} has {distinct} different texts. That is too many classes, and it is not a number.",
            distinct,
        )
    return TargetAssessment(
        natural="classification",
        allow_classification=True,
        allow_regression=False,
        reason=f"{name} has {distinct} classes ({examples}), not a quantity.",
        distinct=distinct,
    )


def _numbers(name: str, observed: pd.Series) -> TargetAssessment:
    values = pd.to_numeric(observed, errors="coerce").dropna()
    distinct = int(values.nunique()) if len(values) else 0
    if distinct <= 1:
        shown = _format_number(values.iloc[0]) if len(values) else "empty"
        return _unusable(name, f"{name} never changes ({shown}), so there is nothing to predict.", distinct)

    role = _role(name)
    span = _span(values)
    integer_like = _integer_like(values)
    examples = _examples(values)

    if integer_like and float(values.min()) >= 1900 and float(values.max()) <= 2100 and distinct >= 5:
        return TargetAssessment(
            natural="regression",
            allow_classification=True,
            allow_regression=True,
            reason=f"{name} looks like calendar years ({int(values.min())}–{int(values.max())}).",
            distinct=distinct,
        )

    if integer_like and distinct <= 8:
        if role == "quantity":
            return TargetAssessment(
                natural="regression",
                allow_classification=True,
                allow_regression=True,
                reason=(
                    f"{name} has {distinct} numbers {span}. "
                    "The name looks like a measurement, and the values are coarse enough to be classes too."
                ),
                distinct=distinct,
            )
        return TargetAssessment(
            natural="classification",
            allow_classification=True,
            allow_regression=False,
            reason=(
                f"{name} has {distinct} whole-number values ({examples}). "
                "They behave as class labels, not as a measurement."
            ),
            distinct=distinct,
        )

    if integer_like and distinct <= 20:
        if role == "class":
            return TargetAssessment(
                natural="classification",
                allow_classification=True,
                allow_regression=False,
                reason=f"{name} has {distinct} whole numbers and the feature name looks like a label.",
                distinct=distinct,
            )
        if role == "quantity":
            return TargetAssessment(
                natural="regression",
                allow_classification=True,
                allow_regression=True,
                reason=f"{name} has {distinct} whole numbers {span}. That can be a score or a set of classes.",
                distinct=distinct,
            )
        return TargetAssessment(
            natural="classification",
            allow_classification=True,
            allow_regression=True,
            reason=f"{name} has {distinct} whole numbers {span}. That can be read as classes or as a score.",
            distinct=distinct,
        )

    if distinct <= 8:
        if role == "class":
            return TargetAssessment(
                natural="classification",
                allow_classification=True,
                allow_regression=False,
                reason=f"{name} has {distinct} distinct values and the feature name looks like a label.",
                distinct=distinct,
            )
        if role == "quantity":
            return TargetAssessment(
                natural="regression",
                allow_classification=True,
                allow_regression=True,
                reason=f"{name} has {distinct} numbers {span}.",
                distinct=distinct,
            )
        return TargetAssessment(
            natural="classification",
            allow_classification=True,
            allow_regression=True,
            reason=f"{name} has only {distinct} distinct numbers {span}.",
            distinct=distinct,
        )

    return TargetAssessment(
        natural="regression",
        allow_classification=False,
        allow_regression=True,
        reason=f"{name} has {distinct} different numbers {span}. That is a measurement, not a set of classes.",
        distinct=distinct,
    )


def _unusable(name: str, reason: str, distinct: int = 0) -> TargetAssessment:
    del name
    return TargetAssessment(
        natural="classification",
        allow_classification=False,
        allow_regression=False,
        reason=reason,
        distinct=distinct,
    )


def _role(name: str) -> str:
    if _named(name, _CLASS_NAME):
        return "class"
    if _named(name, _QUANTITY_NAME):
        return "quantity"
    return "plain"


def _named(name: str, pattern: re.Pattern[str]) -> bool:
    token = re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")
    return pattern.search(f"_{token}_") is not None


def _integer_like(values: pd.Series) -> bool:
    array = values.to_numpy(dtype=float)
    return bool(np.allclose(array, np.round(array)))


def _examples(series: pd.Series, limit: int = 3) -> str:
    counts = series.astype(str).value_counts().head(limit)
    return ", ".join(str(value) for value in counts.index)


def _span(values: pd.Series) -> str:
    return f"from {_format_number(values.min())} to {_format_number(values.max())}"


def _format_number(value: object) -> str:
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.4g}"
