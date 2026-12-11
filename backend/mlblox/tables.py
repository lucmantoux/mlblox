"""A table on a wire, either raw or carrying the scale that normalised it."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from mlblox.errors import BlockError


@dataclass(frozen=True)
class ScaleStat:
    feature: str
    mean: float | None
    std: float | None
    multiply: float
    add: float
    center: float


@dataclass(frozen=True)
class ScaleRecipe:
    method: str
    stats: tuple[ScaleStat, ...]

    def stat(self, feature: str) -> ScaleStat | None:
        for item in self.stats:
            if item.feature == feature:
                return item
        return None

    def subset(self, columns: list[str]) -> "ScaleRecipe | None":
        keep = set(columns)
        stats = tuple(item for item in self.stats if item.feature in keep)
        if not stats:
            return None
        return ScaleRecipe(self.method, stats)

    def accepts(self, incoming: "ScaleRecipe") -> bool:
        """True when every column in this recipe was scaled the same way on the incoming table."""
        if self.method != incoming.method:
            return False
        theirs = {item.feature: item for item in incoming.stats}
        for item in self.stats:
            other = theirs.get(item.feature)
            if other is None or not _close(item, other):
                return False
        return True

    def same(self, other: "ScaleRecipe") -> bool:
        return self.accepts(other) and other.accepts(self)

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        output = frame.copy()
        for item in self.stats:
            if item.feature not in output.columns:
                continue
            values = pd.to_numeric(output[item.feature], errors="coerce")
            output[item.feature] = values * item.multiply + item.add
        return output

    def invert(self, frame: pd.DataFrame) -> pd.DataFrame:
        output = frame.copy()
        for item in self.stats:
            if item.feature not in output.columns:
                continue
            values = pd.to_numeric(output[item.feature], errors="coerce")
            if abs(item.multiply) < 1e-12:
                restored = pd.Series(item.center, index=values.index, dtype="float64")
                restored = restored.where(values.notna(), np.nan)
            else:
                restored = (values - item.add) / item.multiply
            output[item.feature] = restored
        return output

    def view(self, rows: int) -> dict[str, Any]:
        return {
            "method": self.method,
            "rows": rows,
            "stats": [{"feature": item.feature, "mean": item.mean, "std": item.std} for item in self.stats],
        }


@dataclass
class Table:
    frame: pd.DataFrame
    scale: ScaleRecipe | None = None

    @property
    def state(self) -> str:
        return "normalised" if self.scale is not None else "raw"


def as_table(value: Any) -> Table:
    if isinstance(value, Table):
        return value
    if isinstance(value, pd.DataFrame):
        return Table(value)
    raise BlockError("Expected a table.")


def _close(left: ScaleStat, right: ScaleStat) -> bool:
    return (
        abs(left.multiply - right.multiply) <= 1e-6
        and abs(left.add - right.add) <= 1e-4
        and abs(left.center - right.center) <= 1e-4
    )
