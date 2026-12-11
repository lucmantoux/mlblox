"""Built-in teaching tables: iris, wine, breast cancer, and diabetes."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine

from mlblox.errors import UserDataError
from mlblox.ingest import prepare_frame

_CACHE: dict[str, pd.DataFrame] = {}

BUILTINS: dict[str, dict[str, Any]] = {
    "iris": {
        "label": "Iris flowers",
        "blurb": "Three species and four measurements. A classification classic.",
        "loader": load_iris,
        "target": "species",
        "named": True,
    },
    "wine": {
        "label": "Wine cultivars",
        "blurb": "Chemical measurements of three wines.",
        "loader": load_wine,
        "target": "cultivar",
        "named": True,
    },
    "breast_cancer": {
        "label": "Breast cancer",
        "blurb": "Cell measurements labeled benign or malignant.",
        "loader": load_breast_cancer,
        "target": "diagnosis",
        "named": True,
    },
    "diabetes": {
        "label": "Diabetes progression",
        "blurb": "Health measurements and a numeric progression score.",
        "loader": load_diabetes,
        "target": "progression",
        "named": False,
    },
}


def builtin_names() -> list[str]:
    return list(BUILTINS)


def load_builtin(name: str) -> pd.DataFrame:
    if name not in _CACHE:
        _CACHE[name] = _build(name)
    return _CACHE[name].copy()


def _build(name: str) -> pd.DataFrame:
    spec = BUILTINS.get(name)
    if spec is None:
        known = ", ".join(BUILTINS)
        raise UserDataError(f"Unknown sample dataset {name}. Choose one of: {known}.")
    bunch = spec["loader"](as_frame=True)
    frame = bunch.data.copy()
    target = str(spec["target"])
    if spec["named"]:
        indexes = np.asarray(bunch.target)
        frame[target] = [str(bunch.target_names[int(index)]) for index in indexes]
    else:
        frame[target] = pd.to_numeric(pd.Series(bunch.target), errors="coerce").to_numpy()
    prepared, _warnings = prepare_frame(frame)
    return prepared
