"""Checks that every supervised model refuses an illegal task and fits the legal one."""

import numpy as np
import pandas as pd
import pytest

from mlblox.errors import BlockError
from mlblox.modeling import train

MODELS = ["linear", "knn", "tree", "random_forest", "xgboost", "svm", "neural_net"]
TINY = {
    "linear": {},
    "knn": {"n_neighbors": 3},
    "tree": {"max_depth": 3},
    "random_forest": {"n_estimators": 12, "max_depth": 3},
    "xgboost": {"n_estimators": 12, "max_depth": 2},
    "svm": {"kernel": "linear"},
    "neural_net": {"hidden_layers": "6", "max_iter": 60},
}


def class_frame() -> pd.DataFrame:
    generator = np.random.default_rng(0)
    measure = generator.normal(size=48)
    species = np.where(measure > 0, "setosa", "virginica")
    return pd.DataFrame({"measure": measure, "species": species})


def number_frame() -> pd.DataFrame:
    generator = np.random.default_rng(0)
    measure = generator.normal(size=48)
    progression = 3 * measure + generator.normal(scale=0.05, size=48)
    return pd.DataFrame({"measure": measure, "progression": progression})


@pytest.mark.parametrize("kind", MODELS)
def test_each_model_refuses_regression_on_classes(kind: str):
    with pytest.raises(BlockError, match="Regression is refused"):
        train(kind, class_frame(), {"target": "species", "task": "regression", **TINY[kind]})


@pytest.mark.parametrize("kind", MODELS)
def test_each_model_refuses_classification_on_a_measurement(kind: str):
    with pytest.raises(BlockError, match="Classification is refused"):
        train(kind, number_frame(), {"target": "progression", "task": "classification", **TINY[kind]})


@pytest.mark.parametrize("kind", MODELS)
def test_each_model_classifies_when_the_target_is_classes(kind: str):
    result = train(kind, class_frame(), {"target": "species", "task": "auto", **TINY[kind]})
    assert result.model.task == "classification"
    assert "species" not in result.model.features
    assert any("Chose classification" in note for note in result.notes)


@pytest.mark.parametrize("kind", MODELS)
def test_each_model_regresses_when_the_target_is_a_measurement(kind: str):
    result = train(kind, number_frame(), {"target": "progression", "task": "auto", **TINY[kind]})
    assert result.model.task == "regression"
    assert any("Chose regression" in note for note in result.notes)


def test_kmeans_leaves_class_labels_out_of_the_features():
    result = train("kmeans", class_frame(), {"n_clusters": 2, "ignore_label": True})
    assert result.model.task == "clustering"
    assert "species" not in result.model.features
    assert result.frame is not None
    assert "cluster" in result.frame.columns
    assert "species" in result.frame.columns
    assert any("Left species out" in note for note in result.notes)


def test_explicit_legal_task_is_honored():
    result = train("linear", number_frame(), {"target": "progression", "task": "regression"})
    assert result.model.task == "regression"
    assert any("straight-line" in note for note in result.notes)
