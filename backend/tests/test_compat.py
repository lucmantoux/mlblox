"""Checks that class labels, measurements, ratings, constants, and identifiers get the right task decision."""

import pandas as pd
import pytest

from mlblox.compat import assess_target, resolve_task
from mlblox.errors import BlockError


def test_class_labels_refuse_regression():
    species = pd.Series(["setosa", "versicolor", "virginica", "setosa", "versicolor"])
    assessment = assess_target("species", species)
    assert assessment.natural == "classification"
    assert assessment.allow_classification
    assert not assessment.allow_regression
    with pytest.raises(BlockError, match="Regression is refused"):
        resolve_task("regression", assessment)


def test_integer_class_codes_refuse_regression():
    species = pd.Series([0, 1, 2, 0, 1, 2, 0, 1])
    assessment = assess_target("species", species)
    assert not assessment.allow_regression
    assert resolve_task("auto", assessment) == "classification"


def test_measurement_refuses_classification():
    progression = pd.Series([0.1, 0.4, 1.2, 2.0, 3.3, 4.8, 5.1, 8.2, 9.4, 12.0])
    assessment = assess_target("progression", progression)
    assert assessment.natural == "regression"
    assert not assessment.allow_classification
    with pytest.raises(BlockError, match="Classification is refused"):
        resolve_task("classification", assessment)


def test_coarse_rating_can_go_either_way():
    rating = pd.Series([1, 2, 3, 4, 5, 5, 4, 3, 2, 1])
    assessment = assess_target("rating", rating)
    assert assessment.allow_classification
    assert assessment.allow_regression
    assert resolve_task("auto", assessment) == "regression"
    assert resolve_task("classification", assessment) == "classification"


def test_constant_target_cannot_be_used():
    assessment = assess_target("species", pd.Series(["setosa", "setosa", "setosa"]))
    assert not assessment.usable
    with pytest.raises(BlockError, match="nothing to predict"):
        resolve_task("auto", assessment)


def test_identifier_cannot_be_a_target():
    values = pd.Series([f"row-{index}" for index in range(30)])
    assessment = assess_target("user_id", values)
    assert not assessment.usable
    assert "identifier" in assessment.reason
