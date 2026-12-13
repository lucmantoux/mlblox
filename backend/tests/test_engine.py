"""Checks a full graph: iris classification, diabetes regression, refused mismatches, and the data blocks."""

import pandas as pd

from mlblox.engine import run_graph
from mlblox.errors import BlockError, GraphError
from mlblox.schemas import EdgePayload, GraphPayload, NodePayload, PredictRequest, SurfaceRequest
from mlblox.service import predict, surface
import pytest


def _graph(builtin: str, kind: str, params: dict) -> GraphPayload:
    return GraphPayload(
        nodes=[
            NodePayload(id="data", type="data_source", params={"source": "builtin", "builtin": builtin}),
            NodePayload(id="split", type="split_rows", params={"test_size": 0.25, "shuffle": True, "seed": 0}),
            NodePayload(id="model", type=kind, params=params),
            NodePayload(id="metrics", type="metrics", params={}),
        ],
        edges=[
            EdgePayload(id="e1", source="data", source_port="data", target="split", target_port="data"),
            EdgePayload(id="e2", source="split", source_port="train", target="model", target_port="data"),
            EdgePayload(id="e3", source="model", source_port="model", target="metrics", target_port="model"),
            EdgePayload(id="e4", source="split", source_port="test", target="metrics", target_port="data"),
        ],
    )


def test_library_flowers_can_classify_species():
    result = run_graph(
        GraphPayload(
            nodes=[
                NodePayload(
                    id="data",
                    type="data_source",
                    params={"source": "library", "library_file": "flowers.csv"},
                ),
                NodePayload(id="model", type="knn", params={"target": "species", "task": "auto", "n_neighbors": 3}),
            ],
            edges=[EdgePayload(id="e1", source="data", source_port="data", target="model", target_port="data")],
        )
    )
    assert result.nodes["data"].status == "ok"
    assert result.nodes["model"].status == "ok"
    assert result.nodes["model"].view is not None
    assert result.nodes["model"].view.model is not None
    assert result.nodes["model"].view.model.task == "classification"


def test_library_flowers_refuses_regression_on_species():
    result = run_graph(
        GraphPayload(
            nodes=[
                NodePayload(
                    id="data",
                    type="data_source",
                    params={"source": "library", "library_file": "flowers.csv"},
                ),
                NodePayload(id="model", type="linear", params={"target": "species", "task": "regression"}),
            ],
            edges=[EdgePayload(id="e1", source="data", source_port="data", target="model", target_port="data")],
        )
    )
    assert result.nodes["model"].status == "error"
    assert result.nodes["model"].error is not None
    assert "refused" in result.nodes["model"].error.lower()


def test_iris_knn_scores_classification():
    result = run_graph(_graph("iris", "knn", {"target": "species", "task": "auto", "n_neighbors": 5}))
    assert result.nodes["model"].status == "ok"
    metrics = result.nodes["metrics"].view
    assert metrics is not None and metrics.metrics is not None
    assert metrics.metrics.task == "classification"
    assert metrics.metrics.primary_value is not None
    assert metrics.metrics.primary_value > 0.8
    train = {score.label: score.value for score in metrics.metrics.train_scores}
    assert train["Accuracy"] is not None
    assert metrics.metrics.train_rows is not None
    assert metrics.metrics.train_rows > metrics.metrics.rows
    plot = result.nodes["data"].view
    assert plot is not None and plot.plot is not None
    assert plot.plot.color == "species"
    assert len(plot.plot.rows) == 150


def test_diabetes_linear_scores_regression():
    result = run_graph(_graph("diabetes", "linear", {"target": "progression", "task": "auto"}))
    assert result.nodes["model"].status == "ok"
    metrics = result.nodes["metrics"].view
    assert metrics is not None and metrics.metrics is not None
    assert metrics.metrics.task == "regression"
    assert metrics.metrics.primary_label == "R²"
    plot = result.nodes["data"].view
    assert plot is not None and plot.plot is not None
    assert plot.plot.color is None
    assert "progression" in plot.plot.numeric
    assert result.run_id is not None
    view = result.nodes["model"].view
    assert view is not None and view.model is not None
    feature = next(name for name in view.model.features if view.model.feature_kinds[name] == "numeric")
    drawn = surface(SurfaceRequest(run_id=result.run_id, node_id="model", x=feature))
    assert drawn.task == "regression"
    assert drawn.y == "progression"
    assert len(drawn.curve) >= 20
    assert drawn.points


def test_knn_surface_draws_class_regions():
    result = run_graph(_graph("iris", "knn", {"target": "species", "task": "auto", "n_neighbors": 5}))
    assert result.run_id is not None
    view = result.nodes["model"].view
    assert view is not None and view.model is not None
    numeric = [name for name in view.model.features if view.model.feature_kinds[name] == "numeric"]
    drawn = surface(SurfaceRequest(run_id=result.run_id, node_id="model", x=numeric[-2], y=numeric[-1]))
    assert drawn.task == "classification"
    assert len(drawn.cells) == drawn.width * drawn.height
    assert len(set(drawn.cells)) >= 2
    assert {point.group for point in drawn.points} >= {"setosa", "versicolor", "virginica"}
    with pytest.raises(BlockError):
        surface(SurfaceRequest(run_id=result.run_id, node_id="model", x=numeric[-1], y=numeric[-1]))


def _library_model(library_file: str, kind: str, target: str):
    graph = GraphPayload(
        nodes=[
            NodePayload(id="data", type="data_source", params={"source": "library", "library_file": library_file}),
            NodePayload(id="model", type=kind, params={"target": target, "task": "auto"}),
        ],
        edges=[EdgePayload(id="e1", source="data", source_port="data", target="model", target_port="data")],
    )
    result = run_graph(graph)
    assert result.run_id is not None and result.nodes["model"].status == "ok"
    return result.run_id


def _region_under(drawn, point) -> str:
    column = round((point.x - drawn.x_min) / (drawn.x_max - drawn.x_min) * (drawn.width - 1))
    row = round((drawn.y_max - point.y) / (drawn.y_max - drawn.y_min) * (drawn.height - 1))
    return drawn.classes[drawn.cells[row * drawn.width + column]]


@pytest.mark.parametrize("kind", ["svm", "neural_net", "knn", "linear"])
def test_class_regions_agree_with_the_dots_when_hidden_features_decide(kind: str):
    """On greenhouse the species hangs on features off the plot; regions must still match what the model predicts."""
    run_id = _library_model("greenhouse.sqlite", kind, "species")
    drawn = surface(SurfaceRequest(run_id=run_id, node_id="model", x="days_in_shop", y="price"))
    drawn_classes = {drawn.classes[cell] for cell in drawn.cells}
    assert drawn_classes == {"setosa", "versicolor", "virginica"}
    agree = sum(_region_under(drawn, point) == point.group for point in drawn.points) / len(drawn.points)
    assert agree > 0.9
    assert sum(point.wrong for point in drawn.points) < 0.05 * len(drawn.points)


def test_integer_classes_keep_one_name_on_the_plot():
    run_id = _library_model("winequality-red.csv", "random_forest", "quality")
    drawn = surface(SurfaceRequest(run_id=run_id, node_id="model", x="alcohol", y="sulphates"))
    assert drawn.classes == ["3", "4", "5", "6", "7", "8"]
    assert {point.group for point in drawn.points} <= set(drawn.classes)
    assert sum(point.wrong for point in drawn.points) < 0.05 * len(drawn.points)


def test_iris_regression_stops_the_model_block():
    result = run_graph(_graph("iris", "linear", {"target": "species", "task": "regression"}))
    assert result.nodes["model"].status == "error"
    assert result.nodes["model"].error is not None
    assert "Regression is refused" in result.nodes["model"].error
    assert result.nodes["metrics"].status == "blocked"


def test_split_does_not_stratify_a_measurement():
    graph = GraphPayload(
        nodes=[
            NodePayload(id="data", type="data_source", params={"source": "builtin", "builtin": "diabetes"}),
            NodePayload(
                id="split",
                type="split_rows",
                params={"stratify": "progression", "test_size": 0.25, "shuffle": True, "seed": 0},
            ),
        ],
        edges=[EdgePayload(id="e", source="data", source_port="data", target="split", target_port="data")],
    )
    result = run_graph(graph)
    assert result.nodes["split"].status == "ok"
    assert any("Did not stratify" in note for note in result.nodes["split"].notes)


def test_stack_and_column_select_and_normalize():
    frame_params = {"source": "builtin", "builtin": "iris"}
    graph = GraphPayload(
        nodes=[
            NodePayload(id="a", type="data_source", params=frame_params),
            NodePayload(id="b", type="data_source", params=frame_params),
            NodePayload(id="stack", type="stack_rows", params={}),
            NodePayload(
                id="columns",
                type="select_columns",
                params={"mode": "keep", "columns": ["sepal length (cm)", "species"]},
            ),
            NodePayload(id="scale", type="normalize", params={"method": "standard", "columns": []}),
        ],
        edges=[
            EdgePayload(id="1", source="a", source_port="data", target="stack", target_port="top"),
            EdgePayload(id="2", source="b", source_port="data", target="stack", target_port="bottom"),
            EdgePayload(id="3", source="stack", source_port="data", target="columns", target_port="data"),
            EdgePayload(id="4", source="columns", source_port="data", target="scale", target_port="data"),
        ],
    )
    result = run_graph(graph)
    assert result.nodes["stack"].status == "ok"
    assert result.nodes["stack"].previews["data"].row_count == 300
    assert result.nodes["columns"].previews["data"].columns == ["sepal length (cm)", "species"]
    assert result.nodes["scale"].data_state == "normalised"
    assert result.nodes["stack"].data_state == "raw"
    scaled = result.nodes["scale"].previews["data"].rows
    column = result.nodes["scale"].previews["data"].columns.index("sepal length (cm)")
    values = [row[column] for row in scaled if row[column] is not None]
    assert values
    assert all(abs(value) < 3 for value in values)
    view = result.nodes["scale"].view
    assert view is not None and view.scale is not None
    by_name = {stat.feature: stat for stat in view.scale.stats}
    assert set(by_name) == {"sepal length (cm)"}
    assert by_name["sepal length (cm)"].mean is not None
    assert by_name["sepal length (cm)"].std is not None
    assert abs(by_name["sepal length (cm)"].mean - 5.8433) < 0.01
    assert by_name["sepal length (cm)"].std > 0


def test_loop_is_rejected():
    graph = GraphPayload(
        nodes=[
            NodePayload(id="a", type="select_columns", params={"columns": ["species"]}),
            NodePayload(id="b", type="select_columns", params={"columns": ["species"]}),
        ],
        edges=[
            EdgePayload(id="1", source="a", source_port="data", target="b", target_port="data"),
            EdgePayload(id="2", source="b", source_port="data", target="a", target_port="data"),
        ],
    )
    with pytest.raises(GraphError, match="loop"):
        run_graph(graph)


def test_a_second_normalise_is_refused():
    graph = GraphPayload(
        nodes=[
            NodePayload(id="data", type="data_source", params={"source": "builtin", "builtin": "iris"}),
            NodePayload(id="first", type="normalize", params={"method": "standard", "columns": []}),
            NodePayload(id="second", type="normalize", params={"method": "standard", "columns": []}),
        ],
        edges=[
            EdgePayload(id="1", source="data", source_port="data", target="first", target_port="data"),
            EdgePayload(id="2", source="first", source_port="data", target="second", target_port="data"),
        ],
    )
    result = run_graph(graph)
    assert result.nodes["second"].status == "error"
    assert result.nodes["second"].error is not None
    assert "already normalised" in result.nodes["second"].error


def test_stack_refuses_raw_and_normalised_tables():
    graph = GraphPayload(
        nodes=[
            NodePayload(id="data", type="data_source", params={"source": "builtin", "builtin": "iris"}),
            NodePayload(id="scale", type="normalize", params={"method": "standard", "columns": []}),
            NodePayload(id="stack", type="stack_rows", params={}),
        ],
        edges=[
            EdgePayload(id="1", source="data", source_port="data", target="scale", target_port="data"),
            EdgePayload(id="2", source="data", source_port="data", target="stack", target_port="top"),
            EdgePayload(id="3", source="scale", source_port="data", target="stack", target_port="bottom"),
        ],
    )
    result = run_graph(graph)
    assert result.nodes["stack"].status == "error"
    assert result.nodes["stack"].error is not None
    assert "normalised" in result.nodes["stack"].error


def test_model_normalises_raw_rows_with_the_training_scale():
    graph = GraphPayload(
        nodes=[
            NodePayload(id="data", type="data_source", params={"source": "builtin", "builtin": "diabetes"}),
            NodePayload(
                id="split",
                type="split_rows",
                params={"test_size": 0.25, "shuffle": True, "seed": 0},
            ),
            NodePayload(id="scale", type="normalize", params={"method": "standard", "columns": []}),
            NodePayload(
                id="model",
                type="linear",
                params={"target": "progression", "task": "regression"},
            ),
            NodePayload(id="predict", type="predict", params={}),
        ],
        edges=[
            EdgePayload(id="1", source="data", source_port="data", target="split", target_port="data"),
            EdgePayload(id="2", source="split", source_port="train", target="scale", target_port="data"),
            EdgePayload(id="3", source="scale", source_port="data", target="model", target_port="data"),
            EdgePayload(id="4", source="model", source_port="model", target="predict", target_port="model"),
        ],
    )
    result = run_graph(graph)
    assert result.nodes["model"].status == "ok", result.nodes["model"].error
    assert result.nodes["model"].data_state == "normalised"
    assert any("already normalised" in note for note in result.nodes["model"].notes)
    assert result.nodes["predict"].status == "ok", result.nodes["predict"].error
    view = result.nodes["predict"].view
    assert view is not None and view.model is not None
    assert "progression" not in view.model.features
    assert result.run_id is not None
    answer = predict(PredictRequest(run_id=result.run_id, node_id="predict", values=view.model.sample_row))
    assert isinstance(answer.prediction, (int, float))
    assert abs(float(answer.prediction)) > 25


def test_a_missing_target_uses_the_last_feature():
    result = run_graph(_graph("diabetes", "linear", {"target": "species", "task": "auto"}))
    assert result.nodes["model"].status == "ok", result.nodes["model"].error
    view = result.nodes["model"].view
    assert view is not None and view.model is not None
    assert view.model.target == "progression"
    assert any("last feature" in note for note in result.nodes["model"].notes)


def test_select_keeps_the_table_when_the_choice_is_gone():
    graph = GraphPayload(
        nodes=[
            NodePayload(id="data", type="data_source", params={"source": "builtin", "builtin": "diabetes"}),
            NodePayload(
                id="columns",
                type="select_columns",
                params={"mode": "keep", "columns": ["species", "petal length (cm)"]},
            ),
        ],
        edges=[EdgePayload(id="e", source="data", source_port="data", target="columns", target_port="data")],
    )
    result = run_graph(graph)
    assert result.nodes["columns"].status == "ok", result.nodes["columns"].error
    assert "progression" in result.nodes["columns"].previews["data"].columns
    assert any("not in this table" in note for note in result.nodes["columns"].notes)


def test_split_ignores_a_stratify_feature_that_is_gone():
    graph = GraphPayload(
        nodes=[
            NodePayload(id="data", type="data_source", params={"source": "builtin", "builtin": "diabetes"}),
            NodePayload(id="split", type="split_rows", params={"stratify": "species", "test_size": 0.25, "shuffle": True}),
        ],
        edges=[EdgePayload(id="e", source="data", source_port="data", target="split", target_port="data")],
    )
    result = run_graph(graph)
    assert result.nodes["split"].status == "ok", result.nodes["split"].error
    assert any("not in this table" in note for note in result.nodes["split"].notes)


def test_pca_keeps_the_last_feature():
    graph = GraphPayload(
        nodes=[
            NodePayload(id="data", type="data_source", params={"source": "builtin", "builtin": "breast_cancer"}),
            NodePayload(id="pca", type="pca", params={"components": 2, "keep_last": True}),
            NodePayload(id="model", type="knn", params={"target": "diagnosis", "task": "classification", "n_neighbors": 5}),
        ],
        edges=[
            EdgePayload(id="1", source="data", source_port="data", target="pca", target_port="data"),
            EdgePayload(id="2", source="pca", source_port="data", target="model", target_port="data"),
        ],
    )
    result = run_graph(graph)
    assert result.nodes["pca"].status == "ok", result.nodes["pca"].error
    columns = result.nodes["pca"].previews["data"].columns
    assert columns[:2] == ["PC1", "PC2"]
    assert columns[-1] == "diagnosis"
    assert result.nodes["model"].status == "ok", result.nodes["model"].error
    assert any(line.startswith("PCA ·") for line in result.log)


def test_distance_weighted_neighbors_score_training_rows_as_perfect():
    result = run_graph(
        _graph(
            "breast_cancer",
            "knn",
            {"target": "diagnosis", "task": "classification", "n_neighbors": 9, "weights": "distance"},
        )
    )
    assert result.nodes["metrics"].status == "ok", result.nodes["metrics"].error
    metrics = result.nodes["metrics"].view
    assert metrics is not None and metrics.metrics is not None
    train = {score.label: score.value for score in metrics.metrics.train_scores}
    assert train["Accuracy"] == 1
    assert metrics.metrics.primary_value is not None
    assert metrics.metrics.primary_value < 1
    assert any("own neighbor" in note for note in result.nodes["metrics"].notes)


def test_run_log_lists_neural_net_epochs():
    result = run_graph(
        _graph("iris", "neural_net", {"target": "species", "task": "classification", "max_iter": 30, "hidden_layers": "8"})
    )
    assert result.nodes["model"].status == "ok", result.nodes["model"].error
    assert any(line.startswith("Neural net") and "epochs" in line for line in result.log)
    assert any(line.startswith("epoch ") for line in result.log)
