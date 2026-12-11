"""Every model, on real tables, through the HTTP API: train scores, test scores, and a typed row must equal plain scikit-learn."""

import sqlite3

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from mlblox.builtins import load_builtin
from mlblox.library import library_root
from mlblox.main import app
from mlblox.settings import RUNS_KEPT

client = TestClient(app)

DATASETS = {
    "iris": ("builtin", "species", "classification"),
    "wine": ("builtin", "cultivar", "classification"),
    "breast_cancer": ("builtin", "diagnosis", "classification"),
    "winequality-red.csv": ("library", "quality", "classification"),
    "greenhouse.sqlite": ("library", "species", "classification"),
    "diabetes": ("builtin", "progression", "regression"),
    "greenhouse.sqlite:price": ("library", "price", "regression"),
}
KINDS = ["linear", "knn", "tree", "random_forest", "xgboost", "svm", "neural_net"]
SCALED_BY_DEFAULT = {"linear", "knn", "svm", "neural_net"}


def _reference_frame(name: str) -> pd.DataFrame:
    """Read each table straight from its source, without the app's loaders."""
    loaders = {"iris": load_iris, "wine": load_wine, "breast_cancer": load_breast_cancer, "diabetes": load_diabetes}
    if name in loaders:
        bunch = loaders[name](as_frame=True)
        frame = bunch.data.copy()
        target = DATASETS[name][1]
        if name == "diabetes":
            frame[target] = bunch.target.astype(float).to_numpy()
        else:
            frame[target] = [str(bunch.target_names[int(index)]) for index in bunch.target]
        return frame
    if name == "winequality-red.csv":
        return pd.read_csv(library_root() / name, sep=";")
    with sqlite3.connect(library_root() / "greenhouse.sqlite") as connection:
        frame = pd.read_sql("SELECT * FROM plants", connection)
    if name == "greenhouse.sqlite:price":
        return frame.drop(columns=["species"])
    return frame


def _estimator(kind: str, task: str, n_classes: int):
    """Hand-written estimators with the documented defaults of each block."""
    if kind == "linear":
        if task == "regression":
            return LinearRegression()
        return LogisticRegression(C=1.0, max_iter=400, random_state=0)
    if kind == "knn":
        return KNeighborsClassifier(5) if task == "classification" else KNeighborsRegressor(5)
    if kind == "tree":
        model = DecisionTreeClassifier if task == "classification" else DecisionTreeRegressor
        return model(max_depth=4, min_samples_leaf=1, random_state=0)
    if kind == "random_forest":
        model = RandomForestClassifier if task == "classification" else RandomForestRegressor
        return model(n_estimators=100, max_depth=None, min_samples_leaf=1, random_state=0, n_jobs=1)
    if kind == "xgboost":
        common = {"n_estimators": 80, "max_depth": 3, "learning_rate": 0.1, "random_state": 0, "verbosity": 0, "n_jobs": 1}
        if task == "regression":
            return XGBRegressor(objective="reg:squarederror", **common)
        return XGBClassifier(objective="binary:logistic" if n_classes <= 2 else "multi:softprob", **common)
    if kind == "svm":
        if task == "regression":
            return SVR(kernel="rbf", C=1.0, gamma="scale")
        return SVC(kernel="rbf", C=1.0, gamma="scale", random_state=0)
    if kind == "neural_net":
        model = MLPClassifier if task == "classification" else MLPRegressor
        return model(hidden_layer_sizes=(32, 16), activation="relu", learning_rate_init=0.001, max_iter=200, random_state=0)
    raise AssertionError(kind)


def _pipeline(estimator, columns: list[str], scale: bool) -> Pipeline:
    steps: list[tuple] = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    prepare = ColumnTransformer([("num", Pipeline(steps), columns)], verbose_feature_names_out=False)
    return Pipeline([("prepare", prepare), ("model", estimator)])


def _fit_predict(kind: str, task: str, pipe: Pipeline, train: pd.DataFrame, rows: list[pd.DataFrame], columns, target):
    if kind == "xgboost" and task == "classification":
        encoder = LabelEncoder()
        pipe.fit(train[columns], encoder.fit_transform(train[target].astype(str)))
        decode = {str(value): value for value in train[target]}
        return [
            np.array([decode[label] for label in encoder.inverse_transform(pipe.predict(part[columns]).astype(int))])
            for part in rows
        ]
    pipe.fit(train[columns], train[target])
    return [pipe.predict(part[columns]) for part in rows]


def _scores(task: str, truth, guess) -> dict[str, float]:
    if task == "classification":
        truth, guess = np.asarray(truth).astype(str), np.asarray(guess).astype(str)
        return {
            "Accuracy": accuracy_score(truth, guess),
            "F1": f1_score(truth, guess, average="weighted", zero_division=0),
            "Precision": precision_score(truth, guess, average="weighted", zero_division=0),
            "Recall": recall_score(truth, guess, average="weighted", zero_division=0),
        }
    return {
        "R²": r2_score(truth, guess),
        "MAE": mean_absolute_error(truth, guess),
        "RMSE": float(np.sqrt(mean_squared_error(truth, guess))),
    }


def _source(name: str) -> dict:
    kind = DATASETS[name][0]
    if kind == "builtin":
        return {"source": "builtin", "builtin": name}
    return {"source": "library", "library_file": name.split(":")[0]}


def _edges(*pairs: tuple[str, str, str, str]) -> list[dict]:
    return [
        {"id": f"e{index}", "source": source, "source_port": out, "target": target, "target_port": into}
        for index, (source, out, target, into) in enumerate(pairs)
    ]


def _graph(name: str, kind: str, extra: dict | None = None, normalise: bool = False) -> dict:
    _, target, task = DATASETS[name]
    nodes = [
        {"id": "data", "type": "data_source", "params": _source(name)},
        {
            "id": "split",
            "type": "split_rows",
            "params": {"test_size": 0.25, "shuffle": True, "seed": 0, "stratify": target if task == "classification" else ""},
        },
        {"id": "model", "type": kind, "params": {"target": target, "task": task, **(extra or {})}},
        {"id": "metrics", "type": "metrics", "params": {}},
    ]
    first = ("data", "data", "split", "data")
    pairs = [("split", "train", "model", "data"), ("model", "model", "metrics", "model"), ("split", "test", "metrics", "data")]
    if normalise:
        nodes.append({"id": "norm", "type": "normalize", "params": {"method": "standard"}})
        pairs = [("data", "data", "norm", "data"), ("norm", "data", "split", "data"), *pairs]
    else:
        pairs = [first, *pairs]
    if name == "greenhouse.sqlite:price":
        nodes.insert(1, {"id": "drop", "type": "select_columns", "params": {"mode": "drop", "columns": ["species"]}})
        pairs = [("data", "data", "drop", "data"), ("drop", "data", pairs[0][2], "data"), *pairs[1:]]
    return {"nodes": nodes, "edges": _edges(*pairs)}


def _run(graph: dict) -> dict:
    response = client.post("/api/run", json=graph)
    assert response.status_code == 200, response.text
    body = response.json()
    for node_id, node in body["nodes"].items():
        assert node["status"] == "ok", (node_id, node["error"])
    return body


def _shown(scores: list[dict]) -> dict[str, float]:
    return {item["label"]: item["value"] for item in scores}


def _assert_scores(shown: dict[str, float], expected: dict[str, float]) -> None:
    assert set(shown) == set(expected)
    for label, value in expected.items():
        assert shown[label] == pytest.approx(round(value, 4), abs=1.01e-4), label


def _split(frame: pd.DataFrame, target: str, task: str):
    stratify = frame[target] if task == "classification" else None
    return train_test_split(frame, test_size=0.25, shuffle=True, random_state=0, stratify=stratify)


CASES = [(name, kind) for name in DATASETS for kind in KINDS]


@pytest.mark.parametrize(("name", "kind"), CASES, ids=[f"{name}-{kind}" for name, kind in CASES])
def test_every_model_scores_like_plain_sklearn(name: str, kind: str) -> None:
    _, target, task = DATASETS[name]
    body = _run(_graph(name, kind))

    frame = _reference_frame(name)
    columns = [column for column in frame.columns if column != target]
    model_view = body["nodes"]["model"]["view"]["model"]
    assert model_view["task"] == task
    assert model_view["features"] == columns
    train, test = _split(frame, target, task)
    pipe = _pipeline(_estimator(kind, task, frame[target].nunique()), columns, kind in SCALED_BY_DEFAULT)
    on_train, on_test = _fit_predict(kind, task, pipe, train, [train, test], columns, target)

    metrics = body["nodes"]["metrics"]["view"]["metrics"]
    assert metrics["rows"] == len(test)
    assert metrics["train_rows"] == len(train)
    _assert_scores(_shown(metrics["scores"]), _scores(task, test[target], on_test))
    _assert_scores(_shown(metrics["train_scores"]), _scores(task, train[target], on_train))

    row = test.iloc[0]
    typed = client.post(
        "/api/predict",
        json={"run_id": body["run_id"], "node_id": "model", "values": {column: float(row[column]) for column in columns}},
    )
    assert typed.status_code == 200, typed.text
    answer = typed.json()["prediction"]
    if task == "classification":
        assert str(answer) == str(on_test[0])
    else:
        assert answer == pytest.approx(round(float(on_test[0]), 4), abs=1.01e-4)


@pytest.mark.parametrize(
    ("name", "kind"),
    [("winequality-red.csv", "knn"), ("winequality-red.csv", "tree"), ("diabetes", "svm"), ("diabetes", "linear")],
)
def test_normalise_before_split_scores_like_plain_sklearn(name: str, kind: str) -> None:
    """Normalise learns from every row, including a numeric target. Scores stay in the original units and classes."""
    _, target, task = DATASETS[name]
    body = _run(_graph(name, kind, normalise=True))

    frame = _reference_frame(name)
    columns = [column for column in frame.columns if column != target]
    numeric = [*columns, target]
    scaler = StandardScaler().fit(frame[numeric])
    scaled = frame.copy()
    scaled[numeric] = scaler.transform(frame[numeric])
    if task == "classification":
        scaled[target] = frame[target]
    train, test = _split(scaled, target, task)
    pipe = _pipeline(_estimator(kind, task, frame[target].nunique()), columns, scale=False)
    on_train, on_test = _fit_predict(kind, task, pipe, train, [train, test], columns, target)
    if task == "regression":
        index = numeric.index(target)

        def unscale(values):
            return np.asarray(values) * scaler.scale_[index] + scaler.mean_[index]

        on_train, on_test = unscale(on_train), unscale(on_test)
        truth_train, truth_test = unscale(train[target]), unscale(test[target])
    else:
        truth_train, truth_test = train[target], test[target]

    metrics = body["nodes"]["metrics"]["view"]["metrics"]
    _assert_scores(_shown(metrics["scores"]), _scores(task, truth_test, on_test))
    _assert_scores(_shown(metrics["train_scores"]), _scores(task, truth_train, on_train))
    if task == "classification":
        assert body["nodes"]["model"]["view"]["model"]["classes"] == sorted(frame[target].unique().tolist())


def test_the_same_graph_twice_gives_the_same_scores_and_two_runs() -> None:
    first = _run(_graph("breast_cancer", "random_forest"))
    second = _run(_graph("breast_cancer", "random_forest"))
    assert first["run_id"] != second["run_id"]
    assert first["nodes"]["metrics"]["view"] == second["nodes"]["metrics"]["view"]


def test_an_older_run_keeps_its_own_model_until_it_expires() -> None:
    frame = _reference_frame("iris")
    columns = [column for column in frame.columns if column != "species"]
    train, test = _split(frame, "species", "classification")
    one = _pipeline(KNeighborsClassifier(1), columns, True).fit(train[columns], train["species"])
    many = _pipeline(KNeighborsClassifier(40), columns, True).fit(train[columns], train["species"])
    disagree = test[one.predict(test[columns]) != many.predict(test[columns])]
    assert len(disagree), "pick settings whose answers differ on some row"
    row = {column: float(disagree.iloc[0][column]) for column in columns}

    older = _run(_graph("iris", "knn", {"n_neighbors": 1}))
    newer = _run(_graph("iris", "knn", {"n_neighbors": 40}))
    assert older["nodes"]["metrics"]["view"] != newer["nodes"]["metrics"]["view"]

    def ask(run_id: str):
        return client.post("/api/predict", json={"run_id": run_id, "node_id": "model", "values": row})

    assert ask(older["run_id"]).json()["prediction"] == one.predict(pd.DataFrame([row]))[0]
    assert ask(newer["run_id"]).json()["prediction"] == many.predict(pd.DataFrame([row]))[0]

    for _ in range(RUNS_KEPT):
        _run(_graph("iris", "tree"))
    expired = ask(older["run_id"])
    assert expired.status_code == 400
    assert "expired" in expired.json()["detail"]


def test_two_models_on_one_split_match_running_each_alone() -> None:
    together = _graph("winequality-red.csv", "knn")
    together["nodes"] += [
        {"id": "tree", "type": "tree", "params": {"target": "quality", "task": "classification"}},
        {"id": "tree_metrics", "type": "metrics", "params": {}},
    ]
    together["edges"] += _edges(
        ("split", "train", "tree", "data"), ("tree", "model", "tree_metrics", "model"), ("split", "test", "tree_metrics", "data")
    )
    for index, edge in enumerate(together["edges"]):
        edge["id"] = f"edge{index}"
    both = _run(together)
    knn_alone = _run(_graph("winequality-red.csv", "knn"))
    tree_alone = _run(_graph("winequality-red.csv", "tree"))
    assert both["nodes"]["metrics"]["view"] == knn_alone["nodes"]["metrics"]["view"]
    assert both["nodes"]["tree_metrics"]["view"] == tree_alone["nodes"]["metrics"]["view"]


def test_a_changed_sample_table_does_not_leak_into_the_next_load() -> None:
    first = load_builtin("iris")
    first.loc[:, "sepal length (cm)"] = -1.0
    first.drop(columns=["species"], inplace=True)
    again = load_builtin("iris")
    assert "species" in again.columns
    assert float(again["sepal length (cm)"].min()) > 0
