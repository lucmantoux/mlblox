"""Each graph is checked against a separate scikit-learn fit that uses the same parameters."""

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from mlblox.builtins import load_builtin
from mlblox.engine import run_graph
from mlblox.library import library_root
from mlblox.schemas import EdgePayload, GraphPayload, NodePayload
from mlblox.store import Store


def _edge(source: str, target: str, source_port: str = "data", target_port: str = "data") -> EdgePayload:
    return EdgePayload(
        id=f"{source}-{target}-{source_port}",
        source=source,
        source_port=source_port,
        target=target,
        target_port=target_port,
    )


def _graph(case: dict) -> GraphPayload:
    data = NodePayload(
        id="data",
        type="data_source",
        params={"source": "builtin", "builtin": case["builtin"]},
    )
    model = NodePayload(id="model", type=case["kind"], params=case["params"])
    shape = case["shape"]
    if shape == "kmeans":
        return GraphPayload(nodes=[data, model], edges=[_edge("data", "model")])
    split = NodePayload(
        id="split",
        type="split_rows",
        params={
            "test_size": 0.25,
            "shuffle": True,
            "seed": case["split_seed"],
            "stratify": case["stratify"],
        },
    )
    if shape == "split":
        nodes = [data, split, model]
        edges = [_edge("data", "split"), _edge("split", "model", "train")]
    elif shape == "select":
        select = NodePayload(
            id="select",
            type="select_columns",
            params={"mode": "keep", "columns": case["columns"]},
        )
        nodes = [data, select, split, model]
        edges = [_edge("data", "select"), _edge("select", "split"), _edge("split", "model", "train")]
    elif shape == "normalise":
        normalise = NodePayload(id="norm", type="normalize", params={"method": "standard", "columns": []})
        nodes = [data, normalise, split, model]
        edges = [_edge("data", "norm"), _edge("norm", "split"), _edge("split", "model", "train")]
    elif shape == "pca":
        pca = NodePayload(id="pca", type="pca", params={"components": 2, "keep_last": True})
        nodes = [data, pca, split, model]
        edges = [_edge("data", "pca"), _edge("pca", "split"), _edge("split", "model", "train")]
    else:
        raise AssertionError(shape)
    return GraphPayload(nodes=nodes, edges=edges)


def _split(frame: pd.DataFrame, case: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    stratify = frame[case["stratify"]] if case["stratify"] else None
    train, test = train_test_split(
        frame,
        test_size=0.25,
        shuffle=True,
        random_state=case["split_seed"],
        stratify=stratify,
    )
    return train, test


def _regular_estimator(case: dict, n_classes: int):
    """A hand-written estimator. This does not call the app's training code."""
    params = case["params"]
    seed = int(params.get("seed", 0))
    kind = case["kind"]
    task = case["task"]
    if kind == "linear":
        if task == "regression":
            return LinearRegression(fit_intercept=True)
        return LogisticRegression(C=float(params["C"]), fit_intercept=True, max_iter=400, random_state=seed)
    if kind == "knn":
        neighbors = int(params["n_neighbors"])
        weights = params["weights"]
        if task == "classification":
            return KNeighborsClassifier(n_neighbors=neighbors, weights=weights)
        return KNeighborsRegressor(n_neighbors=neighbors, weights=weights)
    if kind == "tree":
        depth = int(params["max_depth"]) or None
        leaf = int(params["min_samples_leaf"])
        if task == "classification":
            return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=seed)
        return DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=seed)
    if kind == "random_forest":
        depth = int(params["max_depth"]) or None
        trees = int(params["n_estimators"])
        leaf = int(params["min_samples_leaf"])
        if task == "classification":
            return RandomForestClassifier(
                n_estimators=trees, max_depth=depth, min_samples_leaf=leaf, random_state=seed, n_jobs=1
            )
        return RandomForestRegressor(
            n_estimators=trees, max_depth=depth, min_samples_leaf=leaf, random_state=seed, n_jobs=1
        )
    if kind == "xgboost":
        common = {
            "n_estimators": int(params["n_estimators"]),
            "max_depth": int(params["max_depth"]),
            "learning_rate": float(params["learning_rate"]),
            "random_state": seed,
            "verbosity": 0,
            "n_jobs": 1,
        }
        if task == "regression":
            return XGBRegressor(objective="reg:squarederror", **common)
        objective = "binary:logistic" if n_classes <= 2 else "multi:softprob"
        return XGBClassifier(objective=objective, **common)
    if kind == "svm":
        kernel = params["kernel"]
        penalty = float(params["C"])
        gamma = params["gamma"]
        if task == "classification":
            return SVC(kernel=kernel, C=penalty, gamma=gamma, random_state=seed)
        return SVR(kernel=kernel, C=penalty, gamma=gamma)
    if kind == "neural_net":
        return MLPClassifier(
            hidden_layer_sizes=(int(params["hidden_layers"]),),
            activation=params["activation"],
            learning_rate_init=float(params["learning_rate"]),
            max_iter=int(params["max_iter"]),
            random_state=seed,
        )
    if kind == "kmeans":
        return KMeans(n_clusters=int(params["n_clusters"]), n_init=10, random_state=seed)
    raise AssertionError(kind)


def _regular_pipeline(estimator, columns: list[str], scale: bool) -> Pipeline:
    steps: list[tuple] = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    prepare = ColumnTransformer(
        [("num", Pipeline(steps), list(columns))],
        verbose_feature_names_out=False,
    )
    return Pipeline([("prepare", prepare), ("model", estimator)])


def _predict_regular(pipe: Pipeline, train: pd.DataFrame, test: pd.DataFrame, columns: list[str], target: str, encode: bool):
    y_train = train[target]
    if encode:
        encoder = LabelEncoder()
        fitted = encoder.fit_transform(y_train.astype(str))
        predicted = pipe.fit(train.loc[:, columns], fitted).predict(test.loc[:, columns])
        return encoder.inverse_transform(np.asarray(predicted).astype(int))
    return pipe.fit(train.loc[:, columns], y_train).predict(test.loc[:, columns])


def _prepare_table(case: dict) -> tuple[pd.DataFrame, list[str], bool]:
    """Rebuild the table the model sees, using the same steps as a hand-written script."""
    frame = load_builtin(case["builtin"]).reset_index(drop=True)
    target = case["target"]
    scale = bool(case["params"].get("scale_numeric", True))
    shape = case["shape"]
    if shape == "select":
        frame = frame.loc[:, [column for column in frame.columns if column in case["columns"]]].copy()
    if shape == "normalise":
        numeric = [column for column in frame.columns if column != target and pd.api.types.is_numeric_dtype(frame[column])]
        scaler = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
        frame = frame.copy()
        frame.loc[:, numeric] = scaler.fit_transform(frame.loc[:, numeric])
        scale = False
    if shape == "pca":
        numeric = [column for column in frame.columns if column != target and pd.api.types.is_numeric_dtype(frame[column])]
        pca = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("pca", PCA(n_components=2)),
            ]
        )
        components = pca.fit_transform(frame.loc[:, numeric])
        reduced = pd.DataFrame(components, columns=["PC1", "PC2"])
        reduced[target] = frame[target].to_numpy()
        frame = reduced
        scale = False
    columns = [column for column in frame.columns if column != target]
    return frame, columns, scale


CASES = [
    {"name": "iris knn uniform", "builtin": "iris", "target": "species", "task": "classification", "kind": "knn", "shape": "split", "split_seed": 0, "stratify": "species", "params": {"target": "species", "task": "classification", "n_neighbors": 5, "weights": "uniform", "scale_numeric": True, "seed": 0}},
    {"name": "iris knn distance", "builtin": "iris", "target": "species", "task": "classification", "kind": "knn", "shape": "split", "split_seed": 1, "stratify": "species", "params": {"target": "species", "task": "classification", "n_neighbors": 9, "weights": "distance", "scale_numeric": True, "seed": 1}},
    {"name": "iris logistic", "builtin": "iris", "target": "species", "task": "classification", "kind": "linear", "shape": "split", "split_seed": 2, "stratify": "species", "params": {"target": "species", "task": "classification", "C": 0.5, "fit_intercept": True, "scale_numeric": True, "seed": 2}},
    {"name": "iris tree", "builtin": "iris", "target": "species", "task": "classification", "kind": "tree", "shape": "split", "split_seed": 3, "stratify": "species", "params": {"target": "species", "task": "classification", "max_depth": 3, "min_samples_leaf": 2, "scale_numeric": False, "seed": 3}},
    {"name": "iris forest", "builtin": "iris", "target": "species", "task": "classification", "kind": "random_forest", "shape": "split", "split_seed": 4, "stratify": "species", "params": {"target": "species", "task": "classification", "n_estimators": 40, "max_depth": 5, "min_samples_leaf": 1, "scale_numeric": False, "seed": 4}},
    {"name": "iris svm rbf", "builtin": "iris", "target": "species", "task": "classification", "kind": "svm", "shape": "split", "split_seed": 5, "stratify": "species", "params": {"target": "species", "task": "classification", "kernel": "rbf", "C": 2.0, "gamma": "scale", "scale_numeric": True, "seed": 5}},
    {"name": "iris svm linear", "builtin": "iris", "target": "species", "task": "classification", "kind": "svm", "shape": "split", "split_seed": 6, "stratify": "species", "params": {"target": "species", "task": "classification", "kernel": "linear", "C": 0.8, "gamma": "scale", "scale_numeric": True, "seed": 6}},
    {"name": "wine svm poly", "builtin": "wine", "target": "cultivar", "task": "classification", "kind": "svm", "shape": "split", "split_seed": 0, "stratify": "cultivar", "params": {"target": "cultivar", "task": "classification", "kernel": "poly", "C": 1.0, "gamma": "scale", "scale_numeric": True, "seed": 0}},
    {"name": "iris xgboost", "builtin": "iris", "target": "species", "task": "classification", "kind": "xgboost", "shape": "split", "split_seed": 7, "stratify": "species", "params": {"target": "species", "task": "classification", "n_estimators": 20, "max_depth": 2, "learning_rate": 0.2, "scale_numeric": False, "seed": 7}},
    {"name": "iris neural net", "builtin": "iris", "target": "species", "task": "classification", "kind": "neural_net", "shape": "split", "split_seed": 8, "stratify": "species", "params": {"target": "species", "task": "classification", "hidden_layers": "16", "activation": "relu", "learning_rate": 0.01, "max_iter": 40, "scale_numeric": True, "seed": 8}},
    {"name": "breast logistic", "builtin": "breast_cancer", "target": "diagnosis", "task": "classification", "kind": "linear", "shape": "split", "split_seed": 3, "stratify": "diagnosis", "params": {"target": "diagnosis", "task": "classification", "C": 1.5, "fit_intercept": True, "scale_numeric": True, "seed": 3}},
    {"name": "diabetes linear", "builtin": "diabetes", "target": "progression", "task": "regression", "kind": "linear", "shape": "split", "split_seed": 0, "stratify": "", "params": {"target": "progression", "task": "regression", "fit_intercept": True, "scale_numeric": True, "seed": 0}},
    {"name": "diabetes knn", "builtin": "diabetes", "target": "progression", "task": "regression", "kind": "knn", "shape": "split", "split_seed": 1, "stratify": "", "params": {"target": "progression", "task": "regression", "n_neighbors": 7, "weights": "distance", "scale_numeric": True, "seed": 1}},
    {"name": "diabetes tree", "builtin": "diabetes", "target": "progression", "task": "regression", "kind": "tree", "shape": "split", "split_seed": 2, "stratify": "", "params": {"target": "progression", "task": "regression", "max_depth": 6, "min_samples_leaf": 3, "scale_numeric": False, "seed": 2}},
    {"name": "diabetes forest", "builtin": "diabetes", "target": "progression", "task": "regression", "kind": "random_forest", "shape": "split", "split_seed": 3, "stratify": "", "params": {"target": "progression", "task": "regression", "n_estimators": 15, "max_depth": 4, "min_samples_leaf": 2, "scale_numeric": False, "seed": 3}},
    {"name": "diabetes xgboost", "builtin": "diabetes", "target": "progression", "task": "regression", "kind": "xgboost", "shape": "split", "split_seed": 4, "stratify": "", "params": {"target": "progression", "task": "regression", "n_estimators": 30, "max_depth": 3, "learning_rate": 0.1, "scale_numeric": False, "seed": 4}},
    {"name": "iris select then tree", "builtin": "iris", "target": "species", "task": "classification", "kind": "tree", "shape": "select", "columns": ["petal length (cm)", "petal width (cm)", "species"], "split_seed": 0, "stratify": "species", "params": {"target": "species", "task": "classification", "max_depth": 4, "min_samples_leaf": 1, "scale_numeric": False, "seed": 0}},
    {"name": "iris normalise then knn", "builtin": "iris", "target": "species", "task": "classification", "kind": "knn", "shape": "normalise", "split_seed": 2, "stratify": "species", "params": {"target": "species", "task": "classification", "n_neighbors": 5, "weights": "uniform", "scale_numeric": True, "seed": 2}},
    {"name": "iris pca then knn", "builtin": "iris", "target": "species", "task": "classification", "kind": "knn", "shape": "pca", "split_seed": 4, "stratify": "species", "params": {"target": "species", "task": "classification", "n_neighbors": 5, "weights": "uniform", "scale_numeric": False, "seed": 4}},
    {"name": "iris kmeans", "builtin": "iris", "target": "species", "task": "clustering", "kind": "kmeans", "shape": "kmeans", "split_seed": 0, "stratify": "", "params": {"n_clusters": 3, "ignore_label": True, "scale_numeric": True, "seed": 1}},
]


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_graph_matches_regular_sklearn(case: dict) -> None:
    result = run_graph(_graph(case))
    assert result.nodes["model"].status == "ok", result.nodes["model"].error
    fitted = Store().model(result.run_id, "model")
    assert fitted is not None
    frame, columns, scale = _prepare_table(case)
    estimator = _regular_estimator(case, n_classes=frame[case["target"]].nunique())
    if case["kind"] == "kmeans":
        regular = _regular_pipeline(estimator, columns, scale)
        regular.fit(frame.loc[:, columns])
        got = float(fitted.pipeline.named_steps["model"].inertia_)
        want = float(regular.named_steps["model"].inertia_)
        assert got == pytest.approx(want, rel=1e-6, abs=1e-6)
        return
    train, test = _split(frame, case)
    encode = case["kind"] == "xgboost" and case["task"] == "classification"
    regular = _regular_pipeline(estimator, columns, scale)
    want = _predict_regular(regular, train, test, columns, case["target"], encode)
    raw = load_builtin(case["builtin"]).reset_index(drop=True)
    if case["shape"] == "select":
        raw = raw.loc[:, [column for column in raw.columns if column in case["columns"]]]
    if case["shape"] == "pca":
        got = fitted.predict_frame(test)
    else:
        _, raw_test = _split(raw, case)
        got = fitted.predict_frame(raw_test)
    if case["task"] == "regression":
        assert np.allclose(np.asarray(got, dtype=float), np.asarray(want, dtype=float), rtol=1e-5, atol=1e-5)
    else:
        assert np.array_equal(np.asarray(got).astype(str), np.asarray(want).astype(str))


def test_red_wine_quality_matches_regular_sklearn() -> None:
    """UCI red wine quality, read from the data folder, against a hand-written tree."""
    case = {
        "target": "quality",
        "task": "classification",
        "kind": "tree",
        "split_seed": 0,
        "stratify": "quality",
        "params": {
            "target": "quality",
            "task": "classification",
            "max_depth": 5,
            "min_samples_leaf": 2,
            "scale_numeric": False,
            "seed": 0,
        },
    }
    graph = GraphPayload(
        nodes=[
            NodePayload(
                id="data",
                type="data_source",
                params={"source": "library", "library_file": "winequality-red.csv"},
            ),
            NodePayload(
                id="split",
                type="split_rows",
                params={"test_size": 0.25, "shuffle": True, "seed": 0, "stratify": "quality"},
            ),
            NodePayload(id="model", type="tree", params=case["params"]),
        ],
        edges=[_edge("data", "split"), _edge("split", "model", "train")],
    )
    result = run_graph(graph)
    assert result.nodes["model"].status == "ok", result.nodes["model"].error
    fitted = Store().model(result.run_id, "model")
    assert fitted is not None
    frame = pd.read_csv(library_root() / "winequality-red.csv", sep=";")
    assert len(frame) == 1599
    assert list(frame.columns)[-1] == "quality"
    columns = [column for column in frame.columns if column != "quality"]
    train, test = _split(frame, case)
    regular = _regular_pipeline(_regular_estimator(case, n_classes=frame["quality"].nunique()), columns, scale=False)
    want = _predict_regular(regular, train, test, columns, "quality", encode=False)
    got = fitted.predict_frame(test)
    assert np.array_equal(np.asarray(got, dtype=float), np.asarray(want, dtype=float))
