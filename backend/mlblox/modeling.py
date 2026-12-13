"""Fit each classical model only after the target's task is legal, then predict with that fitted pipeline."""

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from mlblox.compat import TargetAssessment, assess_target, decision_note, resolve_task
from mlblox.errors import BlockError
from mlblox.params import as_bool, as_choice, as_float, as_int
from mlblox.preview import clean_float, json_cell
from mlblox.profile import profile_frame
from mlblox.settings import PARALLEL_ROWS, SVM_MAX_ROWS
from mlblox.tables import ScaleRecipe

_SCALE_DEFAULT = {
    "linear": True,
    "knn": True,
    "kmeans": True,
    "tree": False,
    "random_forest": False,
    "xgboost": False,
    "svm": True,
    "neural_net": True,
}
_DISTANCE_MODELS = {"linear", "knn", "svm", "neural_net"}
_ALGO = {
    ("linear", "classification"): "logistic regression",
    ("linear", "regression"): "a straight-line regression",
    ("knn", "classification"): "k-nearest neighbors as a classifier",
    ("knn", "regression"): "k-nearest neighbors as a regressor",
    ("tree", "classification"): "a classification tree",
    ("tree", "regression"): "a regression tree",
    ("random_forest", "classification"): "a random forest classifier",
    ("random_forest", "regression"): "a random forest regressor",
    ("xgboost", "classification"): "a gradient-boosted classifier",
    ("xgboost", "regression"): "a gradient-boosted regressor",
    ("svm", "classification"): "a support vector classifier",
    ("svm", "regression"): "a support vector regressor",
    ("neural_net", "classification"): "a neural net classifier",
    ("neural_net", "regression"): "a neural net regressor",
}


@dataclass
class FittedModel:
    pipeline: Any
    task: str
    target: str | None
    features: list[str]
    feature_kinds: dict[str, str]
    sample_row: dict[str, Any]
    estimator: str
    rows: int
    classes: list[Any]
    cluster_stats: dict[str, Any]
    scale: ScaleRecipe | None = None
    train_metrics: dict[str, Any] | None = None
    plane: dict[str, Any] | None = None

    def prepare_frame(self, frame: pd.DataFrame, incoming: ScaleRecipe | None) -> pd.DataFrame:
        missing = [column for column in self.features if column not in frame.columns]
        if missing:
            raise BlockError(
                "This table is missing features the model trained on: " + ", ".join(missing) + "."
            )
        subset = frame.loc[:, self.features].copy()
        for column, kind in self.feature_kinds.items():
            if kind == "numeric":
                subset[column] = pd.to_numeric(subset[column], errors="coerce")
            elif pd.api.types.is_datetime64_any_dtype(subset[column]):
                subset[column] = subset[column].astype("int64") / 1e9
        recipe = getattr(self, "scale", None)
        if recipe is not None:
            if incoming is None:
                subset = recipe.apply(subset)
            elif not recipe.accepts(incoming):
                raise BlockError(
                    "This table was normalised with a different scale than the model. "
                    "Connect rows from the same Normalise block."
                )
        elif incoming is not None:
            raise BlockError(
                "This model trained on raw features, but this table is normalised. Connect the raw table."
            )
        return subset

    def predict_frame(self, frame: pd.DataFrame, incoming: ScaleRecipe | None = None) -> pd.Series:
        prepared = self.prepare_frame(frame, incoming)
        predicted = self.pipeline.predict(prepared)
        restored = self._restore_target(predicted)
        return pd.Series(restored, index=frame.index)

    def predict_row(self, values: dict[str, Any]) -> dict[str, Any]:
        row: dict[str, Any] = {}
        for column in self.features:
            raw = values.get(column)
            if raw is None or raw == "":
                row[column] = np.nan
                continue
            if self.feature_kinds.get(column) == "numeric":
                try:
                    row[column] = float(raw)
                except (TypeError, ValueError) as exc:
                    raise BlockError(f"{column} should be a number.") from exc
            else:
                row[column] = raw
        frame = pd.DataFrame([row], columns=self.features)
        ready = self.prepare_frame(frame, None)
        predicted = self._restore_target(self.pipeline.predict(ready))[0]
        result: dict[str, Any] = {"prediction": json_cell(predicted), "task": self.task, "probabilities": None}
        estimator = self.pipeline.named_steps["model"]
        if hasattr(estimator, "predict_proba"):
            try:
                transformed = self.pipeline[:-1].transform(ready)
                probabilities = estimator.predict_proba(transformed)[0]
                labels = list(getattr(estimator, "classes_", []))
                result["probabilities"] = {
                    str(json_cell(label)): round(float(probability), 3)
                    for label, probability in zip(labels, probabilities, strict=True)
                }
            except Exception:
                result["probabilities"] = None
        return result

    def _restore_target(self, predicted: Any) -> Any:
        recipe = getattr(self, "scale", None)
        values = np.asarray(predicted)
        if self.task != "regression" or recipe is None or not self.target or recipe.stat(self.target) is None:
            return values
        restored = recipe.invert(pd.DataFrame({self.target: values.reshape(-1)}))
        return restored[self.target].to_numpy()


@dataclass
class TrainResult:
    model: FittedModel
    frame: pd.DataFrame | None
    notes: list[str]


class LabelRestoringClassifier(ClassifierMixin, BaseEstimator):
    """Fit on class indexes, but predict the original labels."""

    def __init__(self, estimator: Any):
        self.estimator = estimator

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        return tags

    def fit(self, X: Any, y: Any) -> "LabelRestoringClassifier":
        series = pd.Series(np.asarray(y)).reset_index(drop=True)
        self.encoder_ = LabelEncoder()
        encoded = self.encoder_.fit_transform(series.astype(str))
        self.estimator.fit(X, encoded)
        self._lookup: dict[str, Any] = {}
        for original in pd.unique(series):
            key = str(original)
            if isinstance(original, np.generic):
                original = original.item()
            self._lookup[key] = original
        return self

    def predict(self, X: Any) -> np.ndarray:
        encoded = np.asarray(self.estimator.predict(X)).astype(int)
        labels = self.encoder_.inverse_transform(encoded)
        return _restore_array([self._lookup[label] for label in labels])

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.estimator.predict_proba(X)

    @property
    def classes_(self) -> np.ndarray:
        return _restore_array([self._lookup[label] for label in self.encoder_.classes_])


def original_labels(values: pd.Series, target: str, recipe: ScaleRecipe) -> pd.Series:
    """Undo Normalise on a target, snapping back to whole numbers when the originals were whole."""
    restored = recipe.invert(pd.DataFrame({target: values}))[target].round(9)
    present = restored.dropna()
    if len(present) and np.allclose(present, np.round(present)):
        restored = restored.round()
        if not restored.isna().any():
            restored = restored.astype("int64")
    return restored


def train(
    kind: str, frame: pd.DataFrame, params: dict[str, Any], normalised: ScaleRecipe | None = None
) -> TrainResult:
    if kind == "kmeans":
        return _train_kmeans(frame, params, normalised)
    return _train_supervised(kind, frame, params, normalised)


def _train_supervised(
    kind: str, frame: pd.DataFrame, params: dict[str, Any], normalised: ScaleRecipe | None = None
) -> TrainResult:
    params = dict(params)
    target, target_notes = _choose_target(frame, params.get("target"))
    scaled_target = normalised is not None and normalised.stat(target) is not None
    labels = original_labels(frame[target], target, normalised) if scaled_target else frame[target]
    assessment = assess_target(target, labels)
    task = resolve_task(str(params.get("task") or "auto"), assessment)
    notes = [*target_notes, decision_note(str(params.get("task") or "auto"), task, assessment)]
    if task == "classification" and scaled_target:
        frame = frame.copy()
        frame[target] = labels
        notes.append(f"Normalise had rescaled {target}, so the model trains on its original classes.")
    notes.append(f"Fitted {_ALGO[(kind, task)]}.")
    features, target_values, prep_notes = _prepare_supervised(frame, target, task, as_bool(params, "drop_identifiers", True))
    notes.extend(prep_notes)
    _check_model_limits(kind, params, features, target_values, notes)
    scale, scale_notes = _scaling_choice(kind, features, params, normalised)
    notes.extend(scale_notes)
    preprocessor, prep_more = _preprocessor(features, scale)
    notes.extend(prep_more)
    estimator = _estimator(kind, task, params, len(features), int(target_values.nunique()))
    if task == "classification" and (kind == "xgboost" or not pd.api.types.is_numeric_dtype(target_values)):
        estimator = LabelRestoringClassifier(estimator)
    pipeline = Pipeline([("prepare", preprocessor), ("model", estimator)])
    _fit(pipeline, features, target_values, notes)
    model = _fitted(
        pipeline,
        task=task,
        target=target,
        features=features,
        estimator_name=kind,
        cluster_stats={},
        scale=normalised,
        target_values=target_values,
    )
    return TrainResult(model=model, frame=None, notes=notes)


def _train_kmeans(frame: pd.DataFrame, params: dict[str, Any], normalised: ScaleRecipe | None = None) -> TrainResult:
    notes = ["K-means groups rows. It does not classify or regress a target."]
    profile = profile_frame(frame)
    working = frame
    if as_bool(params, "ignore_label", True) and profile["suggested_target"]:
        guessed = str(profile["suggested_target"])
        if guessed in working.columns:
            labels = working[guessed]
            if normalised is not None and normalised.stat(guessed) is not None:
                labels = original_labels(labels, guessed, normalised)
            assessment = assess_target(guessed, labels)
            if not assessment.allow_regression:
                working = working.drop(columns=[guessed])
                notes.append(f"Left {guessed} out of the clustering. {assessment.reason}")
    features, prep_notes = _prepare_unsupervised(working, as_bool(params, "drop_identifiers", True))
    notes.extend(prep_notes)
    clusters = as_int(params, "n_clusters", 3, 2, 12)
    if clusters >= len(features):
        raise BlockError(f"Need more rows than clusters. This table has {len(features)} rows.")
    scale, scale_notes = _scaling_choice("kmeans", features, params, normalised)
    notes.extend(scale_notes)
    preprocessor, more = _preprocessor(features, scale)
    notes.extend(more)
    pipeline = Pipeline(
        [
            ("prepare", preprocessor),
            ("model", KMeans(n_clusters=clusters, n_init=10, random_state=as_int(params, "seed", 0, 0, 99999))),
        ]
    )
    _fit(pipeline, features, None, notes)
    labels = np.asarray(pipeline.predict(features)).astype(int)
    prepared = pipeline[:-1].transform(features)
    silhouette = _silhouette(np.asarray(prepared), labels)
    stats = {
        "inertia": clean_float(pipeline.named_steps["model"].inertia_),
        "silhouette": silhouette,
        "clusters": clusters,
    }
    if silhouette is None:
        notes.append("Could not measure how separated the clusters are.")
    annotated = frame.copy()
    column = "cluster" if "cluster" not in annotated.columns else "cluster_id"
    annotated[column] = pd.Series(labels, index=features.index).astype(int)
    notes.append(f"Found {clusters} clusters in {len(features)} rows.")
    model = _fitted(
        pipeline,
        task="clustering",
        target=None,
        features=features,
        estimator_name="kmeans",
        cluster_stats=stats,
        scale=normalised,
    )
    return TrainResult(model=model, frame=annotated, notes=notes)


def _scaling_choice(
    kind: str, features: pd.DataFrame, params: dict[str, Any], normalised: ScaleRecipe | None
) -> tuple[bool, list[str]]:
    if normalised is not None:
        notes = ["This table is already normalised, so the model does not scale it again."]
        raw_left = [
            str(column)
            for column in features.columns
            if pd.api.types.is_numeric_dtype(features[column]) and normalised.stat(str(column)) is None
        ]
        if raw_left:
            notes.append("These features were still raw: " + ", ".join(raw_left) + ".")
        return False, notes
    scale = as_bool(params, "scale_numeric", _SCALE_DEFAULT[kind])
    if kind in _DISTANCE_MODELS and not scale:
        return False, ["Numbers are not being scaled. A feature with a wider range can dominate this model."]
    return scale, []


def _choose_target(frame: pd.DataFrame, requested: object) -> tuple[str, list[str]]:
    names = [str(column) for column in frame.columns]
    if not names:
        raise BlockError("This table has no features.")
    if requested is not None and str(requested).strip():
        name = str(requested).strip()
        if name in frame.columns:
            return name, []
        last = names[-1]
        return last, [f"The target feature {name} is not in this table, so the last feature {last} was used."]
    profile = profile_frame(frame)
    guessed = profile["suggested_target"]
    if not guessed:
        last = names[-1]
        return last, [f"No target was chosen, so the last feature {last} was used."]
    return str(guessed), []


def _prepare_supervised(
    frame: pd.DataFrame, target: str, task: str, drop_identifiers: bool
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    notes: list[str] = []
    working = frame.copy()
    target_values = working[target]
    if task == "regression" and pd.api.types.is_datetime64_any_dtype(target_values):
        target_values = target_values.astype("int64") / 1e9
        notes.append(f"Converted {target} from dates to seconds.")
    missing_target = target_values.isna()
    if int(missing_target.sum()):
        notes.append(f"Ignored {int(missing_target.sum())} rows with an empty target.")
        working = working.loc[~missing_target].copy()
        target_values = target_values.loc[~missing_target]
    if len(working) < 4:
        raise BlockError("Need at least 4 rows with a target to train.")
    if task == "regression" and not pd.api.types.is_numeric_dtype(target_values):
        raise BlockError(f"{target} is not numeric, so regression cannot train on it.")
    if task == "classification":
        distinct = int(target_values.nunique())
        if distinct < 2:
            raise BlockError(f"{target} has only one class in the rows that remain.")
        if distinct > 30:
            raise BlockError(f"{target} has {distinct} classes. That is too many for these models.")
        counts = target_values.value_counts()
        once = [str(label) for label, count in counts.items() if count == 1]
        if once:
            notes.append(f"These classes appear only once: {', '.join(once[:3])}. The score will be unstable.")
        share = float(counts.max() / len(target_values))
        if share >= 0.85:
            notes.append(
                f"The class {counts.idxmax()} is {round(share * 100)}% of the rows. "
                "Accuracy can look strong while missing the rare class."
            )
    kept = _drop_bad_features(working, target, drop_identifiers, notes)
    features = kept.drop(columns=[target])
    features = _coerce_features(features, notes)
    features = features.replace([np.inf, -np.inf], np.nan)
    if features.shape[1] == 0:
        raise BlockError("No usable features left. The others were identifiers, copies of the target, or constants.")
    missing = int(features.isna().sum().sum())
    if missing:
        notes.append(f"Filled {missing} empty feature cells (median for numbers, most common value for categories).")
    return features, target_values, notes


def _prepare_unsupervised(frame: pd.DataFrame, drop_identifiers: bool) -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    if len(frame) < 4:
        raise BlockError("Need at least 4 rows to form clusters.")
    placeholder = "__mlblox_target__"
    working = frame.copy()
    working[placeholder] = 0
    kept = _drop_bad_features(working, placeholder, drop_identifiers, notes)
    features = kept.drop(columns=[placeholder])
    features = _coerce_features(features, notes)
    features = features.replace([np.inf, -np.inf], np.nan)
    if features.shape[1] == 0:
        raise BlockError("No usable features left to cluster. Identifiers and free text were left out.")
    return features, notes


def _drop_bad_features(frame: pd.DataFrame, target: str, drop_identifiers: bool, notes: list[str]) -> pd.DataFrame:
    profile = profile_frame(frame.drop(columns=[target]))
    drop: list[str] = []
    for column in profile["columns"]:
        name = str(column["name"])
        if column["kind"] == "identifier" and drop_identifiers:
            drop.append(name)
            notes.append(f"Left out {name} because it looks like an identifier.")
        elif column["kind"] == "text":
            drop.append(name)
            notes.append(f"Left out {name} because it is free text.")
        elif int(column["unique"]) <= 1:
            drop.append(name)
            notes.append(f"Left out {name} because it never changes.")
    target_values = frame[target]
    target_key = target_values.map(_cell_key)
    for name in frame.columns:
        if name == target or name in drop:
            continue
        if frame[name].map(_cell_key).equals(target_key):
            drop.append(name)
            notes.append(f"Left out {name} because it copies the target.")
            continue
        if _perfect_class_map(frame[name], target_values):
            drop.append(name)
            notes.append(f"Left out {name} because it identifies the target exactly.")
    if not drop:
        return frame
    return frame.drop(columns=drop)


def _perfect_class_map(feature: pd.Series, target: pd.Series) -> bool:
    feature_unique = int(feature.nunique(dropna=True))
    target_unique = int(target.nunique(dropna=True))
    # A measurement with a different value on most rows is not a class key,
    # even though each value happens to sit next to one target value.
    if feature_unique <= 1 or feature_unique > target_unique or feature_unique > 12:
        return False
    if float(feature.notna().mean()) < 0.9:
        return False
    paired = pd.DataFrame({"x": feature, "y": target}).dropna()
    if len(paired) < 4:
        return False
    return bool((paired.groupby("x")["y"].nunique() <= 1).all())


def _coerce_features(frame: pd.DataFrame, notes: list[str]) -> pd.DataFrame:
    output = frame.copy()
    for column in output.columns:
        if pd.api.types.is_bool_dtype(output[column]):
            output[column] = output[column].astype("float64")
        elif pd.api.types.is_datetime64_any_dtype(output[column]):
            output[column] = output[column].astype("int64") / 1e9
            notes.append(f"Converted {column} from dates to seconds.")
    return output


def _preprocessor(features: pd.DataFrame, scale: bool) -> tuple[ColumnTransformer, list[str]]:
    notes: list[str] = []
    numeric: list[str] = []
    one_hot: list[str] = []
    ordinal: list[str] = []
    for column in features.columns:
        series = features[column]
        if pd.api.types.is_numeric_dtype(series):
            numeric.append(str(column))
        elif int(series.nunique(dropna=True)) > 30:
            ordinal.append(str(column))
        else:
            one_hot.append(str(column))
    if scale and not numeric and (one_hot or ordinal):
        notes.append("There were no numeric features to scale. Categories are still encoded.")
    transformers = []
    if numeric:
        steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scale", StandardScaler()))
        transformers.append(("num", Pipeline(steps), numeric))
    if one_hot:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                one_hot,
            )
        )
    if ordinal:
        transformers.append(
            (
                "ord",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "encode",
                            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                        ),
                    ]
                ),
                ordinal,
            )
        )
        notes.append("Encoded as ranks because they have many categories: " + ", ".join(ordinal) + ".")
    if not transformers:
        raise BlockError("There are no usable features to train on.")
    return ColumnTransformer(transformers, verbose_feature_names_out=False), notes


def _estimator(kind: str, task: str, params: dict[str, Any], rows: int, n_classes: int) -> Any:
    if task not in {"classification", "regression"}:
        raise BlockError("This model needs a classification or regression task.")
    seed = as_int(params, "seed", 0, 0, 99999)
    jobs = -1 if rows >= PARALLEL_ROWS else 1
    if kind == "linear":
        if task == "regression":
            return LinearRegression(fit_intercept=as_bool(params, "fit_intercept", True))
        return LogisticRegression(
            C=as_float(params, "C", 1.0, 0.01, 100.0),
            fit_intercept=as_bool(params, "fit_intercept", True),
            max_iter=400,
            random_state=seed,
        )
    if kind == "knn":
        neighbors = as_int(params, "n_neighbors", 5, 1, 50)
        weights = as_choice(params, "weights", "uniform", ["uniform", "distance"])
        if task == "classification":
            return KNeighborsClassifier(n_neighbors=neighbors, weights=weights)
        return KNeighborsRegressor(n_neighbors=neighbors, weights=weights)
    if kind == "tree":
        depth = _depth(params, 4)
        leaf = as_int(params, "min_samples_leaf", 1, 1, 50)
        if task == "classification":
            return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=seed)
        return DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=seed)
    if kind == "random_forest":
        depth = _depth(params, 0)
        leaf = as_int(params, "min_samples_leaf", 1, 1, 20)
        trees = as_int(params, "n_estimators", 100, 10, 400)
        if task == "classification":
            return RandomForestClassifier(
                n_estimators=trees, max_depth=depth, min_samples_leaf=leaf, random_state=seed, n_jobs=jobs
            )
        return RandomForestRegressor(
            n_estimators=trees, max_depth=depth, min_samples_leaf=leaf, random_state=seed, n_jobs=jobs
        )
    if kind == "xgboost":
        common = {
            "n_estimators": as_int(params, "n_estimators", 80, 10, 400),
            "max_depth": as_int(params, "max_depth", 3, 1, 10),
            "learning_rate": as_float(params, "learning_rate", 0.1, 0.01, 0.5),
            "random_state": seed,
            "verbosity": 0,
            "n_jobs": jobs,
        }
        if task == "regression":
            return XGBRegressor(objective="reg:squarederror", **common)
        objective = "binary:logistic" if n_classes <= 2 else "multi:softprob"
        return XGBClassifier(objective=objective, **common)
    if kind == "svm":
        if rows > SVM_MAX_ROWS:
            raise BlockError(
                "SVM gets slow past a few thousand rows. Use a tree, a forest, or XGBoost on this table."
            )
        if task == "classification" and n_classes > 8:
            raise BlockError(
                f"SVM is a poor fit for {n_classes} classes. Use logistic regression, a tree, or a forest."
            )
        kernel = as_choice(params, "kernel", "rbf", ["rbf", "linear", "poly"])
        penalty = as_float(params, "C", 1.0, 0.01, 100.0)
        gamma = as_choice(params, "gamma", "scale", ["scale", "auto"])
        if task == "classification":
            return SVC(kernel=kernel, C=penalty, gamma=gamma, random_state=seed)
        return SVR(kernel=kernel, C=penalty, gamma=gamma)
    if kind == "neural_net":
        kwargs = {
            "hidden_layer_sizes": _layers(str(params.get("hidden_layers", "32,16"))),
            "activation": as_choice(params, "activation", "relu", ["relu", "tanh", "logistic"]),
            "learning_rate_init": as_float(params, "learning_rate", 0.001, 0.0001, 0.1),
            "max_iter": as_int(params, "max_iter", 200, 20, 500),
            "random_state": seed,
        }
        if task == "classification":
            return MLPClassifier(**kwargs)
        return MLPRegressor(**kwargs)
    raise BlockError(f"Unknown model {kind}.")


def _check_model_limits(
    kind: str, params: dict[str, Any], features: pd.DataFrame, target_values: pd.Series, notes: list[str]
) -> None:
    rows = len(features)
    if kind == "knn":
        neighbors = as_int(params, "n_neighbors", 5, 1, 50)
        if neighbors > rows:
            params["n_neighbors"] = rows
            notes.append(f"Lowered neighbors to {rows} because that is the size of the training table.")
        if features.shape[1] > rows:
            notes.append("There are more features than rows. Distance-based neighbors get less reliable.")
    if kind in {"tree", "random_forest"}:
        leaf = as_int(params, "min_samples_leaf", 1, 1, 50 if kind == "tree" else 20)
        if leaf > rows:
            raise BlockError("The minimum rows per leaf is larger than the training table.")
    if kind == "svm" and rows > SVM_MAX_ROWS:
        raise BlockError("SVM gets slow past a few thousand rows. Use a tree, a forest, or XGBoost on this table.")
    del target_values


def describe_training(kind: str, pipeline: Pipeline) -> list[str]:
    """One line per training fact, plus every neural-net epoch, for the run log."""
    model = pipeline.named_steps.get("model")
    if model is None:
        return []
    core = model.estimator if isinstance(model, LabelRestoringClassifier) else model
    title = {
        "linear": "Linear",
        "knn": "K nearest",
        "kmeans": "K-means",
        "tree": "Decision tree",
        "random_forest": "Random forest",
        "xgboost": "XGBoost",
        "svm": "SVM",
        "neural_net": "Neural net",
    }.get(kind, kind)
    if kind == "neural_net":
        curve = list(getattr(core, "loss_curve_", []) or [])
        used = int(getattr(core, "n_iter_", 0) or len(curve))
        lines = [f"{title} · {used} epochs"]
        lines.extend(f"epoch {index} · loss {float(loss):.4f}" for index, loss in enumerate(curve, start=1))
        return lines
    if kind == "knn":
        neighbors = getattr(core, "n_neighbors", None)
        weights = getattr(core, "weights", "uniform")
        return [f"{title} · no training loop · {neighbors} neighbors · {weights} weights"]
    if kind == "linear":
        iterations = getattr(core, "n_iter_", None)
        if iterations is None:
            return [f"{title} · one closed-form fit, no epochs"]
        return [f"{title} · {int(np.max(iterations))} iterations"]
    if kind == "tree":
        return [f"{title} · depth {int(core.get_depth())} · {int(core.get_n_leaves())} leaves"]
    if kind == "random_forest":
        return [f"{title} · {int(core.n_estimators)} trees"]
    if kind == "xgboost":
        rounds = int(getattr(core, "n_estimators", 0))
        rate = getattr(core, "learning_rate", None)
        rate_text = f" · learning rate {float(rate):.3f}" if rate is not None else ""
        return [f"{title} · {rounds} boosting rounds{rate_text}"]
    if kind == "svm":
        return [f"{title} · {getattr(core, 'kernel', '')} kernel · no epoch loop"]
    if kind == "kmeans":
        iterations = int(getattr(core, "n_iter_", 0))
        inertia = getattr(core, "inertia_", None)
        extra = f" · inertia {float(inertia):.2f}" if inertia is not None else ""
        return [f"{title} · {iterations} iterations{extra}"]
    return [title]


def _fit(pipeline: Pipeline, features: pd.DataFrame, target_values: pd.Series | None, notes: list[str]) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        if target_values is None:
            pipeline.fit(features)
        else:
            pipeline.fit(features, target_values)
    for item in caught:
        if issubclass(item.category, ConvergenceWarning):
            notes.append("Training stopped before it fully converged. Raise the iteration limit if the score looks weak.")
            break


def _fitted(
    pipeline: Pipeline,
    task: str,
    target: str | None,
    features: pd.DataFrame,
    estimator_name: str,
    cluster_stats: dict[str, Any],
    scale: ScaleRecipe | None = None,
    target_values: pd.Series | None = None,
) -> FittedModel:
    estimator = pipeline.named_steps["model"]
    classes = [json_cell(label) for label in list(getattr(estimator, "classes_", []))]
    kinds = {
        str(column): "numeric" if pd.api.types.is_numeric_dtype(features[column]) else "categorical"
        for column in features.columns
    }
    sample_frame = features.iloc[[0]] if len(features) else features
    if scale is not None and len(features):
        sample_frame = scale.invert(sample_frame)
    sample = {str(column): json_cell(sample_frame.iloc[0][column]) for column in features.columns} if len(features) else {}
    return FittedModel(
        pipeline=pipeline,
        task=task,
        target=target,
        features=[str(column) for column in features.columns],
        feature_kinds=kinds,
        sample_row=sample,
        estimator=estimator_name,
        rows=int(len(features)),
        classes=classes,
        cluster_stats=cluster_stats,
        scale=scale,
        plane=_training_plane(features, task, target, target_values, scale),
    )


def _training_plane(
    features: pd.DataFrame,
    task: str,
    target: str | None,
    target_values: pd.Series | None,
    scale: ScaleRecipe | None,
) -> dict[str, Any]:
    """Original-unit rows kept so a later plot can draw the training points and axis ranges."""
    view = features.copy()
    if scale is not None and len(view):
        view = scale.invert(view)
    if target and target_values is not None and target not in view.columns:
        values = target_values
        if task == "regression" and scale is not None and scale.stat(target) is not None:
            values = scale.invert(pd.DataFrame({target: target_values}))[target]
        view[target] = values.to_numpy()
    spans: dict[str, list[float]] = {}
    for column in view.columns:
        numeric = pd.to_numeric(view[column], errors="coerce")
        if int(numeric.notna().sum()) < 2:
            continue
        low = clean_float(numeric.min())
        high = clean_float(numeric.max())
        if low is None or high is None:
            continue
        spans[str(column)] = [low, high]
    sampled = view.sample(400, random_state=0) if len(view) > 400 else view
    columns = [str(column) for column in sampled.columns]
    rows = [[json_cell(value) for value in row] for row in sampled.itertuples(index=False, name=None)]
    return {"columns": columns, "rows": rows, "spans": spans}


def _depth(params: dict[str, Any], default: int) -> int | None:
    depth = as_int(params, "max_depth", default, 0, 30)
    if depth == 0:
        return None
    return depth


def _layers(text: str) -> tuple[int, ...]:
    parts = [part.strip() for part in text.replace(" ", "").split(",") if part.strip()]
    if not parts:
        raise BlockError("Hidden layers should look like 32,16.")
    layers: list[int] = []
    for part in parts:
        try:
            value = int(part)
        except ValueError as exc:
            raise BlockError("Hidden layers should be whole numbers, for example 32,16.") from exc
        if value < 1 or value > 256:
            raise BlockError("Each hidden layer should be between 1 and 256 units.")
        layers.append(value)
    if len(layers) > 4:
        raise BlockError("Use up to 4 hidden layers.")
    return tuple(layers)


def _cell_key(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value)


def _restore_array(values: list[Any]) -> np.ndarray:
    if values and all(isinstance(value, (int, np.integer)) and not isinstance(value, bool) for value in values):
        return np.asarray(values, dtype=int)
    if values and all(isinstance(value, (float, np.floating)) and not isinstance(value, bool) for value in values):
        return np.asarray(values, dtype=float)
    return np.asarray(values, dtype=object)


def _silhouette(matrix: np.ndarray, labels: np.ndarray) -> float | None:
    if len(set(labels.tolist())) < 2 or len(labels) < 3:
        return None
    try:
        if len(labels) > 2000:
            pick = np.random.default_rng(0).choice(len(labels), 2000, replace=False)
            matrix = matrix[pick]
            labels = labels[pick]
        return clean_float(silhouette_score(matrix, labels))
    except Exception:
        return None


def assessment_for(frame: pd.DataFrame, target: str) -> TargetAssessment:
    return assess_target(target, frame[target])
