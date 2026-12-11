"""Run a block graph in dependency order and return each block's preview, notes, and errors."""

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from mlblox.builtins import load_builtin
from mlblox.catalog import BY_TYPE
from mlblox.compat import assess_target
from mlblox.errors import BlockError, GraphError, UserDataError
from mlblox.ingest import quote_ident, run_select
from mlblox.library import load_library
from mlblox.modeling import FittedModel, describe_training, train
from mlblox.params import as_bool, as_choice, as_float, as_int, as_str_list
from mlblox.preview import clean_float, plot_frame, quick_schema, table_preview
from mlblox.profile import profile_frame
from mlblox.tables import ScaleRecipe, ScaleStat, Table, as_table
from mlblox.schemas import (
    ColumnSchema,
    EdgePayload,
    GraphPayload,
    NodePayload,
    NodeResult,
    NodeView,
    RunResponse,
    TablePreview,
)
from mlblox.scoring import remember_training, score_model
from mlblox.store import Store

logger = logging.getLogger("mlblox")

_MODEL_KINDS = ("linear", "knn", "kmeans", "tree", "random_forest", "xgboost", "svm", "neural_net")


@dataclass
class Outputs:
    ports: dict[str, Any]
    notes: list[str] = field(default_factory=list)
    view: dict[str, Any] | None = None
    data_state: str | None = None


def run_graph(graph: GraphPayload, store: Store | None = None) -> RunResponse:
    store = store or Store()
    if not graph.nodes:
        raise GraphError("Add a block before running.")
    if len(graph.nodes) > 60:
        raise GraphError("This canvas has more than 60 blocks.")
    nodes = {node.id: node for node in graph.nodes}
    if len(nodes) != len(graph.nodes):
        raise GraphError("Two blocks share an id.")
    for node in graph.nodes:
        if node.type not in BY_TYPE:
            raise GraphError(f"Unknown block {node.type}.")
    incoming, order = _validate(graph, nodes)
    values: dict[tuple[str, str], Any] = {}
    results: dict[str, NodeResult] = {}
    models: dict[str, FittedModel] = {}
    failed: set[str] = set()
    for node_id in order:
        node = nodes[node_id]
        spec = BY_TYPE[node.type]
        gathered, problem = _gather(node_id, spec, incoming, values, failed, nodes)
        if problem:
            results[node_id] = _stopped("blocked" if "earlier block" in problem else "error", problem)
            failed.add(node_id)
            continue
        try:
            outputs = HANDLERS[node.type](node.params, gathered, store)
        except BlockError as exc:
            results[node_id] = _stopped("error", str(exc))
            failed.add(node_id)
            continue
        except UserDataError as exc:
            results[node_id] = _stopped("error", str(exc))
            failed.add(node_id)
            continue
        except Exception as exc:
            logger.exception("Block %s failed", node.type)
            message = str(exc).strip() or "This block hit an unexpected error."
            results[node_id] = _stopped("error", message[:400])
            failed.add(node_id)
            continue
        for port, value in outputs.ports.items():
            values[(node_id, port)] = value
        trained = outputs.ports.get("model")
        if isinstance(trained, FittedModel):
            models[node_id] = trained
        results[node_id] = _render(outputs)
    run_id = store.save_run(models) if models else None
    log: list[str] = []
    for node_id in order:
        trained = models.get(node_id)
        if trained is not None:
            log.extend(describe_training(nodes[node_id].type, trained.pipeline))
            continue
        if nodes[node_id].type == "pca" and results[node_id].status == "ok":
            spread = next((note for note in results[node_id].notes if "spread" in note), "")
            if spread:
                log.append(f"PCA · {spread}")
    return RunResponse(run_id=run_id, nodes=results, log=log)


def _validate(graph: GraphPayload, nodes: dict[str, NodePayload]) -> tuple[dict[str, dict[str, EdgePayload]], list[str]]:
    incoming: dict[str, dict[str, EdgePayload]] = {node_id: {} for node_id in nodes}
    for edge in graph.edges:
        if edge.source not in nodes or edge.target not in nodes:
            raise GraphError("A wire points at a missing block.")
        if edge.source == edge.target:
            raise GraphError("A block cannot connect to itself.")
        source = BY_TYPE[nodes[edge.source].type]
        target = BY_TYPE[nodes[edge.target].type]
        source_port = _find_port(source.outputs, edge.source_port)
        target_port = _find_port(target.inputs, edge.target_port)
        if source_port.dtype != target_port.dtype:
            raise GraphError(
                f"Cannot connect {source_port.label} ({source_port.dtype}) to {target_port.label} ({target_port.dtype})."
            )
        if edge.target_port in incoming[edge.target]:
            raise GraphError(f"{target.label} already has something connected to {target_port.label}.")
        incoming[edge.target][edge.target_port] = edge
    return incoming, _topo([node.id for node in graph.nodes], graph.edges)


def _find_port(ports: list[Any], name: str) -> Any:
    for port in ports:
        if port.name == name:
            return port
    raise GraphError(f"Unknown port {name}.")


def _topo(node_ids: list[str], edges: list[EdgePayload]) -> list[str]:
    indegree = {node_id: 0 for node_id in node_ids}
    children: dict[str, list[str]] = {node_id: [] for node_id in node_ids}
    for edge in edges:
        indegree[edge.target] += 1
        children[edge.source].append(edge.target)
    queue = [node_id for node_id in node_ids if indegree[node_id] == 0]
    order: list[str] = []
    while queue:
        current = queue.pop(0)
        order.append(current)
        for child in children[current]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if len(order) != len(node_ids):
        raise GraphError("The graph has a loop. Blocks must flow forward.")
    return order


def _gather(
    node_id: str,
    spec: Any,
    incoming: dict[str, dict[str, EdgePayload]],
    values: dict[tuple[str, str], Any],
    failed: set[str],
    nodes: dict[str, NodePayload],
) -> tuple[dict[str, Any], str]:
    inputs: dict[str, Any] = {}
    for port in spec.inputs:
        edge = incoming[node_id].get(port.name)
        if edge is None:
            if port.required:
                return {}, f"Connect a {port.dtype} to {port.label}."
            continue
        if edge.source in failed:
            return {}, "An earlier block did not finish, so this one was skipped."
        key = (edge.source, edge.source_port)
        if key not in values:
            label = _find_port(BY_TYPE[nodes[edge.source].type].outputs, edge.source_port).label
            return {}, f"{label} did not produce a table. Check the block it comes from."
        inputs[port.name] = values[key]
    return inputs, ""


def _render(outputs: Outputs) -> NodeResult:
    previews: dict[str, TablePreview] = {}
    schemas: dict[str, list[ColumnSchema]] = {}
    states: list[str] = []
    for name, value in outputs.ports.items():
        frame = _frame(value)
        if frame is None:
            continue
        if isinstance(value, Table):
            states.append(value.state)
        previews[name] = TablePreview.model_validate(table_preview(frame))
        schemas[name] = [ColumnSchema.model_validate(column) for column in quick_schema(frame)]
    data_state = states[0] if states and all(item == states[0] for item in states) else outputs.data_state
    view = NodeView.model_validate(outputs.view) if outputs.view else None
    return NodeResult(
        status="ok", notes=outputs.notes, previews=previews, schemas=schemas, view=view, data_state=data_state
    )


def _frame(value: Any) -> pd.DataFrame | None:
    if isinstance(value, Table):
        return value.frame
    if isinstance(value, pd.DataFrame):
        return value
    return None


def _stopped(status: str, message: str) -> NodeResult:
    if status not in {"error", "blocked"}:
        status = "error"
    return NodeResult(status=status, error=message, notes=[])


def _run_data(params: dict[str, Any], inputs: dict[str, Any], store: Store) -> Outputs:
    del inputs
    source = as_choice(params, "source", "builtin", ["builtin", "library", "file", "sql"])
    warnings: list[str] = []
    if source == "builtin":
        frame = load_builtin(as_choice(params, "builtin", "iris", ["iris", "wine", "breast_cancer", "diabetes"]))
    elif source == "library":
        name = str(params.get("library_file") or "").strip()
        if not name:
            raise BlockError("Choose a file from the data folder.")
        sheet = str(params.get("sheet") or "").strip() or None
        frame, warnings, _loaded = load_library(name, sheet, str(params.get("query") or ""))
    elif source == "file":
        dataset_id = str(params.get("dataset_id") or "")
        if not dataset_id:
            raise BlockError("Upload a file on this block first.")
        meta = store.meta(dataset_id)
        if meta["kind"] != "table":
            raise BlockError("This upload is a database. Switch the source to SQL.")
        frame = store.frame(dataset_id)
        warnings = list(meta.get("warnings") or [])
    else:
        dataset_id = str(params.get("dataset_id") or "")
        if not dataset_id:
            raise BlockError("Upload a SQLite database or a SQL script first.")
        meta = store.meta(dataset_id)
        if meta["kind"] != "sqlite":
            raise BlockError("SQL queries need a SQLite database. This upload is already a table.")
        query = str(params.get("query") or "").strip()
        if not query:
            tables = list(meta.get("tables") or [])
            if not tables:
                raise BlockError("This database has no tables.")
            query = f"SELECT * FROM {quote_ident(tables[0])}"
        result = run_select(store.database_path(dataset_id), query)
        frame = result.frame
        warnings = result.warnings
    profile = profile_frame(frame)
    notes = list(dict.fromkeys([*warnings, *profile["warnings"]]))
    return Outputs({"data": Table(frame)}, notes, {"profile": profile, "plot": plot_frame(frame)})


def _run_normalize(params: dict[str, Any], inputs: dict[str, Any], store: Store) -> Outputs:
    del store
    table = as_table(inputs["data"])
    if table.scale is not None:
        raise BlockError("This table is already normalised. Scale it only once.")
    method = as_choice(params, "method", "standard", ["standard", "minmax", "robust"])
    chosen = as_str_list(params, "columns")
    scaler, used, notes = _fit_scaler(table.frame, chosen, method)
    recipe = _recipe(table.frame, scaler, used, method)
    scaled = Table(_apply_scaler(table.frame, scaler, used), recipe)
    notes.append("The table is now normalised. A model trained on it applies this scale to raw rows, including a row you type.")
    return Outputs({"data": scaled}, notes, {"scale": recipe.view(len(table.frame))})


def _fit_scaler(frame: pd.DataFrame, columns: list[str], method: str) -> tuple[Pipeline, list[str], list[str]]:
    numeric = [str(column) for column in frame.columns if pd.api.types.is_numeric_dtype(frame[column])]
    notes: list[str] = []
    if columns:
        missing = [column for column in columns if column not in frame.columns]
        if missing:
            raise BlockError("Missing features: " + ", ".join(missing) + ".")
        used = [column for column in columns if column in numeric]
        skipped = [column for column in columns if column not in numeric]
        if skipped:
            notes.append("Skipped non-numeric features: " + ", ".join(skipped) + ".")
    else:
        used = numeric
    if not used:
        raise BlockError("There are no numeric features to scale.")
    scaler: Any
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        scaler = RobustScaler()
    pipeline = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", scaler)])
    pipeline.fit(frame.loc[:, used])
    if bool(frame.loc[:, used].isna().any().any()):
        notes.append("Empty numeric cells were filled with the median before scaling.")
    return pipeline, used, notes


def _recipe(frame: pd.DataFrame, pipeline: Pipeline, columns: list[str], method: str) -> ScaleRecipe:
    matrix = pipeline.named_steps["impute"].transform(frame.loc[:, columns])
    learned = pd.DataFrame(matrix, columns=columns)
    scaler = pipeline.named_steps["scale"]
    stats: list[ScaleStat] = []
    for index, name in enumerate(columns):
        mean = clean_float(float(learned[name].mean()))
        std = clean_float(float(learned[name].std(ddof=0)))
        if method == "standard":
            spread = float(scaler.scale_[index])
            if not np.isfinite(spread) or spread == 0:
                spread = 1.0
            center = float(scaler.mean_[index])
            multiply, add = 1.0 / spread, -center / spread
        elif method == "minmax":
            multiply = float(scaler.scale_[index])
            add = float(scaler.min_[index])
            center = float(scaler.data_min_[index])
            if not np.isfinite(multiply):
                multiply = 0.0
        else:
            spread = float(scaler.scale_[index])
            if not np.isfinite(spread) or spread == 0:
                spread = 1.0
            center = float(scaler.center_[index])
            multiply, add = 1.0 / spread, -center / spread
        stats.append(ScaleStat(str(name), mean, std, multiply, add, center))
    return ScaleRecipe(method, tuple(stats))


def _apply_scaler(frame: pd.DataFrame, pipeline: Pipeline, columns: list[str]) -> pd.DataFrame:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise BlockError("The table is missing features the scaler learned: " + ", ".join(missing) + ".")
    output = frame.copy()
    output[columns] = pipeline.transform(frame.loc[:, columns])
    return output


def _run_split(params: dict[str, Any], inputs: dict[str, Any], store: Store) -> Outputs:
    del store
    table = as_table(inputs["data"])
    frame = table.frame
    test_size = as_float(params, "test_size", 0.25, 0.05, 0.5)
    shuffle = as_bool(params, "shuffle", True)
    seed = as_int(params, "seed", 0, 0, 99999)
    column = str(params.get("stratify") or "").strip()
    notes: list[str] = []
    stratify = None
    if column and column not in frame.columns:
        notes.append(f"Did not stratify on {column}: that feature is not in this table.")
        column = ""
    if column:
        assessment = assess_target(column, frame[column])
        if not assessment.allow_classification:
            notes.append(f"Did not stratify on {column}. {assessment.reason}")
        elif not shuffle:
            notes.append("Stratify needs a shuffle, so the rows were shuffled.")
            shuffle = True
            stratify = frame[column]
        else:
            counts = frame[column].value_counts(dropna=False)
            if bool((counts < 2).any()):
                notes.append(f"Did not stratify on {column} because a class has fewer than 2 rows.")
            else:
                stratify = frame[column]
    random_state = seed if shuffle else None
    try:
        train, test = train_test_split(
            frame, test_size=test_size, shuffle=shuffle, random_state=random_state, stratify=stratify
        )
    except ValueError as exc:
        if stratify is not None:
            train, test = train_test_split(frame, test_size=test_size, shuffle=True, random_state=seed)
            notes.append("Could not keep the class mix, so the split was shuffled without it.")
        else:
            raise BlockError(f"Could not split the table: {exc}") from exc
    notes.append(f"{len(train)} training rows, {len(test)} test rows.")
    return Outputs(
        {
            "train": Table(train.reset_index(drop=True), table.scale),
            "test": Table(test.reset_index(drop=True), table.scale),
        },
        notes,
        None,
    )


def _run_pca(params: dict[str, Any], inputs: dict[str, Any], store: Store) -> Outputs:
    del store
    table = as_table(inputs["data"])
    frame = table.frame.reset_index(drop=True)
    if frame.empty or len(frame.columns) == 0:
        raise BlockError("PCA needs a table with features.")
    keep_last = as_bool(params, "keep_last", True)
    requested = as_int(params, "components", 2, 1, 10)
    notes: list[str] = []
    held_name: str | None = None
    working = frame
    if keep_last:
        held_name = str(frame.columns[-1])
        working = frame.drop(columns=[held_name])
        notes.append(f"Left {held_name} unchanged so a model can use it as the target.")
    numeric = [
        str(column)
        for column in working.columns
        if pd.api.types.is_numeric_dtype(working[column]) and not pd.api.types.is_bool_dtype(working[column])
    ]
    others = [str(column) for column in working.columns if str(column) not in set(numeric)]
    if not numeric:
        raise BlockError("PCA needs at least one numeric feature besides the feature left unchanged.")
    components = min(requested, len(numeric), len(frame))
    if components < 1:
        raise BlockError("PCA needs at least one row and one numeric feature.")
    if components < requested:
        notes.append(f"Asked for {requested} components, but this table only supports {components}.")
    pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=components)),
        ]
    )
    projected = pipe.fit_transform(working.loc[:, numeric])
    ratio = pipe.named_steps["pca"].explained_variance_ratio_
    names = [f"PC{index}" for index in range(1, components + 1)]
    output = pd.DataFrame(projected, columns=names)
    for column in others:
        output[column] = working[column].to_numpy()
    if held_name is not None:
        output[held_name] = frame[held_name].to_numpy()
    shares = ", ".join(f"{name} {float(share):.0%}" for name, share in zip(names, ratio, strict=True))
    notes.append(f"{components} components keep {float(ratio.sum()):.0%} of the spread ({shares}).")
    notes.append("The numeric features were standardised before the components were found.")
    return Outputs({"data": Table(output, None)}, notes, None)


def _run_select_columns(params: dict[str, Any], inputs: dict[str, Any], store: Store) -> Outputs:
    del store
    table = as_table(inputs["data"])
    frame = table.frame
    columns = as_str_list(params, "columns")
    mode = as_choice(params, "mode", "keep", ["keep", "drop"])
    notes: list[str] = []
    if not columns:
        return Outputs({"data": table}, ["No features were chosen, so every feature was kept."], None)
    present = [column for column in columns if column in frame.columns]
    missing = [column for column in columns if column not in frame.columns]
    if not present:
        return Outputs({"data": table}, ["Those features are not in this table, so every feature was kept."], None)
    if missing:
        notes.append("Left out features that are not in this table: " + ", ".join(missing) + ".")
    if mode == "drop":
        keep = [column for column in frame.columns if column not in set(present)]
    else:
        keep = present
    if not keep:
        raise BlockError("That selection would remove every feature.")
    kept = [str(column) for column in keep]
    recipe = table.scale.subset(kept) if table.scale is not None else None
    notes.append(f"Kept {len(keep)} features.")
    return Outputs({"data": Table(frame.loc[:, keep].copy(), recipe)}, notes, None)


def _run_stack(params: dict[str, Any], inputs: dict[str, Any], store: Store) -> Outputs:
    del params, store
    top = as_table(inputs["top"])
    bottom = as_table(inputs["bottom"])
    if (top.scale is None and bottom.scale is not None) or (top.scale is not None and bottom.scale is None):
        raise BlockError("One table is normalised and the other is raw. Normalise both, or stack only raw tables.")
    if top.scale is not None and bottom.scale is not None and not top.scale.same(bottom.scale):
        raise BlockError("These tables were normalised differently. Use the same Normalise block for both.")
    stacked = pd.concat([top.frame, bottom.frame], ignore_index=True, sort=False)
    notes = [f"Stacked into {len(stacked)} rows and {stacked.shape[1]} features."]
    shared = [column for column in top.frame.columns if column in set(bottom.frame.columns)]
    mismatched = [
        column for column in shared if str(top.frame[column].dtype) != str(bottom.frame[column].dtype)
    ]
    if mismatched:
        notes.append("Some shared features have different kinds of values: " + ", ".join(mismatched[:4]) + ".")
    only_one_side = [column for column in top.frame.columns if column not in bottom.frame.columns] or [
        column for column in bottom.frame.columns if column not in top.frame.columns
    ]
    if only_one_side:
        notes.append("Some features exist on only one side, so the other side is empty there.")
    if top.scale is not None:
        notes.append("Both tables were normalised the same way, so the stack stays normalised.")
    return Outputs({"data": Table(stacked, top.scale)}, notes, None)


def _run_model(kind: str):
    def run(params: dict[str, Any], inputs: dict[str, Any], store: Store) -> Outputs:
        del store
        table = as_table(inputs["data"])
        result = train(kind, table.frame, params, table.scale)
        remember_training(result.model, table)
        ports: dict[str, Any] = {"model": result.model}
        if result.frame is not None:
            recipe = table.scale.subset([str(column) for column in result.frame.columns]) if table.scale else None
            ports["data"] = Table(result.frame, recipe)
        return Outputs(ports, result.notes, {"model": _model_view(result.model)}, data_state=table.state)

    return run


def _run_metrics(params: dict[str, Any], inputs: dict[str, Any], store: Store) -> Outputs:
    del params, store
    table = as_table(inputs["data"]) if "data" in inputs else None
    view, notes = score_model(inputs["model"], table)
    state = table.state if table is not None else None
    return Outputs({}, notes, {"metrics": view}, data_state=state)


def _run_predict(params: dict[str, Any], inputs: dict[str, Any], store: Store) -> Outputs:
    del params, store
    model: FittedModel = inputs["model"]
    notes = ["Type each feature below. The list is what this model was trained on."]
    if getattr(model, "scale", None) is not None:
        notes.append("The numbers you type are normalised the same way as training.")
    return Outputs({"model": model}, notes, {"model": _model_view(model)})


def _model_view(model: FittedModel) -> dict[str, Any]:
    return {
        "task": model.task,
        "target": model.target,
        "rows": model.rows,
        "features": model.features,
        "feature_kinds": model.feature_kinds,
        "sample_row": model.sample_row,
        "estimator": model.estimator,
        "classes": model.classes,
        "data_state": "normalised" if getattr(model, "scale", None) else "raw",
    }


HANDLERS = {
    "data_source": _run_data,
    "normalize": _run_normalize,
    "pca": _run_pca,
    "split_rows": _run_split,
    "select_columns": _run_select_columns,
    "stack_rows": _run_stack,
    "metrics": _run_metrics,
    "predict": _run_predict,
    **{kind: _run_model(kind) for kind in _MODEL_KINDS},
}
