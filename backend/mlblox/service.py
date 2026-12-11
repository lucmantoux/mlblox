"""Turn uploads, queries, graph runs, and predictions into the responses the API returns."""

from mlblox.builtins import BUILTINS, load_builtin
from mlblox.catalog import catalog
from mlblox.engine import run_graph
from mlblox.errors import UserDataError
from mlblox.ingest import ingest_file, reparse_sheet, run_select
from mlblox.library import list_library, load_library
from mlblox.modeling import FittedModel
from mlblox.preview import plot_frame, table_preview
from mlblox.profile import profile_frame
from mlblox.surface import draw_surface
from mlblox.schemas import (
    BuiltinInfo,
    BuiltinResponse,
    CatalogResponse,
    DatasetResponse,
    GraphPayload,
    PredictRequest,
    PredictResponse,
    PlotModel,
    ProfileModel,
    LibraryFile,
    LibraryResponse,
    QueryRequest,
    QueryResponse,
    RunResponse,
    SheetRequest,
    SurfaceRequest,
    SurfaceResponse,
    TablePreview,
)
from mlblox.store import Store


def get_catalog() -> CatalogResponse:
    return catalog()


def list_builtins() -> list[BuiltinInfo]:
    return [BuiltinInfo(name=name, label=spec["label"], blurb=spec["blurb"]) for name, spec in BUILTINS.items()]


def builtin_dataset(name: str) -> BuiltinResponse:
    spec = BUILTINS.get(name)
    if spec is None:
        known = ", ".join(BUILTINS)
        raise UserDataError(f"Unknown sample dataset {name}. Choose one of: {known}.")
    frame = load_builtin(name)
    return BuiltinResponse(
        name=name,
        label=str(spec["label"]),
        blurb=str(spec["blurb"]),
        profile=ProfileModel.model_validate(profile_frame(frame)),
        preview=TablePreview.model_validate(table_preview(frame)),
        plot=PlotModel.model_validate(plot_frame(frame)),
    )


def library_files() -> list[LibraryFile]:
    return [LibraryFile.model_validate(item) for item in list_library()]


def library_dataset(name: str, sheet: str | None = None, query: str = "") -> LibraryResponse:
    frame, warnings, loaded = load_library(name, sheet, query)
    kind = "sqlite" if loaded.kind == "sqlite" else "table"
    return LibraryResponse(
        name=name,
        kind=kind,
        profile=ProfileModel.model_validate(profile_frame(frame)),
        preview=TablePreview.model_validate(table_preview(frame)),
        plot=PlotModel.model_validate(plot_frame(frame)),
        sheets=loaded.sheets,
        tables=loaded.tables,
        warnings=warnings,
    )


def upload_file(filename: str, content: bytes, store: Store | None = None) -> DatasetResponse:
    store = store or Store()
    loaded = ingest_file(filename or "upload", content)
    if loaded.frame is None or loaded.database is None and loaded.kind == "sqlite":
        raise UserDataError("Could not read a table from this file.")
    if loaded.kind == "sqlite":
        if loaded.database is None or loaded.frame is None:
            raise UserDataError("Could not read a table from this database.")
        dataset_id = store.save_database(filename or "database.sqlite", loaded.database, loaded.tables, loaded.warnings)
    else:
        if loaded.frame is None:
            raise UserDataError("Could not read a table from this file.")
        dataset_id = store.save_table(
            filename or "upload",
            content,
            loaded.frame,
            loaded.warnings,
            loaded.sheets,
            loaded.sheet,
        )
    return _dataset(dataset_id, filename or "upload", loaded.kind, loaded.frame, loaded.sheets, loaded.tables, loaded.warnings)


def change_sheet(dataset_id: str, body: SheetRequest, store: Store | None = None) -> DatasetResponse:
    store = store or Store()
    meta = store.meta(dataset_id)
    if not meta.get("sheets"):
        raise UserDataError("This file has no sheets.")
    loaded = reparse_sheet(str(meta["filename"]), store.raw(dataset_id), body.sheet)
    if loaded.frame is None:
        raise UserDataError("That sheet has no table.")
    store.replace_frame(dataset_id, loaded.frame, body.sheet, loaded.warnings)
    return _dataset(
        dataset_id,
        str(meta["filename"]),
        "table",
        loaded.frame,
        loaded.sheets,
        [],
        loaded.warnings,
    )


def preview_query(dataset_id: str, body: QueryRequest, store: Store | None = None) -> QueryResponse:
    store = store or Store()
    meta = store.meta(dataset_id)
    if meta.get("kind") != "sqlite":
        raise UserDataError("SQL queries run on a SQLite database.")
    result = run_select(store.database_path(dataset_id), body.query)
    return QueryResponse(
        profile=ProfileModel.model_validate(profile_frame(result.frame)),
        preview=TablePreview.model_validate(table_preview(result.frame)),
        plot=PlotModel.model_validate(plot_frame(result.frame)),
        warnings=result.warnings,
    )


def execute(graph: GraphPayload, store: Store | None = None) -> RunResponse:
    return run_graph(graph, store or Store())


def surface(body: SurfaceRequest, store: Store | None = None) -> SurfaceResponse:
    store = store or Store()
    model = store.model(body.run_id, body.node_id)
    if not isinstance(model, FittedModel):
        raise UserDataError("That block has no trained model. Run the graph again.")
    return SurfaceResponse.model_validate(draw_surface(model, body.x, body.y))


def predict(body: PredictRequest, store: Store | None = None) -> PredictResponse:
    store = store or Store()
    model = store.model(body.run_id, body.node_id)
    if not isinstance(model, FittedModel):
        raise UserDataError("That block has no trained model. Run the graph again.")
    if model.task == "clustering" and not model.features:
        raise UserDataError("This cluster model has no features to score a new row.")
    result = model.predict_row(body.values)
    probabilities = result.get("probabilities")
    if probabilities is not None:
        probabilities = {str(label): float(value) for label, value in probabilities.items()}
    return PredictResponse(task=str(result["task"]), prediction=result.get("prediction"), probabilities=probabilities)


def _dataset(
    dataset_id: str,
    filename: str,
    kind: str,
    frame,
    sheets: list[str],
    tables: list[str],
    warnings: list[str],
) -> DatasetResponse:
    stored_kind = "sqlite" if kind == "sqlite" else "table"
    return DatasetResponse(
        dataset_id=dataset_id,
        filename=filename,
        kind=stored_kind,
        profile=ProfileModel.model_validate(profile_frame(frame)),
        preview=TablePreview.model_validate(table_preview(frame)),
        plot=PlotModel.model_validate(plot_frame(frame)),
        sheets=sheets,
        tables=tables,
        warnings=warnings,
    )
