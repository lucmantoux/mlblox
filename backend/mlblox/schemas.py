"""Pydantic shapes for the catalog, uploaded data, graph runs, and predictions shared with the canvas."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ColumnSchema(BaseModel):
    name: str
    kind: str
    unique: int | None = None


class TablePreview(BaseModel):
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    column_count: int


class PlotModel(BaseModel):
    numeric: list[str]
    color: str | None = None
    rows: list[list[Any]]
    row_count: int
    sampled: bool = False


class ColumnProfileModel(BaseModel):
    name: str
    kind: str
    dtype: str
    missing: int
    unique: int
    samples: list[str]
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None


class ProfileModel(BaseModel):
    rows: int
    column_count: int
    columns: list[ColumnProfileModel]
    suggested_target: str | None
    suggested_task: str
    task_reason: str
    warnings: list[str]


class ParamSpec(BaseModel):
    key: str
    label: str
    kind: Literal["select", "int", "float", "bool", "column", "columns", "text"]
    default: Any = None
    options: list[str] | None = None
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    help: str = ""


class PortSpec(BaseModel):
    name: str
    label: str
    direction: Literal["in", "out"]
    dtype: Literal["dataset", "model"]
    required: bool = True


class EquationModel(BaseModel):
    caption: str
    expression: str


class TheoryModel(BaseModel):
    summary: str
    idea: str
    when_to_use: str
    watch_outs: list[str]
    equations: list[EquationModel] = Field(default_factory=list)


class BlockSpec(BaseModel):
    type: str
    label: str
    category: str
    blurb: str
    theory: TheoryModel
    params: list[ParamSpec]
    inputs: list[PortSpec]
    outputs: list[PortSpec]


class CategorySpec(BaseModel):
    id: str
    label: str


class CatalogResponse(BaseModel):
    categories: list[CategorySpec]
    blocks: list[BlockSpec]


class BuiltinInfo(BaseModel):
    name: str
    label: str
    blurb: str


class BuiltinResponse(BaseModel):
    name: str
    label: str
    blurb: str
    profile: ProfileModel
    preview: TablePreview
    plot: PlotModel


class LibraryFile(BaseModel):
    name: str
    size: int


class LibraryResponse(BaseModel):
    name: str
    kind: Literal["table", "sqlite"]
    profile: ProfileModel | None = None
    preview: TablePreview | None = None
    plot: PlotModel | None = None
    sheets: list[str] = Field(default_factory=list)
    tables: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class DatasetResponse(BaseModel):
    dataset_id: str
    filename: str
    kind: Literal["table", "sqlite"]
    profile: ProfileModel | None = None
    preview: TablePreview | None = None
    plot: PlotModel | None = None
    sheets: list[str] = Field(default_factory=list)
    tables: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SheetRequest(BaseModel):
    sheet: str


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    profile: ProfileModel
    preview: TablePreview
    plot: PlotModel
    warnings: list[str] = Field(default_factory=list)


class NodePayload(BaseModel):
    id: str
    type: str
    params: dict[str, Any] = Field(default_factory=dict)


class EdgePayload(BaseModel):
    id: str
    source: str
    source_port: str
    target: str
    target_port: str


class GraphPayload(BaseModel):
    nodes: list[NodePayload]
    edges: list[EdgePayload]


class MetricScore(BaseModel):
    label: str
    value: float | None = None


class ConfusionModel(BaseModel):
    labels: list[str]
    matrix: list[list[int]]


class MetricsView(BaseModel):
    task: str
    primary_label: str
    primary_value: float | None = None
    scores: list[MetricScore]
    confusion: ConfusionModel | None = None
    rows: int
    train_scores: list[MetricScore] = Field(default_factory=list)
    train_rows: int | None = None


class ModelView(BaseModel):
    task: str
    target: str | None = None
    rows: int
    features: list[str]
    feature_kinds: dict[str, str]
    sample_row: dict[str, Any]
    estimator: str
    classes: list[Any] = Field(default_factory=list)
    data_state: Literal["raw", "normalised"] = "raw"


class ScaleStat(BaseModel):
    feature: str
    mean: float | None = None
    std: float | None = None


class ScaleView(BaseModel):
    method: str
    rows: int
    stats: list[ScaleStat]


class NodeView(BaseModel):
    profile: ProfileModel | None = None
    metrics: MetricsView | None = None
    model: ModelView | None = None
    scale: ScaleView | None = None
    plot: PlotModel | None = None


class NodeResult(BaseModel):
    status: Literal["ok", "error", "blocked"]
    notes: list[str] = Field(default_factory=list)
    error: str | None = None
    previews: dict[str, TablePreview] = Field(default_factory=dict)
    schemas: dict[str, list[ColumnSchema]] = Field(default_factory=dict)
    view: NodeView | None = None
    data_state: Literal["raw", "normalised"] | None = None


class RunResponse(BaseModel):
    run_id: str | None = None
    nodes: dict[str, NodeResult]
    log: list[str] = Field(default_factory=list)


class SurfaceRequest(BaseModel):
    run_id: str
    node_id: str
    x: str = ""
    y: str = ""


class SurfacePoint(BaseModel):
    x: float
    y: float
    group: str | None = None
    wrong: bool = False


class SurfaceResponse(BaseModel):
    task: str
    x: str
    y: str
    numeric: list[str]
    classes: list[str] = Field(default_factory=list)
    width: int = 0
    height: int = 0
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    cells: list[int] = Field(default_factory=list)
    curve: list[list[float]] = Field(default_factory=list)
    points: list[SurfacePoint] = Field(default_factory=list)
    note: str = ""


class PredictRequest(BaseModel):
    run_id: str
    node_id: str
    values: dict[str, Any] = Field(default_factory=dict)


class PredictResponse(BaseModel):
    task: str
    prediction: Any = None
    probabilities: dict[str, float] | None = None


class HealthResponse(BaseModel):
    status: str
