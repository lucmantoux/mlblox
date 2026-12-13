// TypeScript shapes that mirror the API: catalog, graph, run results, and predictions.

export type ColumnSchema = {
  name: string
  kind: string
  unique: number | null
}

export type TablePreview = {
  columns: string[]
  rows: (string | number | boolean | null)[][]
  row_count: number
  column_count: number
}

export type PlotView = {
  numeric: string[]
  color: string | null
  rows: (string | number | boolean | null)[][]
  row_count: number
  sampled: boolean
}

export type ColumnProfile = {
  name: string
  kind: string
  dtype: string
  missing: number
  unique: number
  samples: string[]
  minimum: number | null
  maximum: number | null
  mean: number | null
}

export type Profile = {
  rows: number
  column_count: number
  columns: ColumnProfile[]
  suggested_target: string | null
  suggested_task: string
  task_reason: string
  warnings: string[]
}

export type ParamKind = "select" | "int" | "float" | "bool" | "column" | "columns" | "text"

export type ParamSpec = {
  key: string
  label: string
  kind: ParamKind
  default: unknown
  options: string[] | null
  minimum: number | null
  maximum: number | null
  step: number | null
  help: string
}

export type PortSpec = {
  name: string
  label: string
  direction: "in" | "out"
  dtype: "dataset" | "model"
  required: boolean
}

export type Equation = {
  caption: string
  expression: string
}

export type Theory = {
  summary: string
  idea: string
  when_to_use: string
  watch_outs: string[]
  equations: Equation[]
}

export type BlockSpec = {
  type: string
  label: string
  category: string
  blurb: string
  theory: Theory
  params: ParamSpec[]
  inputs: PortSpec[]
  outputs: PortSpec[]
}

export type Catalog = {
  categories: { id: string; label: string }[]
  blocks: BlockSpec[]
}

export type GraphNode = {
  id: string
  type: string
  x: number
  y: number
  width: number
  height: number
  params: Record<string, unknown>
  localSchema: ColumnSchema[] | null
  localPreview: TablePreview | null
  localPlot: PlotView | null
  localProfile: Profile | null
  localFileName: string | null
  localSheets: string[]
  localTables: string[]
  localWarnings: string[]
  localError: string | null
  localLoading: boolean
}

export type GraphEdge = {
  id: string
  source: string
  sourcePort: string
  target: string
  targetPort: string
}

export type MetricScore = { label: string; value: number | null }

export type MetricsView = {
  task: string
  primary_label: string
  primary_value: number | null
  scores: MetricScore[]
  train_scores: MetricScore[]
  train_rows: number | null
  confusion: { labels: string[]; matrix: number[][] } | null
  rows: number
}

export type DataState = "raw" | "normalised"

export type ModelView = {
  task: string
  target: string | null
  rows: number
  features: string[]
  feature_kinds: Record<string, string>
  sample_row: Record<string, string | number | boolean | null>
  estimator: string
  classes: (string | number | boolean | null)[]
  data_state: DataState
}

export type ScaleStat = {
  feature: string
  mean: number | null
  std: number | null
}

export type ScaleView = {
  method: string
  rows: number
  stats: ScaleStat[]
}

export type NodeView = {
  profile: Profile | null
  metrics: MetricsView | null
  model: ModelView | null
  scale: ScaleView | null
  plot: PlotView | null
}

export type NodeResult = {
  status: "ok" | "error" | "blocked"
  notes: string[]
  error: string | null
  previews: Record<string, TablePreview>
  schemas: Record<string, ColumnSchema[]>
  view: NodeView | null
  data_state: DataState | null
}

export type RunResult = {
  run_id: string | null
  nodes: Record<string, NodeResult>
  log: string[]
}

export type DatasetPayload = {
  dataset_id: string
  filename: string
  kind: "table" | "sqlite"
  profile: Profile | null
  preview: TablePreview | null
  plot: PlotView | null
  sheets: string[]
  tables: string[]
  warnings: string[]
}

export type LibraryFile = {
  name: string
  size: number
}

export type LibraryPayload = {
  name: string
  kind: "table" | "sqlite"
  profile: Profile | null
  preview: TablePreview | null
  plot: PlotView | null
  sheets: string[]
  tables: string[]
  warnings: string[]
}

export type BuiltinPayload = {
  name: string
  label: string
  blurb: string
  profile: Profile
  preview: TablePreview
  plot: PlotView
}

export type SurfacePoint = { x: number; y: number; group: string | null; wrong?: boolean }

export type SurfaceView = {
  task: string
  x: string
  y: string
  numeric: string[]
  classes: string[]
  width: number
  height: number
  x_min: number
  x_max: number
  y_min: number
  y_max: number
  cells: number[]
  curve: number[][]
  points: SurfacePoint[]
  note: string
}

export type PredictResult = {
  task: string
  prediction: string | number | boolean | null
  probabilities: Record<string, number> | null
}
