// Double-click panel: parameters, the theory of the block, and its last output.

import { useEffect, useMemo, useRef, useState } from "react"
import type { CSSProperties } from "react"
import katex from "katex"
import "katex/dist/katex.min.css"

import { explain, fetchLibrary, predictRow } from "./api.ts"
import { taskHint } from "./compat.ts"
import { BlockMark } from "./logos.tsx"
import { ScoreTable } from "./Canvas.tsx"
import { isModelBlock, propagateSchemas, stringList } from "./geometry.ts"
import { ModelVisualise } from "./modelplot.tsx"
import { useGraph } from "./state.tsx"
import type { ColumnSchema, GraphNode, LibraryFile, MetricsView, ModelView, ParamSpec, PlotView, PredictResult, TablePreview } from "./types.ts"

const OPTION_LABELS: Record<string, string> = {
  auto: "Auto",
  classification: "Classification",
  regression: "Regression",
  builtin: "Sample",
  file: "Upload",
  library: "Imported",
  sql: "SQL",
  iris: "Iris",
  wine: "Wine",
  breast_cancer: "Breast cancer",
  diabetes: "Diabetes",
  standard: "Standard",
  minmax: "Min–max",
  robust: "Robust",
  keep: "Keep",
  drop: "Drop",
  uniform: "Uniform",
  distance: "Distance",
  rbf: "RBF",
  linear: "Linear",
  poly: "Polynomial",
  scale: "Scale",
  relu: "ReLU",
  tanh: "Tanh",
  logistic: "Logistic",
}

function Latex({ source }: { source: string }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const node = ref.current
    if (!node) return
    katex.render(source, node, { displayMode: true, throwOnError: false, output: "html" })
  }, [source])
  return <div ref={ref} className="latex" />
}

export default function Inspector() {
  const graph = useGraph()
  const node = graph.nodes.find((item) => item.id === graph.selectedId) ?? null
  const spec = graph.catalog?.blocks.find((block) => block.type === node?.type)
  const schemas = useMemo(() => propagateSchemas(graph.nodes, graph.edges), [graph.edges, graph.nodes])
  const showsPlot = node != null && (node.type === "data_source" || isModelBlock(node.type))
  useEffect(() => {
    if (graph.tab === "visualise" && node && !showsPlot) graph.setTab("parameters")
  }, [graph, node, showsPlot])
  if (!graph.inspectorOpen || !node || !spec) return null
  const outcome = graph.runResult?.nodes[node.id]
  const incoming = graph.edges.filter((edge) => edge.target === node.id)
  const tabs =
    node.type === "predict"
      ? (["parameters", "theory"] as const)
      : showsPlot
        ? (["parameters", "visualise", "theory", "output"] as const)
        : (["parameters", "theory", "output"] as const)

  return (
    <aside className="inspector">
      <header className="inspector-head">
        <div className="inspector-title">
          <BlockMark type={node.type} />
          <div>
            <p className="eyebrow">{spec.category}</p>
            <h2>{spec.label}</h2>
          </div>
        </div>
        <button type="button" className="icon" onClick={graph.closeInspector} aria-label="Close">
          ×
        </button>
      </header>
      <div className="tabs" role="tablist">
        {tabs.map((tab) => (
          <button key={tab} type="button" role="tab" aria-selected={graph.tab === tab} className={graph.tab === tab ? "on" : ""} onClick={() => graph.setTab(tab)}>
            {tabLabel(tab, node.type)}
          </button>
        ))}
      </div>
      <div className="inspector-body">
        {node.type === "normalize" && outcome?.view?.scale ? <ScaleTable scale={outcome.view.scale} /> : null}
        {node.type === "predict" && graph.tab !== "theory" ? <PredictForm node={node} /> : null}
        {node.type !== "predict" && graph.tab === "parameters" ? (
          <Parameters node={node} schemas={schemas} />
        ) : null}
        {graph.tab === "theory" ? (
          <div className="theory">
            <p className="lead">{spec.theory.summary}</p>
            <p>{spec.theory.idea}</p>
            {spec.theory.equations.length ? (
              <>
                <h3>Equations</h3>
                {spec.theory.equations.map((equation) => (
                  <figure key={equation.caption} className="equation">
                    <figcaption>{equation.caption}</figcaption>
                    <Latex source={equation.expression} />
                  </figure>
                ))}
              </>
            ) : null}
            <h3>When to use it</h3>
            <p>{spec.theory.when_to_use}</p>
            <h3>Watch outs</h3>
            <ul>
              {spec.theory.watch_outs.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </div>
        ) : null}
        {node.type === "data_source" && graph.tab === "visualise" ? <Visualise node={node} /> : null}
        {isModelBlock(node.type) && graph.tab === "visualise" ? <ModelVisualise node={node} /> : null}
        {node.type !== "predict" && graph.tab === "output" ? <Output node={node} /> : null}
        {incoming.length ? (
          <div className="wires">
            <h3>Connections</h3>
            {incoming.map((edge) => {
              const source = graph.nodes.find((item) => item.id === edge.source)
              const sourceSpec = graph.catalog?.blocks.find((block) => block.type === source?.type)
              return (
                <p key={edge.id}>
                  <span>
                    {edge.targetPort} from {sourceSpec?.label ?? "block"}
                  </span>
                  <button type="button" onClick={() => graph.removeEdge(edge.id)}>
                    Disconnect
                  </button>
                </p>
              )
            })}
          </div>
        ) : null}
        <button type="button" className="danger" onClick={() => graph.removeNode(node.id)}>
          Remove block
        </button>
        {outcome?.status === "error" || outcome?.status === "blocked" ? <p className="banner bad">{outcome.error}</p> : null}
      </div>
    </aside>
  )
}

function tabLabel(tab: "parameters" | "visualise" | "theory" | "output", type: string): string {
  if (tab === "parameters") return type === "predict" ? "Predict" : "Parameters"
  if (tab === "visualise") return "Visualise"
  if (tab === "theory") return "Theory"
  return "Output"
}

function Parameters({ node, schemas }: { node: GraphNode; schemas: Map<string, Record<string, ColumnSchema[]>> }) {
  const graph = useGraph()
  const spec = graph.catalog?.blocks.find((block) => block.type === node.type)
  if (!spec) return null
  const columnsFor = () => inputColumns(node, "data", graph.edges, schemas)
  return (
    <div className="fields">
      {node.type === "data_source" ? <DataFields node={node} /> : null}
      {spec.params.map((param) => {
        if (node.type === "data_source" && ["builtin", "library_file", "dataset_id", "sheet", "query"].includes(param.key)) return null
        if (param.key === "C" && node.type === "linear" && node.params.task === "regression") return null
        if (node.type === "svm" && param.key === "gamma" && String(node.params.kernel ?? "rbf") === "linear") return null
        return (
          <Field
            key={param.key}
            node={node}
            param={param}
            columns={columnsFor()}
          />
        )
      })}
      {spec.params.some((param) => param.key === "task") ? <TaskNote node={node} columns={columnsFor()} /> : null}
    </div>
  )
}

function inputColumns(
  node: GraphNode,
  port: string,
  edges: { target: string; targetPort: string; source: string; sourcePort: string }[],
  schemas: Map<string, Record<string, ColumnSchema[]>>,
): ColumnSchema[] {
  const edge = edges.find((item) => item.target === node.id && item.targetPort === port)
  if (!edge) return []
  return schemas.get(edge.source)?.[edge.sourcePort] ?? []
}

function LibraryPicker({ node }: { node: GraphNode }) {
  const graph = useGraph()
  const [files, setFiles] = useState<LibraryFile[]>([])
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  function reload() {
    setLoading(true)
    setError(null)
    fetchLibrary()
      .then(setFiles)
      .catch((reason: unknown) => setError(explain(reason)))
      .finally(() => setLoading(false))
  }

  useEffect(() => {
    reload()
  }, [])

  const selected = String(node.params.library_file ?? "")
  return (
    <label>
      Imported file
      <select
        value={selected}
        onChange={(event) => {
          if (event.target.value) graph.chooseLibrary(node.id, event.target.value)
        }}
      >
        <option value="">{loading ? "Looking in data/…" : "Choose a file"}</option>
        {selected && !files.some((file) => file.name === selected) ? <option value={selected}>{selected}</option> : null}
        {files.map((file) => (
          <option key={file.name} value={file.name}>
            {file.name}
          </option>
        ))}
      </select>
      <button type="button" onClick={reload} disabled={loading}>
        {loading ? "Refreshing…" : "Refresh data folder"}
      </button>
      {error ? <span className="banner bad">{error}</span> : null}
      {!loading && files.length === 0 ? <small>Put a CSV, JSON, Excel, or SQLite file in the data folder.</small> : null}
    </label>
  )
}

function DataFields({ node }: { node: GraphNode }) {
  const graph = useGraph()
  const source = String(node.params.source ?? "builtin")
  return (
    <div className="data-fields">
      {source === "builtin" ? (
        <label>
          Sample
          <select
            value={String(node.params.builtin ?? "iris")}
            onChange={(event) => graph.chooseBuiltin(node.id, event.target.value)}
          >
            <option value="iris">Iris</option>
            <option value="wine">Wine</option>
            <option value="breast_cancer">Breast cancer</option>
            <option value="diabetes">Diabetes</option>
          </select>
        </label>
      ) : null}
      {source === "library" ? <LibraryPicker node={node} /> : null}
      {source === "file" || source === "sql" ? (
        <label className="upload">
          {source === "sql" ? "Database or script" : "Table file"}
          <input
            type="file"
            accept=".csv,.tsv,.txt,.json,.jsonl,.xlsx,.xls,.sqlite,.db,.sqlite3,.sql"
            onChange={(event) => {
              const file = event.target.files?.[0]
              if (file) graph.uploadFile(node.id, file)
              event.target.value = ""
            }}
          />
          <span>{node.localLoading ? "Reading…" : node.localFileName || "Choose a file"}</span>
        </label>
      ) : null}
      {node.localError ? <p className="banner bad">{node.localError}</p> : null}
      {node.localSheets.length > 1 ? (
        <label>
          Sheet
          <select
            value={String(node.params.sheet ?? node.localSheets[0])}
            onChange={(event) => {
              if (source === "library") graph.chooseLibrary(node.id, String(node.params.library_file ?? ""), event.target.value)
              else graph.chooseSheet(node.id, event.target.value)
            }}
          >
            {node.localSheets.map((sheet) => (
              <option key={sheet} value={sheet}>
                {sheet}
              </option>
            ))}
          </select>
        </label>
      ) : null}
      {source === "sql" || node.localTables.length > 0 ? (
        <label>
          Query
          <textarea
            rows={4}
            value={String(node.params.query ?? "")}
            onChange={(event) => graph.setParam(node.id, "query", event.target.value)}
          />
          <button type="button" onClick={() => graph.previewSql(node.id)} disabled={node.localLoading}>
            {node.localLoading ? "Running…" : "Preview query"}
          </button>
        </label>
      ) : null}
      {node.localWarnings.map((warning) => (
        <p key={warning} className="help">
          {warning}
        </p>
      ))}
      {node.localProfile ? (
        <p className="help">
          {node.localProfile.rows} rows. Suggested target: {node.localProfile.suggested_target ?? "none"}. {node.localProfile.task_reason}
        </p>
      ) : null}
    </div>
  )
}

function Field({ node, param, columns }: { node: GraphNode; param: ParamSpec; columns: ColumnSchema[] }) {
  const graph = useGraph()
  const value = node.params[param.key] ?? param.default
  const label = (
    <span>
      {param.label}
      {param.help ? <small>{param.help}</small> : null}
    </span>
  )
  if (param.kind === "bool") {
    return (
      <label className="check">
        <input type="checkbox" checked={Boolean(value)} onChange={(event) => graph.setParam(node.id, param.key, event.target.checked)} />
        {label}
      </label>
    )
  }
  if (param.kind === "select") {
    return (
      <label>
        {label}
        <select
          value={String(value ?? "")}
          onChange={(event) => {
            graph.setParam(node.id, param.key, event.target.value)
            if (node.type === "data_source" && param.key === "source" && event.target.value === "builtin") {
              graph.chooseBuiltin(node.id, String(node.params.builtin ?? "iris"))
            }
          }}
        >
          {(param.options ?? []).map((option) => (
            <option key={option} value={option}>
              {OPTION_LABELS[option] ?? option}
            </option>
          ))}
        </select>
      </label>
    )
  }
  if (param.kind === "int" || param.kind === "float") {
    const number = typeof value === "number" ? value : Number(param.default)
    return (
      <label>
        {label}
        <NumberSlider
          param={param}
          value={Number.isFinite(number) ? number : 0}
          onCommit={(next) => graph.setParam(node.id, param.key, next)}
        />
      </label>
    )
  }
  if (param.kind === "column") {
    const current = String(value ?? "")
    return (
      <label>
        {label}
        <select value={current} onChange={(event) => graph.setParam(node.id, param.key, event.target.value)}>
          <option value="">{param.key === "stratify" ? "None" : "Guess"}</option>
          {current && !columns.some((column) => column.name === current) ? <option value={current}>{current}</option> : null}
          {columns.map((column) => (
            <option key={column.name} value={column.name}>
              {column.name}
            </option>
          ))}
        </select>
        {columns.length === 0 ? <small>Connect a table to see its features.</small> : null}
      </label>
    )
  }
  if (param.kind === "columns") {
    const chosen = stringList(value)
    return (
      <fieldset>
        <legend>
          {param.label}
          {param.help ? <small>{param.help}</small> : null}
        </legend>
        {columns.length === 0 ? <small>Connect a table to see its features.</small> : null}
        {columns.length > 0 && chosen.length === 0 ? <small>None selected, so every feature is kept.</small> : null}
        {columns.map((column) => (
          <label key={column.name} className="check">
            <input
              type="checkbox"
              checked={chosen.includes(column.name)}
              onChange={() => {
                const next = chosen.includes(column.name) ? chosen.filter((name) => name !== column.name) : [...chosen, column.name]
                graph.setParam(node.id, param.key, next)
              }}
            />
            <span>{column.name}</span>
          </label>
        ))}
      </fieldset>
    )
  }
  const long = param.key === "hidden_layers" || param.key === "query"
  return (
    <label>
      {label}
      {long ? (
        <textarea rows={3} value={String(value ?? "")} onChange={(event) => graph.setParam(node.id, param.key, event.target.value)} />
      ) : (
        <input value={String(value ?? "")} onChange={(event) => graph.setParam(node.id, param.key, event.target.value)} />
      )}
    </label>
  )
}

function NumberSlider({ param, value, onCommit }: { param: ParamSpec; value: number; onCommit: (value: number) => void }) {
  const [draft, setDraft] = useState<number | null>(null)
  const timer = useRef(0)
  const latest = useRef(onCommit)
  latest.current = onCommit
  useEffect(() => () => window.clearTimeout(timer.current), [])

  const shown = draft ?? value
  const low = param.minimum ?? 0
  const high = param.maximum ?? 100
  const fill = high > low ? Math.min(100, Math.max(0, ((shown - low) / (high - low)) * 100)) : 0

  const commit = (next: number) => {
    window.clearTimeout(timer.current)
    latest.current(next)
    setDraft(null)
  }
  const slide = (raw: string) => {
    const next = readNumber(raw, param)
    setDraft(next)
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(() => latest.current(next), 150)
  }
  const release = () => {
    if (draft !== null) commit(draft)
  }

  return (
    <span className="slider">
      <input
        type="range"
        min={low}
        max={high}
        step={param.step ?? 1}
        value={shown}
        style={{ "--fill": `${fill}%` } as CSSProperties}
        onChange={(event) => slide(event.target.value)}
        onPointerUp={release}
        onKeyUp={release}
        onBlur={release}
      />
      <input
        type="number"
        min={param.minimum ?? undefined}
        max={param.maximum ?? undefined}
        step={param.step ?? 1}
        value={shown}
        onChange={(event) => commit(readNumber(event.target.value, param))}
      />
    </span>
  )
}

function readNumber(raw: string, param: ParamSpec): number {
  const value = Number(raw)
  if (!Number.isFinite(value)) return typeof param.default === "number" ? param.default : 0
  if (param.kind === "int") return Math.round(value)
  const step = param.step ?? 0.01
  const places = step < 1 ? Math.min(6, Math.ceil(-Math.log10(step))) : 0
  return Number(value.toFixed(places))
}

function TaskNote({ node, columns }: { node: GraphNode; columns: ColumnSchema[] }) {
  const targetName = String(node.params.target ?? "")
  const column = columns.find((item) => item.name === targetName)
  const hint =
    targetName && !column
      ? { tone: "info" as const, text: `Target is ${targetName}. The check runs when that feature is connected.` }
      : taskHint(targetName ? column : undefined, String(node.params.task ?? "auto"))
  return <p className={`hint ${hint.tone}`}>{hint.text}</p>
}

function Output({ node }: { node: GraphNode }) {
  const graph = useGraph()
  const outcome = graph.runResult?.nodes[node.id]
  if (graph.running) return <p className="help">Running…</p>
  if (!outcome) return <p className="help">Run the graph to see this block’s output.</p>
  const previews = Object.values(outcome.previews)
  return (
    <div className="output">
      {outcome.notes.map((note) => (
        <p key={note} className="hint good">
          {note}
        </p>
      ))}
      {outcome.error ? <p className="banner bad">{outcome.error}</p> : null}
      {outcome.view?.metrics ? <MetricsTable metrics={outcome.view.metrics} /> : null}
      {previews.length === 0 && !outcome.view?.metrics ? <StateLine state={outcome.data_state} /> : null}
      {node.localProfile && node.type === "data_source" ? (
        <p className="help">{node.localProfile.task_reason}</p>
      ) : null}
      {previews.map((preview) => (
        <DataTable key={preview.columns.join("|")} preview={preview} state={outcome.data_state} />
      ))}
    </div>
  )
}

function ScaleTable({ scale }: { scale: { rows: number; stats: { feature: string; mean: number | null; std: number | null }[] } }) {
  return (
    <div className="table-wrap">
      <p className="help">Mean and standard deviation learned from {scale.rows} rows.</p>
      <table>
        <thead>
          <tr>
            <th>Feature</th>
            <th>Mean</th>
            <th>Std</th>
          </tr>
        </thead>
        <tbody>
          {scale.stats.map((stat) => (
            <tr key={stat.feature}>
              <th>{stat.feature}</th>
              <td>{stat.mean == null ? "—" : stat.mean.toFixed(4)}</td>
              <td>{stat.std == null ? "—" : stat.std.toFixed(4)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function MetricsTable({ metrics }: { metrics: MetricsView }) {
  const trainRows = metrics.train_rows ?? "—"
  const testRows = metrics.rows > 0 ? metrics.rows : "—"
  return (
    <div>
      <ScoreTable metrics={metrics} />
      <p className="help">Train {trainRows} rows. Test {testRows} rows.</p>
      {metrics.confusion ? (
        <div className="table-wrap">
          <p className="help">Test confusion. Rows are the real class. Columns are the predicted class.</p>
          <table>
            <thead>
              <tr>
                <th />
                {metrics.confusion.labels.map((label) => (
                  <th key={label}>{label}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {metrics.confusion.matrix.map((row, index) => (
                <tr key={metrics.confusion?.labels[index] ?? index}>
                  <th>{metrics.confusion?.labels[index]}</th>
                  {row.map((cell, cellIndex) => (
                    <td key={cellIndex}>{cell}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </div>
  )
}

function StateLine({ state }: { state: string | null | undefined }) {
  if (state !== "raw" && state !== "normalised") return null
  return <p className="state-line">{state === "normalised" ? "Normalised" : "Raw"}</p>
}

function PredictForm({ node }: { node: GraphNode }) {
  const graph = useGraph()
  const outcome = graph.runResult?.nodes[node.id]
  const model = outcome?.view?.model ?? null
  if (graph.running) return <p className="help">Running…</p>
  if (!model) return <p className="help">Run the graph. The features to type will show up here.</p>
  return (
    <div>
      {outcome?.notes.map((note) => (
        <p key={note} className="hint good">
          {note}
        </p>
      ))}
      <ModelCard model={model} nodeId={node.id} />
    </div>
  )
}

function ModelCard({ model, nodeId }: { model: ModelView; nodeId: string }) {
  const graph = useGraph()
  const [values, setValues] = useState<Record<string, string>>({})
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [prediction, setPrediction] = useState<PredictResult | null>(null)
  useEffect(() => {
    const next: Record<string, string> = {}
    for (const feature of model.features) {
      const sample = model.sample_row[feature]
      next[feature] = sample == null ? "" : String(sample)
    }
    setValues(next)
    setPrediction(null)
    setError(null)
  }, [model, nodeId, graph.runResult?.run_id])
  const disabled = pending || graph.stale || !graph.runResult?.run_id
  return (
    <div className="model-card">
      <h3>Type a row</h3>
      {model.data_state === "normalised" ? (
        <p className="help">Enter the original measurements. They are normalised with the scale this model trained on.</p>
      ) : (
        <p className="help">Enter the measurements as they appear in the raw table.</p>
      )}
      {graph.stale ? <p className="help">Run again before predicting. The parameters changed.</p> : null}
      {model.features.map((feature) => (
        <label key={feature}>
          {feature}
          <input
            value={values[feature] ?? ""}
            onChange={(event) => setValues((current) => ({ ...current, [feature]: event.target.value }))}
          />
        </label>
      ))}
      <button
        type="button"
        className="primary"
        disabled={disabled}
        onClick={() => {
          const runId = graph.runResult?.run_id
          if (!runId) return
          setPending(true)
          setError(null)
          const payload: Record<string, unknown> = {}
          for (const feature of model.features) {
            payload[feature] = coerce(values[feature] ?? "", model.feature_kinds[feature] ?? "")
          }
          predictRow(runId, nodeId, payload)
            .then((result) => setPrediction(result))
            .catch((reason: unknown) => setError(explain(reason)))
            .finally(() => setPending(false))
        }}
      >
        {pending ? "Predicting…" : "Predict"}
      </button>
      {error ? <p className="banner bad">{error}</p> : null}
      {prediction ? (
        <div className="prediction">
          <strong>{prediction.prediction == null ? "—" : String(prediction.prediction)}</strong>
          {prediction.probabilities
            ? Object.entries(prediction.probabilities).map(([label, probability]) => (
                <p key={label}>
                  <span>{label}</span>
                  <span>{Math.round(probability * 1000) / 10}%</span>
                </p>
              ))
            : null}
        </div>
      ) : null}
    </div>
  )
}

function coerce(raw: string, kind: string): unknown {
  if (kind === "numeric") {
    const value = Number(raw)
    return raw.trim() === "" || Number.isNaN(value) ? raw : value
  }
  if (raw === "true") return true
  if (raw === "false") return false
  return raw
}

function DataTable({ preview, state }: { preview: TablePreview; state?: string | null }) {
  const columns = preview.columns.slice(0, 6)
  const rows = preview.rows.slice(0, 8)
  return (
    <div className="table-wrap">
      <StateLine state={state} />
      <table>
        <thead>
          <tr>
            {columns.map((column) => (
              <th key={column}>{column}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index}>
              {columns.map((column) => {
                const value = row[preview.columns.indexOf(column)]
                return <td key={column}>{value == null ? "" : String(value)}</td>
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="help">
        {preview.row_count} rows · {preview.column_count} features
      </p>
    </div>
  )
}

const PLOT_COLORS = ["#2f8f62", "#3c6fbf", "#c4842a", "#a85d8b", "#c45b52", "#3d8a96", "#7a6bb5", "#8a7340"]

function Visualise({ node }: { node: GraphNode }) {
  const graph = useGraph()
  const asked = useRef("")
  useEffect(() => {
    if (node.localPlot || node.localLoading) return
    const source = String(node.params.source ?? "builtin")
    const key = `${node.id}|${source}|${String(node.params.builtin ?? "")}|${String(node.params.library_file ?? "")}|${String(node.params.sheet ?? "")}`
    if (asked.current === key) return
    if (source === "builtin") {
      asked.current = key
      graph.chooseBuiltin(node.id, String(node.params.builtin ?? "iris"))
    } else if (source === "library" && node.params.library_file) {
      asked.current = key
      graph.chooseLibrary(node.id, String(node.params.library_file), String(node.params.sheet ?? ""))
    }
  }, [graph.chooseBuiltin, graph.chooseLibrary, node])

  const plot = node.localPlot ?? previewPlot(node)
  if (node.localLoading && !plot) return <p className="help">Reading the table…</p>
  if (!plot || (plot.numeric.length === 0 && !plot.color)) return <p className="help">Load a table to plot it.</p>
  const partial = node.localPlot == null
  return (
    <div>
      <p className="help">{plotCaption(plot, partial)}</p>
      <Chart
        key={`${plot.numeric.join("|")}|${plot.color ?? ""}|${node.localProfile?.suggested_target ?? ""}`}
        plot={plot}
        target={node.localProfile?.suggested_target ?? null}
      />
    </div>
  )
}

function previewPlot(node: GraphNode): PlotView | null {
  const preview = node.localPreview
  const profile = node.localProfile
  if (!preview || !profile || preview.rows.length === 0) return null
  const numeric = profile.columns.filter((column) => column.kind === "numeric").map((column) => column.name)
  const classes = profile.columns.filter(
    (column) => (column.kind === "categorical" || column.kind === "boolean") && column.unique >= 2 && column.unique <= 12,
  )
  const color = classes.find((column) => column.name === profile.suggested_target)?.name ?? classes.at(-1)?.name ?? null
  const fields = [...numeric, ...(color ? [color] : [])]
  const indexes = fields.map((name) => preview.columns.indexOf(name))
  if (fields.length === 0 || indexes.some((index) => index < 0)) return null
  return {
    numeric,
    color,
    rows: preview.rows.map((row) => indexes.map((index) => row[index] ?? null)),
    row_count: preview.row_count,
    sampled: false,
  }
}

function plotCaption(plot: PlotView, partial: boolean): string {
  const shown = plot.rows.length
  const range =
    partial && plot.row_count > shown
      ? `Showing the first ${shown} of ${plot.row_count} rows.`
      : plot.sampled
        ? `Showing ${shown} of ${plot.row_count} rows.`
        : `${plot.row_count} rows.`
  return plot.color ? `${range} Color is ${plot.color}.` : range
}

function defaultAxes(numeric: string[], color: string | null, target: string | null): [string, string] {
  if (numeric.length === 0) return ["", ""]
  if (numeric.length === 1) return [numeric[0], numeric[0]]
  if (!color && target && numeric.includes(target)) {
    const across = numeric.find((name) => name !== target) ?? numeric[0]
    return [across, target]
  }
  return [numeric[numeric.length - 2], numeric[numeric.length - 1]]
}

function Chart({ plot, target }: { plot: PlotView; target: string | null }) {
  const [xName, setXName] = useState(() => defaultAxes(plot.numeric, plot.color, target)[0])
  const [yName, setYName] = useState(() => defaultAxes(plot.numeric, plot.color, target)[1])
  const colorIndex = plot.color ? plot.numeric.length : -1
  const swatches = colorScale(plot, colorIndex)
  return (
    <div>
      {plot.numeric.length >= 2 ? (
        <div className="plot-controls">
          <label>
            Horizontal
            <select value={xName} onChange={(event) => setXName(event.target.value)}>
              {plot.numeric.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </label>
          <label>
            Vertical
            <select value={yName} onChange={(event) => setYName(event.target.value)}>
              {plot.numeric.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </label>
        </div>
      ) : null}
      {plot.numeric.length >= 2 ? (
        <Scatter plot={plot} xName={xName} yName={yName} colorIndex={colorIndex} swatches={swatches} />
      ) : plot.numeric.length === 1 ? (
        <Histogram values={numbers(plot, 0)} label={plot.numeric[0]} />
      ) : (
        <Bars plot={plot} />
      )}
      {plot.color ? <Legend swatches={swatches} /> : null}
    </div>
  )
}

function Scatter({
  plot,
  xName,
  yName,
  colorIndex,
  swatches,
}: {
  plot: PlotView
  xName: string
  yName: string
  colorIndex: number
  swatches: Map<string, string>
}) {
  const xIndex = plot.numeric.indexOf(xName)
  const yIndex = plot.numeric.indexOf(yName)
  const points = plot.rows.flatMap((row) => {
    const x = asNumber(row[xIndex])
    const y = asNumber(row[yIndex])
    if (x == null || y == null) return []
    const label = colorIndex >= 0 ? cellLabel(row[colorIndex]) : ""
    return [{ x, y, label, swatch: swatches.get(label) ?? PLOT_COLORS[0] }]
  })
  if (points.length === 0) return <p className="help">These two features have no numbers to plot.</p>
  const width = 320
  const height = 230
  const pad = { left: 46, right: 14, top: 16, bottom: 28 }
  const lowX = Math.min(...points.map((point) => point.x))
  const highX = Math.max(...points.map((point) => point.x))
  const lowY = Math.min(...points.map((point) => point.y))
  const highY = Math.max(...points.map((point) => point.y))
  const spanX = highX - lowX || 1
  const spanY = highY - lowY || 1
  const placeX = (value: number) => pad.left + ((value - lowX) / spanX) * (width - pad.left - pad.right)
  const placeY = (value: number) => pad.top + (1 - (value - lowY) / spanY) * (height - pad.top - pad.bottom)
  const radius = points.length > 200 ? 2.4 : 3.5
  return (
    <svg className="plot" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${yName} against ${xName}`}>
      <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} stroke="var(--line)" />
      <line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} stroke="var(--line)" />
      <text x={pad.left - 6} y={pad.top + 4} textAnchor="end">{tick(highY)}</text>
      <text x={pad.left - 6} y={height - pad.bottom} textAnchor="end">{tick(lowY)}</text>
      <text x={pad.left} y={height - 8} textAnchor="start">{tick(lowX)}</text>
      <text x={width - pad.right} y={height - 8} textAnchor="end">{tick(highX)}</text>
      {points.map((point, index) => (
        <circle key={index} cx={placeX(point.x)} cy={placeY(point.y)} r={radius} fill={point.swatch} fillOpacity={0.88}>
          <title>{`${xName} ${tick(point.x)}, ${yName} ${tick(point.y)}${point.label ? `, ${point.label}` : ""}`}</title>
        </circle>
      ))}
    </svg>
  )
}

function Histogram({ values, label }: { values: number[]; label: string }) {
  if (values.length === 0) return <p className="help">No numbers to plot.</p>
  const bins = 8
  const low = Math.min(...values)
  const high = Math.max(...values)
  const span = high - low || 1
  const counts = Array.from({ length: bins }, () => 0)
  for (const value of values) {
    let index = Math.floor(((value - low) / span) * bins)
    if (index >= bins) index = bins - 1
    if (index < 0) index = 0
    counts[index] += 1
  }
  const peak = Math.max(...counts, 1)
  const width = 320
  const height = 200
  const pad = { left: 28, right: 10, top: 12, bottom: 24 }
  const inner = width - pad.left - pad.right
  const bar = inner / bins
  return (
    <svg className="plot" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`Counts of ${label}`}>
      {counts.map((count, index) => {
        const barHeight = (count / peak) * (height - pad.top - pad.bottom)
        const x = pad.left + index * bar
        const y = height - pad.bottom - barHeight
        return <rect key={index} x={x + 2} y={y} width={Math.max(1, bar - 4)} height={barHeight} fill={PLOT_COLORS[0]} />
      })}
      <text x={pad.left} y={height - 6}>{tick(low)}</text>
      <text x={width - pad.right} y={height - 6} textAnchor="end">{tick(high)}</text>
    </svg>
  )
}

function Bars({ plot }: { plot: PlotView }) {
  const counts = new Map<string, number>()
  for (const row of plot.rows) {
    const label = cellLabel(row[0])
    counts.set(label, (counts.get(label) ?? 0) + 1)
  }
  const entries = [...counts.entries()]
  const peak = Math.max(...entries.map((entry) => entry[1]), 1)
  const width = 320
  const height = Math.max(120, entries.length * 28 + 16)
  return (
    <svg className="plot" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Row counts">
      {entries.map(([label, count], index) => {
        const y = 12 + index * 28
        const bar = (count / peak) * 180
        return (
          <g key={label}>
            <text x={0} y={y + 12}>{label}</text>
            <rect x={110} y={y} width={bar} height={16} fill={PLOT_COLORS[index % PLOT_COLORS.length]} />
            <text x={116 + bar} y={y + 12}>{count}</text>
          </g>
        )
      })}
    </svg>
  )
}

function Legend({ swatches }: { swatches: Map<string, string> }) {
  if (swatches.size === 0) return null
  return (
    <div className="plot-legend">
      {[...swatches.entries()].map(([label, color]) => (
        <span key={label}>
          <i style={{ background: color }} />
          {label}
        </span>
      ))}
    </div>
  )
}

function colorScale(plot: PlotView, colorIndex: number): Map<string, string> {
  const swatches = new Map<string, string>()
  if (colorIndex < 0) return swatches
  for (const row of plot.rows) {
    const label = cellLabel(row[colorIndex])
    if (!swatches.has(label)) swatches.set(label, PLOT_COLORS[swatches.size % PLOT_COLORS.length])
  }
  return swatches
}

function numbers(plot: PlotView, index: number): number[] {
  return plot.rows.flatMap((row) => {
    const value = asNumber(row[index])
    return value == null ? [] : [value]
  })
}

function asNumber(value: string | number | boolean | null | undefined): number | null {
  if (typeof value === "number" && Number.isFinite(value)) return value
  return null
}

function cellLabel(value: string | number | boolean | null | undefined): string {
  if (value == null) return "—"
  return String(value)
}

function tick(value: number): string {
  const abs = Math.abs(value)
  if (abs >= 100) return value.toFixed(0)
  if (abs >= 10) return value.toFixed(1)
  return value.toFixed(2)
}
