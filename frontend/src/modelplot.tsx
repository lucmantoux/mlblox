// Two-dimensional picture of a fitted model: class regions, or a prediction curve.

import { useEffect, useState } from "react"

import { explain, fetchSurface } from "./api.ts"
import { useGraph } from "./state.tsx"
import type { GraphNode, SurfaceView } from "./types.ts"

const COLORS = ["#2f8f62", "#3c6fbf", "#c4842a", "#a85d8b", "#c45b52", "#3d8a96", "#7a6bb5", "#8a7340"]

export function ModelVisualise({ node }: { node: GraphNode }) {
  const graph = useGraph()
  const outcome = graph.runResult?.nodes[node.id]
  const model = outcome?.status === "ok" ? outcome.view?.model : null
  const runId = graph.runResult?.run_id ?? ""
  if (graph.running) return <p className="help">Running…</p>
  if (!model || !runId) return <p className="help">Run the graph to draw this model.</p>
  const numeric = model.features.filter((name) => model.feature_kinds[name] === "numeric")
  if (model.task === "regression" && numeric.length < 1) {
    return <p className="help">This model has no numeric feature to plot against the target.</p>
  }
  if (model.task !== "regression" && numeric.length < 2) {
    return <p className="help">This model needs two numeric features to draw the boundary.</p>
  }
  return (
    <ModelChart
      key={`${runId}|${node.id}|${model.task}`}
      nodeId={node.id}
      runId={runId}
      numeric={numeric}
      task={model.task}
      target={model.target}
      stale={graph.stale}
    />
  )
}

function ModelChart({
  nodeId,
  runId,
  numeric,
  task,
  target,
  stale,
}: {
  nodeId: string
  runId: string
  numeric: string[]
  task: string
  target: string | null
  stale: boolean
}) {
  const [xName, setXName] = useState(task === "regression" ? numeric[0] : numeric[numeric.length - 2])
  const [yName, setYName] = useState(task === "regression" ? (target ?? "") : numeric[numeric.length - 1])
  const [surface, setSurface] = useState<SurfaceView | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const same = task !== "regression" && xName === yName

  useEffect(() => {
    if (same) return
    let live = true
    setLoading(true)
    setError(null)
    fetchSurface(runId, nodeId, xName, yName)
      .then((payload) => {
        if (live) setSurface(payload)
      })
      .catch((reason: unknown) => {
        if (!live) return
        setSurface(null)
        setError(explain(reason))
      })
      .finally(() => {
        if (live) setLoading(false)
      })
    return () => {
      live = false
    }
  }, [nodeId, runId, same, xName, yName])

  return (
    <div>
      <div className="plot-controls">
        <label>
          Horizontal
          <select value={xName} onChange={(event) => setXName(event.target.value)}>
            {numeric.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        </label>
        <label>
          Vertical
          {task === "regression" ? (
            <select value={target ?? ""} disabled>
              <option value={target ?? ""}>{target}</option>
            </select>
          ) : (
            <select value={yName} onChange={(event) => setYName(event.target.value)}>
              {numeric.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          )}
        </label>
      </div>
      {stale ? <p className="help">The block has changed. Run again to redraw.</p> : null}
      {same ? <p className="help">Choose two different features.</p> : null}
      {loading && !same ? <p className="help">Drawing…</p> : null}
      {error ? <p className="banner bad">{error}</p> : null}
      {surface && !loading && !same ? <SurfaceFigure surface={surface} /> : null}
    </div>
  )
}

function SurfaceFigure({ surface }: { surface: SurfaceView }) {
  const width = 320
  const height = 230
  const pad = { left: 46, right: 14, top: 16, bottom: 28 }
  const spanX = surface.x_max - surface.x_min || 1
  const spanY = surface.y_max - surface.y_min || 1
  const placeX = (value: number) => pad.left + ((value - surface.x_min) / spanX) * (width - pad.left - pad.right)
  const placeY = (value: number) => pad.top + (1 - (value - surface.y_min) / spanY) * (height - pad.top - pad.bottom)
  const cellW = surface.width ? (width - pad.left - pad.right) / surface.width : 0
  const cellH = surface.height ? (height - pad.top - pad.bottom) / surface.height : 0
  const colorFor = (label: string | null) => {
    const index = label == null ? 0 : surface.classes.indexOf(label)
    return COLORS[(index < 0 ? 0 : index) % COLORS.length]
  }
  return (
    <div>
      <svg className="plot" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${surface.y} against ${surface.x}`}>
        {surface.cells.map((cell, index) => {
          const column = index % surface.width
          const row = Math.floor(index / surface.width)
          return (
            <rect
              key={index}
              x={pad.left + column * cellW}
              y={pad.top + row * cellH}
              width={cellW + 0.6}
              height={cellH + 0.6}
              fill={COLORS[cell % COLORS.length]}
              opacity={0.5}
            />
          )
        })}
        {surface.curve.length > 1 ? (
          <polyline className="curve" points={surface.curve.map(([x, y]) => `${placeX(x)},${placeY(y)}`).join(" ")} />
        ) : null}
        {surface.points.map((point, index) => (
          <circle
            key={index}
            cx={placeX(point.x)}
            cy={placeY(point.y)}
            r={surface.curve.length ? 2.6 : point.wrong ? 4 : 3.2}
            fill={surface.curve.length ? "var(--ink)" : colorFor(point.group)}
            stroke={point.wrong ? "var(--ink)" : "var(--card)"}
            strokeWidth={point.wrong ? 2 : 1}
          >
            <title>
              {surface.x} {tick(point.x)}, {surface.y} {tick(point.y)}
              {point.group ? `, ${point.group}` : ""}
              {point.wrong ? " (predicted wrong)" : ""}
            </title>
          </circle>
        ))}
        <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} stroke="var(--line)" />
        <line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} stroke="var(--line)" />
        <text x={pad.left - 6} y={pad.top + 4} textAnchor="end">{tick(surface.y_max)}</text>
        <text x={pad.left - 6} y={height - pad.bottom} textAnchor="end">{tick(surface.y_min)}</text>
        <text x={pad.left} y={height - 8}>{tick(surface.x_min)}</text>
        <text x={width - pad.right} y={height - 8} textAnchor="end">{tick(surface.x_max)}</text>
      </svg>
      {surface.classes.length ? (
        <div className="plot-legend">
          {surface.classes.map((label, index) => (
            <span key={label}>
              <i style={{ background: COLORS[index % COLORS.length] }} />
              {label}
            </span>
          ))}
        </div>
      ) : null}
      <p className="help">{surface.note}</p>
    </div>
  )
}

function tick(value: number): string {
  const abs = Math.abs(value)
  if (abs >= 100) return value.toFixed(0)
  if (abs >= 10) return value.toFixed(1)
  return value.toFixed(2)
}
