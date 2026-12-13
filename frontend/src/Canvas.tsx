// Dotted plane: pan, zoom, blocks, and the wires between them.

import { memo, useEffect, useMemo, useRef, useState } from "react"
import type { PointerEvent as ReactPointerEvent } from "react"

import { dataStates, formatStat, GRID, isModelBlock, METRICS_MIN, portOffset, shownSize, snap } from "./geometry.ts"
import { BlockMark } from "./logos.tsx"
import { useGraph } from "./state.tsx"
import type { BlockSpec, DataState, GraphNode, MetricsView, NodeResult, PortSpec } from "./types.ts"

type View = { panX: number; panY: number; zoom: number }

type Plug = {
  nodeId: string
  port: string
  label: string
  x: number
  y: number
  ok: boolean
}

type Draft = {
  nodeId: string
  port: string
  direction: "in" | "out"
  dtype: string
  x: number
  y: number
  hook: Plug | null
}

const SNAP = 52

type Drag = { id: string; offsetX: number; offsetY: number }
type Resize = { id: string; x: number; y: number; width: number; height: number }
type Live = { id: string; x: number; y: number; width?: number; height?: number }

type BlockHandlers = {
  onBlockDown: (id: string, event: ReactPointerEvent<HTMLElement>) => void
  onBlockMove: (id: string, event: ReactPointerEvent<HTMLElement>) => void
  onBlockUp: (id: string) => void
  onOpen: (id: string) => void
  onResizeDown: (id: string, event: ReactPointerEvent<HTMLButtonElement>) => void
  onResizeMove: (id: string, event: ReactPointerEvent<HTMLButtonElement>) => void
  onResizeUp: (id: string) => void
  onPortDown: (id: string, port: PortSpec, event: ReactPointerEvent<HTMLDivElement>) => void
}

function wirePath(x1: number, y1: number, x2: number, y2: number): string {
  const bend = Math.max(36, Math.abs(x2 - x1) * 0.45)
  return `M ${x1} ${y1} C ${x1 + bend} ${y1}, ${x2 - bend} ${y2}, ${x2} ${y2}`
}

function portPoint(node: GraphNode, portName: string, direction: "in" | "out", spec: BlockSpec | undefined, view: View) {
  const ports = direction === "in" ? (spec?.inputs ?? []) : (spec?.outputs ?? [])
  const found = ports.findIndex((port) => port.name === portName)
  const index = found < 0 ? 0 : found
  const box = shownSize(node)
  const worldX = direction === "in" ? node.x : node.x + box.width
  const worldY = node.y + portOffset(index, Math.max(1, ports.length), box.height)
  return { x: worldX * view.zoom + view.panX, y: worldY * view.zoom + view.panY }
}

export default function Canvas() {
  const graph = useGraph()
  const viewportRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const viewRef = useRef<View>({ panX: 48, panY: 36, zoom: 1 })
  const dragRef = useRef<Drag | null>(null)
  const resizeRef = useRef<Resize | null>(null)
  const panRef = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null)
  const draftRef = useRef<Draft | null>(null)
  const fittedToken = useRef(0)
  const [view, setView] = useState<View>({ panX: 48, panY: 36, zoom: 1 })
  const [draft, setDraft] = useState<Draft | null>(null)
  const [tick, setTick] = useState(0)
  const [live, setLive] = useState<Live | null>(null)
  const liveRef = useRef<Live | null>(null)
  const frameRef = useRef(0)
  const graphRef = useRef(graph)

  useEffect(() => {
    viewRef.current = view
  }, [view])

  useEffect(() => {
    graphRef.current = graph
  }, [graph])

  useEffect(() => () => cancelAnimationFrame(frameRef.current), [])

  const shownNodes = useMemo(() => {
    if (!live) return graph.nodes
    return graph.nodes.map((node) => {
      if (node.id !== live.id) return node
      const moved = { ...node, x: live.x, y: live.y }
      return live.width === undefined || live.height === undefined
        ? moved
        : { ...moved, width: live.width, height: live.height }
    })
  }, [graph.nodes, live])

  const handlers = useMemo<BlockHandlers>(() => {
    const toWorld = (event: { clientX: number; clientY: number }) => {
      const rect = viewportRef.current?.getBoundingClientRect()
      const current = viewRef.current
      if (!rect) return { x: 0, y: 0 }
      return { x: (event.clientX - rect.left - current.panX) / current.zoom, y: (event.clientY - rect.top - current.panY) / current.zoom }
    }
    const findNode = (id: string) => graphRef.current.nodes.find((node) => node.id === id)
    const show = (next: Live | null) => {
      liveRef.current = next
      if (next === null) {
        cancelAnimationFrame(frameRef.current)
        frameRef.current = 0
        setLive(null)
        return
      }
      if (frameRef.current) return
      frameRef.current = requestAnimationFrame(() => {
        frameRef.current = 0
        setLive(liveRef.current)
      })
    }
    return {
      onBlockDown: (id, event) => {
        const node = findNode(id)
        if (!node) return
        graphRef.current.select(id)
        const point = toWorld(event)
        dragRef.current = { id, offsetX: point.x - node.x, offsetY: point.y - node.y }
      },
      onBlockMove: (id, event) => {
        const drag = dragRef.current
        if (!drag || drag.id !== id) return
        const point = toWorld(event)
        show({ id, x: point.x - drag.offsetX, y: point.y - drag.offsetY })
      },
      onBlockUp: (id) => {
        const moved = liveRef.current
        dragRef.current = null
        if (moved && moved.id === id) graphRef.current.moveNode(id, snap(moved.x), snap(moved.y))
        show(null)
      },
      onOpen: (id) => graphRef.current.openInspector(id),
      onResizeDown: (id, event) => {
        const node = findNode(id)
        if (!node) return
        const point = toWorld(event)
        const box = shownSize(node)
        resizeRef.current = { id, x: point.x, y: point.y, width: box.width, height: box.height }
      },
      onResizeMove: (id, event) => {
        const resize = resizeRef.current
        const node = findNode(id)
        if (!resize || resize.id !== id || !node) return
        const point = toWorld(event)
        const min = node.type === "metrics" ? METRICS_MIN : { width: 168, height: 120 }
        show({
          id,
          x: node.x,
          y: node.y,
          width: Math.max(min.width, resize.width + point.x - resize.x),
          height: Math.max(min.height, resize.height + point.y - resize.y),
        })
      },
      onResizeUp: (id) => {
        const sized = liveRef.current
        resizeRef.current = null
        if (sized && sized.id === id && sized.width !== undefined && sized.height !== undefined) {
          graphRef.current.resizeNode(id, snap(sized.width), snap(sized.height))
        }
        show(null)
      },
      onPortDown: (id, port, event) => {
        const rect = viewportRef.current?.getBoundingClientRect()
        if (!rect) return
        const next: Draft = {
          nodeId: id,
          port: port.name,
          direction: port.direction,
          dtype: port.dtype,
          x: event.clientX - rect.left,
          y: event.clientY - rect.top,
          hook: null,
        }
        draftRef.current = next
        setDraft(next)
      },
    }
  }, [])

  useEffect(() => {
    const viewport = viewportRef.current
    if (!viewport || graph.fitToken === 0 || fittedToken.current === graph.fitToken || graph.nodes.length === 0) return
    fittedToken.current = graph.fitToken
    const rect = viewport.getBoundingClientRect()
    const minX = Math.min(...graph.nodes.map((node) => node.x))
    const minY = Math.min(...graph.nodes.map((node) => node.y))
    const maxX = Math.max(...graph.nodes.map((node) => node.x + shownSize(node).width))
    const maxY = Math.max(...graph.nodes.map((node) => node.y + shownSize(node).height))
    const width = Math.max(1, maxX - minX)
    const height = Math.max(1, maxY - minY)
    const fitted = Math.min((rect.width - 80) / width, (rect.height - 80) / height)
    const zoom = Math.min(1.15, Math.max(0.22, fitted))
    const next = { zoom, panX: 48 - minX * zoom, panY: 36 - minY * zoom }
    viewRef.current = next
    setView(next)
  }, [graph.fitToken, graph.nodes])

  useEffect(() => {
    const viewport = viewportRef.current
    if (!viewport) return
    const observer = new ResizeObserver(() => setTick((value) => value + 1))
    observer.observe(viewport)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    const canvas = canvasRef.current
    const viewport = viewportRef.current
    if (!canvas || !viewport) return
    const rect = viewport.getBoundingClientRect()
    const dpr = window.devicePixelRatio || 1
    canvas.width = Math.max(1, Math.floor(rect.width * dpr))
    canvas.height = Math.max(1, Math.floor(rect.height * dpr))
    canvas.style.width = `${rect.width}px`
    canvas.style.height = `${rect.height}px`
    const context = canvas.getContext("2d")
    if (!context) return
    context.setTransform(dpr, 0, 0, dpr, 0, 0)
    context.clearRect(0, 0, rect.width, rect.height)
    const styles = getComputedStyle(viewport)
    const dot = styles.getPropertyValue("--dot").trim() || "#cfcabd"
    const spacing = GRID * view.zoom
    const radius = Math.max(0.7, Math.min(1.5, view.zoom))
    context.fillStyle = dot
    const startX = ((view.panX % spacing) + spacing) % spacing
    const startY = ((view.panY % spacing) + spacing) % spacing
    for (let x = startX; x < rect.width; x += spacing) {
      for (let y = startY; y < rect.height; y += spacing) {
        context.beginPath()
        context.arc(x, y, radius, 0, Math.PI * 2)
        context.fill()
      }
    }
  }, [graph.theme, tick, view])

  useEffect(() => {
    const viewport = viewportRef.current
    if (!viewport) return
    const onWheel = (event: WheelEvent) => {
      event.preventDefault()
      const current = viewRef.current
      const rect = viewport.getBoundingClientRect()
      if (event.ctrlKey || event.metaKey) {
        const zoom = Math.min(2.2, Math.max(0.35, current.zoom * Math.exp(-event.deltaY * 0.002)))
        const sx = event.clientX - rect.left
        const sy = event.clientY - rect.top
        const worldX = (sx - current.panX) / current.zoom
        const worldY = (sy - current.panY) / current.zoom
        const next = { zoom, panX: sx - worldX * zoom, panY: sy - worldY * zoom }
        viewRef.current = next
        setView(next)
        return
      }
      const next = { ...current, panX: current.panX - event.deltaX, panY: current.panY - event.deltaY }
      viewRef.current = next
      setView(next)
    }
    viewport.addEventListener("wheel", onWheel, { passive: false })
    return () => viewport.removeEventListener("wheel", onWheel)
  }, [])

  useEffect(() => {
    const specs = new Map(graph.catalog?.blocks.map((block) => [block.type, block]) ?? [])
    const nearestPlug = (current: Draft, x: number, y: number): Plug | null => {
      const want = current.direction === "out" ? "in" : "out"
      let best: Plug | null = null
      let bestDist = SNAP
      for (const node of graph.nodes) {
        const spec = specs.get(node.type)
        const ports = want === "in" ? (spec?.inputs ?? []) : (spec?.outputs ?? [])
        for (const port of ports) {
          const point = portPoint(node, port.name, want, spec, viewRef.current)
          const dist = Math.hypot(point.x - x, point.y - y)
          if (dist > bestDist) continue
          bestDist = dist
          best = {
            nodeId: node.id,
            port: port.name,
            label: port.label,
            x: point.x,
            y: point.y,
            ok: node.id !== current.nodeId && port.dtype === current.dtype,
          }
        }
      }
      return best
    }
    const move = (event: PointerEvent) => {
      const current = draftRef.current
      if (!current || !viewportRef.current) return
      const rect = viewportRef.current.getBoundingClientRect()
      const x = event.clientX - rect.left
      const y = event.clientY - rect.top
      const next = { ...current, x, y, hook: nearestPlug(current, x, y) }
      draftRef.current = next
      setDraft(next)
    }
    const up = () => {
      const current = draftRef.current
      draftRef.current = null
      setDraft(null)
      const landed = current?.hook
      if (!current || !landed?.ok) return
      if (current.direction === "out") graph.connect(current.nodeId, current.port, landed.nodeId, landed.port)
      else graph.connect(landed.nodeId, landed.port, current.nodeId, current.port)
    }
    window.addEventListener("pointermove", move)
    window.addEventListener("pointerup", up)
    return () => {
      window.removeEventListener("pointermove", move)
      window.removeEventListener("pointerup", up)
    }
  }, [graph])

  function worldFrom(event: { clientX: number; clientY: number }) {
    const viewport = viewportRef.current
    const current = viewRef.current
    if (!viewport) return { x: 0, y: 0 }
    const rect = viewport.getBoundingClientRect()
    return {
      x: (event.clientX - rect.left - current.panX) / current.zoom,
      y: (event.clientY - rect.top - current.panY) / current.zoom,
    }
  }

  function onBackgroundDown(event: ReactPointerEvent<HTMLDivElement>) {
    if (event.target !== event.currentTarget) return
    event.preventDefault()
    graph.select(null)
    graph.closeInspector()
    panRef.current = { x: event.clientX, y: event.clientY, panX: viewRef.current.panX, panY: viewRef.current.panY }
    event.currentTarget.setPointerCapture(event.pointerId)
  }

  function onBackgroundMove(event: ReactPointerEvent<HTMLDivElement>) {
    const pan = panRef.current
    if (!pan) return
    const next = { ...viewRef.current, panX: pan.panX + event.clientX - pan.x, panY: pan.panY + event.clientY - pan.y }
    viewRef.current = next
    setView(next)
  }

  function onBackgroundUp() {
    panRef.current = null
  }

  function onDrop(event: React.DragEvent<HTMLDivElement>) {
    event.preventDefault()
    const point = worldFrom(event)
    const file = event.dataTransfer.files[0]
    if (file) {
      graph.placeUpload(file, point.x, point.y)
      return
    }
    const type = event.dataTransfer.getData("application/mlblox-block")
    if (type) graph.addNode(type, point.x, point.y)
  }

  const specs = new Map(graph.catalog?.blocks.map((block) => [block.type, block]) ?? [])
  const states = useMemo(() => dataStates(graph.nodes, graph.edges), [graph.nodes, graph.edges])

  return (
    <div
      className="viewport"
      ref={viewportRef}
      onPointerDown={onBackgroundDown}
      onPointerMove={onBackgroundMove}
      onPointerUp={onBackgroundUp}
      onDragOver={(event) => event.preventDefault()}
      onDrop={onDrop}
    >
      <canvas ref={canvasRef} className="plane" />
      <svg className="cables">
        {graph.edges.map((edge) => {
          const source = shownNodes.find((node) => node.id === edge.source)
          const target = shownNodes.find((node) => node.id === edge.target)
          if (!source || !target) return null
          const from = portPoint(source, edge.sourcePort, "out", specs.get(source.type), view)
          const to = portPoint(target, edge.targetPort, "in", specs.get(target.type), view)
          const dtype = specs.get(source.type)?.outputs.find((port) => port.name === edge.sourcePort)?.dtype ?? "dataset"
          const selected = graph.selectedEdgeId === edge.id
          const d = wirePath(from.x, from.y, to.x, to.y)
          return (
            <g key={edge.id}>
              <path
                d={d}
                className="cable-hit"
                onPointerDown={(event) => {
                  event.stopPropagation()
                  graph.selectEdge(edge.id)
                }}
              >
                <title>Cable. Press Delete to remove it.</title>
              </path>
              <path d={d} className={`cable ${dtype}${selected ? " selected" : ""}`} />
            </g>
          )
        })}
      </svg>
      {shownNodes.map((node) => (
        <BlockCard
          key={node.id}
          node={node}
          spec={specs.get(node.type)}
          state={states.get(node.id) ?? null}
          view={view}
          draft={draft}
          selected={graph.selectedId === node.id}
          moving={live?.id === node.id}
          result={graph.runResult?.nodes[node.id]}
          handlers={handlers}
        />
      ))}
      {draft ? <DraftCable draft={draft} nodes={shownNodes} specs={specs} view={view} /> : null}
      {graph.nodes.length === 0 ? (
        <div className="empty">
          <div className="empty-card">
            <h2>Plug blocks together and run a model.</h2>
            <p>Start from the Iris sample, or drop a CSV, JSON, Excel, or SQLite file on the plane.</p>
            <button type="button" className="primary" onClick={graph.loadExample}>
              Iris example
            </button>
          </div>
        </div>
      ) : null}
      <div className="zoom">
        <button type="button" onClick={() => setZoom(view.zoom / 1.1)} aria-label="Zoom out">
          −
        </button>
        <span>{Math.round(view.zoom * 100)}%</span>
        <button type="button" onClick={() => setZoom(view.zoom * 1.1)} aria-label="Zoom in">
          +
        </button>
      </div>
    </div>
  )

  function setZoom(nextZoom: number) {
    const viewport = viewportRef.current
    const current = viewRef.current
    if (!viewport) return
    const zoom = Math.min(2.2, Math.max(0.35, nextZoom))
    const rect = viewport.getBoundingClientRect()
    const worldX = (rect.width / 2 - current.panX) / current.zoom
    const worldY = (rect.height / 2 - current.panY) / current.zoom
    const next = { zoom, panX: rect.width / 2 - worldX * zoom, panY: rect.height / 2 - worldY * zoom }
    viewRef.current = next
    setView(next)
  }
}

const BlockCard = memo(function BlockCard({
  node,
  spec,
  state,
  view,
  draft,
  selected,
  moving,
  result,
  handlers,
}: {
  node: GraphNode
  spec: BlockSpec | undefined
  state: DataState | null
  view: View
  draft: Draft | null
  selected: boolean
  moving: boolean
  result: NodeResult | undefined
  handlers: BlockHandlers
}) {
  const status = result?.status
  const category = spec?.category ?? "data"
  const box = shownSize(node)
  const onPortDown = (port: PortSpec, event: ReactPointerEvent<HTMLDivElement>) => handlers.onPortDown(node.id, port, event)
  return (
    <article
      className={`block${selected ? " selected" : ""}${moving ? " moving" : ""}`}
      data-category={category}
      data-status={status ?? "idle"}
      style={{
        width: box.width,
        height: box.height,
        transform: `translate3d(${view.panX + node.x * view.zoom}px, ${view.panY + node.y * view.zoom}px, 0) scale(${view.zoom})`,
      }}
      onPointerDown={(event) => {
        if ((event.target as HTMLElement).closest(".port, .resize")) return
        event.preventDefault()
        event.stopPropagation()
        handlers.onBlockDown(node.id, event)
        event.currentTarget.setPointerCapture(event.pointerId)
      }}
      onPointerMove={(event) => handlers.onBlockMove(node.id, event)}
      onPointerUp={() => handlers.onBlockUp(node.id)}
      onPointerCancel={() => handlers.onBlockUp(node.id)}
      onDoubleClick={(event) => {
        if ((event.target as HTMLElement).closest(".port, .resize")) return
        handlers.onOpen(node.id)
      }}
    >
      <header>
        <span>
          <BlockMark type={node.type} />
          {categoryLabel(category)}
        </span>
        {status && status !== "ok" ? <i className={`status-dot ${status}`} /> : null}
      </header>
      <div className="face">
        <Face node={node} spec={spec} result={result} state={state} />
      </div>
      {(spec?.inputs ?? []).map((port, index, ports) => (
        <PortDot key={port.name} port={port} index={index} count={ports.length} height={box.height} nodeId={node.id} draft={draft} onPortDown={onPortDown} />
      ))}
      {(spec?.outputs ?? []).map((port, index, ports) => (
        <PortDot key={port.name} port={port} index={index} count={ports.length} height={box.height} nodeId={node.id} draft={draft} onPortDown={onPortDown} />
      ))}
      <button
        type="button"
        className="resize"
        aria-label="Resize block"
        onPointerDown={(event) => {
          event.stopPropagation()
          handlers.onResizeDown(node.id, event)
          event.currentTarget.setPointerCapture(event.pointerId)
        }}
        onPointerMove={(event) => handlers.onResizeMove(node.id, event)}
        onPointerUp={() => handlers.onResizeUp(node.id)}
        onPointerCancel={() => handlers.onResizeUp(node.id)}
      />
    </article>
  )
})

function portTone(port: PortSpec, nodeId: string, draft: Draft | null): string {
  if (!draft || port.direction === draft.direction) return ""
  const landed = draft.hook
  if (landed && landed.nodeId === nodeId && landed.port === port.name) return landed.ok ? "hook" : "miss"
  if (nodeId !== draft.nodeId && port.dtype === draft.dtype) return "live"
  return ""
}

function PortDot({
  port,
  index,
  count,
  height,
  nodeId,
  draft,
  onPortDown,
}: {
  port: PortSpec
  index: number
  count: number
  height: number
  nodeId: string
  draft: Draft | null
  onPortDown: (port: PortSpec, event: ReactPointerEvent<HTMLDivElement>) => void
}) {
  const tone = portTone(port, nodeId, draft)
  return (
    <>
      <div
        className={`port ${port.direction} ${port.dtype}${tone ? ` ${tone}` : ""}`}
        style={{ top: portOffset(index, count, height) }}
        title={port.label}
        data-port-dir={port.direction}
        data-port-node={nodeId}
        data-port-name={port.name}
        data-port-dtype={port.dtype}
        onPointerDown={(event) => {
          event.stopPropagation()
          onPortDown(port, event)
        }}
      />
      {tone ? (
        <span className={`port-label ${port.direction}`} style={{ top: portOffset(index, count, height) }}>
          {port.label}
        </span>
      ) : null}
    </>
  )
}

function DraftCable({
  draft,
  nodes,
  specs,
  view,
}: {
  draft: Draft
  nodes: GraphNode[]
  specs: Map<string, BlockSpec>
  view: View
}) {
  const node = nodes.find((item) => item.id === draft.nodeId)
  if (!node) return null
  const anchor = portPoint(node, draft.port, draft.direction, specs.get(node.type), view)
  const end = draft.hook?.ok ? draft.hook : { x: draft.x, y: draft.y }
  const from = draft.direction === "out" ? anchor : end
  const to = draft.direction === "out" ? end : anchor
  const tone = draft.hook?.ok ? "hooked" : draft.hook ? "miss" : ""
  return (
    <>
      <svg className="cable-draft" aria-hidden="true">
        <path d={wirePath(from.x, from.y, to.x, to.y)} className={`cable draft ${draft.dtype} ${tone}`} />
      </svg>
      {draft.hook ? (
        <div className={`hook-chip ${draft.hook.ok ? "ok" : "bad"}`} style={{ transform: `translate(${draft.x + 16}px, ${draft.y + 18}px)` }}>
          {draft.hook.ok ? `Hooks to ${draft.hook.label}` : `${draft.hook.label} will not take this`}
        </div>
      ) : null}
    </>
  )
}

function categoryLabel(category: string): string {
  if (category === "prepare") return "Prepare"
  if (category === "model") return "Model"
  if (category === "check") return "Check"
  return "Data"
}

export function ScoreTable({ metrics }: { metrics: MetricsView }) {
  const train = metrics.train_scores ?? []
  const test = metrics.scores ?? []
  const labels = (train.length ? train : test).map((score) => score.label)
  const trainValue = new Map(train.map((score) => [score.label, score.value]))
  const testValue = new Map(test.map((score) => [score.label, score.value]))
  if (!labels.length) return null
  return (
    <table className="score-grid">
      <thead>
        <tr>
          <th />
          <th>Train</th>
          <th>Test</th>
        </tr>
      </thead>
      <tbody>
        {labels.map((label) => (
          <tr key={label}>
            <th>{label}</th>
            <td>{formatStat(label, trainValue.get(label) ?? null)}</td>
            <td>{formatStat(label, testValue.get(label) ?? null)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function Face({
  node,
  spec,
  result,
  state,
}: {
  node: GraphNode
  spec: BlockSpec | undefined
  result: NodeResult | undefined
  state: DataState | null
}) {
  const metrics = result?.status === "ok" ? result.view?.metrics : null
  if (node.type === "metrics" && metrics) {
    return (
      <div className="face-copy scores">
        <h3>{spec?.label ?? "Metrics"}</h3>
        <ScoreTable metrics={metrics} />
      </div>
    )
  }
  const meta = faceMeta(node, result)
  const failed = result?.status === "error" || result?.status === "blocked"
  const shown = failed || node.type === "predict" ? null : (result?.data_state ?? state)
  const text = meta && shown ? `${meta.text} · ${shown}` : (meta?.text ?? shown)
  return (
    <div className="face-copy">
      <h3>{spec?.label ?? node.type}</h3>
      {text ? <p className={meta?.bad ? "bad" : ""}>{text}</p> : null}
    </div>
  )
}

function faceMeta(node: GraphNode, result: NodeResult | undefined): { text: string; bad?: boolean } | null {
  if (node.localLoading) return { text: "Reading the table…" }
  if (result?.status === "error" || result?.status === "blocked") {
    return { text: result.error ?? "This block stopped.", bad: true }
  }
  if (node.localError) return { text: node.localError, bad: true }
  const model = result?.view?.model
  if (node.type === "predict" && model) return { text: `${model.features.length} features to type` }
  if (model) return { text: [model.task, model.target].filter(Boolean).join(" · ") }
  if (isModelBlock(node.type) && node.type !== "kmeans" && node.params.target) {
    return { text: `Target ${String(node.params.target)}` }
  }
  const train = result?.previews.train
  const test = result?.previews.test
  if (train && test) return { text: `${train.row_count} train · ${test.row_count} test` }
  const profile = result?.view?.profile ?? node.localProfile
  if (profile) {
    const target = profile.suggested_target ? ` · ${profile.suggested_target}` : ""
    const task = profile.suggested_task ? ` · ${profile.suggested_task}` : ""
    return { text: `${profile.rows} rows${target}${task}` }
  }
  const preview = result?.previews.data ?? result?.previews.fit ?? result?.previews.apply ?? node.localPreview
  if (preview) return { text: `${preview.row_count} rows · ${preview.column_count} features` }
  if (node.localFileName) return { text: node.localFileName }
  return null
}
