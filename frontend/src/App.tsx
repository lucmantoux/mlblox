// Shell around the dotted plane: palette, run button, and inspector.

import { useEffect, useState } from "react"

import Canvas from "./Canvas.tsx"
import Inspector from "./Inspector.tsx"
import { BlockMark } from "./logos.tsx"
import { GraphProvider, useGraph } from "./state.tsx"

export default function App() {
  return (
    <GraphProvider>
      <Shell />
    </GraphProvider>
  )
}

function Shell() {
  const graph = useGraph()
  useEffect(() => {
    const onSelectStart = (event: Event) => {
      const target = event.target
      if (target instanceof Element && target.closest("input, textarea, select, .inspector-body")) return
      event.preventDefault()
    }
    document.addEventListener("selectstart", onSelectStart)
    return () => document.removeEventListener("selectstart", onSelectStart)
  }, [])

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Backspace" && event.key !== "Delete") return
      const target = event.target
      if (!(target instanceof HTMLElement)) return
      if (target.closest("input, textarea, select") || target.isContentEditable) return
      if (graph.selectedEdgeId) {
        event.preventDefault()
        graph.removeEdge(graph.selectedEdgeId)
        return
      }
      if (!graph.selectedId) return
      event.preventDefault()
      graph.removeNode(graph.selectedId)
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [graph])

  const message = graph.runError ?? graph.banner
  const [logOpen, setLogOpen] = useState(true)
  const hasLog =
    graph.runLog.length > 0 && !graph.runError && (message?.startsWith("Graph ran") || message?.includes("need"))
  const detailOpen = graph.inspectorOpen && graph.selectedId != null
  const columns = detailOpen ? "232px minmax(0, 1fr) 380px" : "232px minmax(0, 1fr)"

  return (
    <div className="app">
      <header className="toolbar">
        <strong className="wordmark">mlblox</strong>
        <button type="button" className="primary" disabled={graph.running || graph.nodes.length === 0} onClick={graph.run}>
          {graph.running ? "Running…" : graph.stale && graph.runResult ? "Run again" : "Run"}
        </button>
        <button type="button" onClick={graph.loadExample}>
          Iris example
        </button>
        <button type="button" onClick={graph.clearGraph} disabled={graph.nodes.length === 0}>
          Clear
        </button>
        <GraphsMenu />
        <span className="spacer" />
        <button type="button" onClick={graph.toggleTheme}>
          {graph.theme === "dark" ? "Light" : "Dark"}
        </button>
      </header>
      {message ? (
        <div className={`banner-bar${graph.runError ? " bad" : ""}`}>
          <div className="banner-line">
            <button type="button" className="banner-dismiss" onClick={() => graph.notify(null)}>
              {message}
            </button>
            {hasLog ? (
              <button type="button" className="log-toggle" onClick={() => setLogOpen((open) => !open)}>
                {logOpen ? "Hide log" : "Show log"}
              </button>
            ) : null}
          </div>
          {hasLog && logOpen ? (
            <ol className="run-log">
              {graph.runLog.map((line, index) => (
                <li key={`${index}-${line}`}>{line}</li>
              ))}
            </ol>
          ) : null}
        </div>
      ) : null}
      <div className="workspace" style={{ gridTemplateColumns: columns }}>
        <Palette />
        <Canvas />
        <Inspector />
      </div>
    </div>
  )
}

function GraphsMenu() {
  const graph = useGraph()
  const [open, setOpen] = useState(false)
  const [name, setName] = useState("")
  return (
    <div className="graphs">
      <button type="button" onClick={() => setOpen((value) => !value)}>
        Graphs
      </button>
      {open ? (
        <div className="graphs-menu">
          <form
            onSubmit={(event) => {
              event.preventDefault()
              graph.saveGraph(name)
              setName("")
            }}
          >
            <input
              value={name}
              placeholder="Name this graph"
              onChange={(event) => setName(event.target.value)}
            />
            <button type="submit" disabled={!name.trim() || graph.nodes.length === 0}>
              Save
            </button>
          </form>
          {graph.savedGraphs.length === 0 ? <p className="help">No saved graphs yet.</p> : null}
          {graph.savedGraphs.map((item) => (
            <div className="graphs-row" key={item.id}>
              <button
                type="button"
                onClick={() => {
                  graph.loadSaved(item.id)
                  setOpen(false)
                }}
              >
                {item.name}
              </button>
              <button type="button" className="danger" onClick={() => graph.deleteSaved(item.id)}>
                Delete
              </button>
            </div>
          ))}
        </div>
      ) : null}
    </div>
  )
}

function Palette() {
  const graph = useGraph()
  if (graph.catalogLoading) return <aside className="palette">Loading blocks…</aside>
  if (graph.catalogError || !graph.catalog) {
    return (
      <aside className="palette">
        <p className="banner bad">{graph.catalogError ?? "The block list did not load."}</p>
        <button type="button" onClick={graph.reloadCatalog}>
          Try again
        </button>
      </aside>
    )
  }
  return (
    <aside className="palette">
      {graph.catalog.categories.map((category) => (
        <section key={category.id}>
          <h2>{category.label}</h2>
          {graph.catalog?.blocks
            .filter((block) => block.category === category.id)
            .map((block) => (
              <button
                key={block.type}
                type="button"
                className="palette-item"
                draggable
                onDragStart={(event) => event.dataTransfer.setData("application/mlblox-block", block.type)}
                onClick={() => {
                  const column = graph.nodes.length % 5
                  graph.addNode(block.type, 64 + column * 28, 64 + column * 28)
                }}
              >
                <BlockMark type={block.type} />
                <span className="palette-copy">
                  <strong>{block.label}</strong>
                  <span>{block.blurb}</span>
                </span>
              </button>
            ))}
        </section>
      ))}
    </aside>
  )
}
