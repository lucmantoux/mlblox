// Holds the graph, the last run, and every call the canvas makes to the API.

import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react"
import type { ReactNode } from "react"

import {
  explain,
  fetchBuiltin,
  fetchCatalog,
  fetchLibraryFile,
  previewQuery,
  runGraph as executeGraph,
  updateSheet,
  uploadDataset,
} from "./api.ts"
import { emptyNode, exampleGraph } from "./example.ts"
import { isModelBlock, schemaFromProfile, snap } from "./geometry.ts"
import type { Catalog, ColumnSchema, GraphEdge, GraphNode, RunResult } from "./types.ts"

const GRAPH_KEY = "mlblox.graph"
const SAVED_KEY = "mlblox.graphs"
const THEME_KEY = "mlblox.theme"

export type SavedGraph = {
  id: string
  name: string
  savedAt: string
  nodes: GraphNode[]
  edges: GraphEdge[]
}

export type InspectorTab = "parameters" | "visualise" | "theory" | "output"

type GraphApi = {
  catalog: Catalog | null
  catalogError: string | null
  catalogLoading: boolean
  reloadCatalog: () => void
  nodes: GraphNode[]
  edges: GraphEdge[]
  selectedId: string | null
  selectedEdgeId: string | null
  inspectorOpen: boolean
  tab: InspectorTab
  theme: "light" | "dark"
  runResult: RunResult | null
  running: boolean
  runError: string | null
  stale: boolean
  banner: string | null
  runLog: string[]
  fitToken: number
  select: (id: string | null) => void
  selectEdge: (id: string | null) => void
  openInspector: (id: string) => void
  closeInspector: () => void
  setTab: (tab: InspectorTab) => void
  toggleTheme: () => void
  addNode: (type: string, x: number, y: number) => string | null
  moveNode: (id: string, x: number, y: number) => void
  resizeNode: (id: string, width: number, height: number) => void
  removeNode: (id: string) => void
  setParam: (id: string, key: string, value: unknown) => void
  connect: (source: string, sourcePort: string, target: string, targetPort: string) => void
  removeEdge: (id: string) => void
  loadExample: () => void
  clearGraph: () => void
  savedGraphs: SavedGraph[]
  saveGraph: (name: string) => void
  loadSaved: (id: string) => void
  deleteSaved: (id: string) => void
  run: () => void
  chooseBuiltin: (id: string, name: string) => void
  chooseLibrary: (id: string, name: string, sheet?: string) => void
  uploadFile: (id: string, file: File) => void
  placeUpload: (file: File, x: number, y: number) => void
  chooseSheet: (id: string, sheet: string) => void
  previewSql: (id: string) => void
  notify: (message: string | null) => void
}

const GraphContext = createContext<GraphApi | null>(null)

export function useGraph(): GraphApi {
  const value = useContext(GraphContext)
  if (!value) throw new Error("useGraph must be used inside GraphProvider")
  return value
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null
}

function isNode(value: unknown): value is GraphNode {
  if (!isRecord(value)) return false
  return (
    typeof value.id === "string" &&
    typeof value.type === "string" &&
    typeof value.x === "number" &&
    typeof value.y === "number" &&
    typeof value.width === "number" &&
    typeof value.height === "number" &&
    isRecord(value.params)
  )
}

function isEdge(value: unknown): value is GraphEdge {
  if (!isRecord(value)) return false
  return (
    typeof value.id === "string" &&
    typeof value.source === "string" &&
    typeof value.sourcePort === "string" &&
    typeof value.target === "string" &&
    typeof value.targetPort === "string"
  )
}

function normalizeNode(node: GraphNode): GraphNode {
  const metrics = node.type === "metrics"
  return {
    ...node,
    width: metrics ? Math.max(node.width, 360) : node.width,
    height: metrics ? Math.max(node.height, 288) : node.height,
    params: node.params,
    localSchema: node.localSchema ?? null,
    localPreview: node.localPreview ?? null,
    localPlot: node.localPlot ?? null,
    localProfile: node.localProfile ?? null,
    localFileName: node.localFileName ?? null,
    localSheets: node.localSheets ?? [],
    localTables: node.localTables ?? [],
    localWarnings: node.localWarnings ?? [],
    localError: node.localError ?? null,
    localLoading: false,
  }
}

function graphFromRecord(value: Record<string, unknown>): { nodes: GraphNode[]; edges: GraphEdge[] } | null {
  if (!Array.isArray(value.nodes) || !Array.isArray(value.edges)) return null
  const nodes = value.nodes
    .filter(isNode)
    .map(normalizeNode)
    .filter((node) => node.type !== "scope" && node.type !== "denormalise")
  return { nodes, edges: migrateEdges(nodes, value.edges.filter(isEdge)) }
}

function readGraph(): { nodes: GraphNode[]; edges: GraphEdge[] } {
  try {
    const raw = localStorage.getItem(GRAPH_KEY)
    if (!raw) return { nodes: [], edges: [] }
    const parsed: unknown = JSON.parse(raw)
    if (!isRecord(parsed) || parsed.version !== 1) return { nodes: [], edges: [] }
    return graphFromRecord(parsed) ?? { nodes: [], edges: [] }
  } catch {
    return { nodes: [], edges: [] }
  }
}

function readSaved(): SavedGraph[] {
  try {
    const raw = localStorage.getItem(SAVED_KEY)
    if (!raw) return []
    const parsed: unknown = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []
    const graphs: SavedGraph[] = []
    for (const item of parsed) {
      if (!isRecord(item) || typeof item.id !== "string" || typeof item.name !== "string" || typeof item.savedAt !== "string") {
        continue
      }
      const graph = graphFromRecord(item)
      if (!graph) continue
      graphs.push({ id: item.id, name: item.name, savedAt: item.savedAt, nodes: graph.nodes, edges: graph.edges })
    }
    return graphs
  } catch {
    return []
  }
}

function datasetKey(node: GraphNode): string {
  const source = String(node.params.source ?? "builtin")
  const query = String(node.params.query ?? "")
  if (source === "library") {
    return `library:${String(node.params.library_file ?? "")}:${String(node.params.sheet ?? "")}:${query}`
  }
  if (source === "file") return `file:${String(node.params.dataset_id ?? "")}:${String(node.params.sheet ?? "")}`
  if (source === "sql") return `sql:${String(node.params.dataset_id ?? "")}:${query}`
  return `builtin:${String(node.params.builtin ?? "iris")}`
}

function downstreamIds(sourceId: string, edges: GraphEdge[]): Set<string> {
  const children = new Map<string, string[]>()
  for (const edge of edges) {
    const list = children.get(edge.source) ?? []
    list.push(edge.target)
    children.set(edge.source, list)
  }
  const seen = new Set<string>()
  const queue = [...(children.get(sourceId) ?? [])]
  while (queue.length > 0) {
    const id = queue.shift()
    if (!id || seen.has(id)) continue
    seen.add(id)
    for (const child of children.get(id) ?? []) queue.push(child)
  }
  return seen
}

function adoptNewTable(nodes: GraphNode[], edges: GraphEdge[], sourceId: string, columns: string[]): GraphNode[] {
  if (columns.length === 0) return nodes
  const last = columns[columns.length - 1]
  const present = new Set(columns)
  const affected = downstreamIds(sourceId, edges)
  return nodes.map((node) => {
    if (!affected.has(node.id)) return node
    if (node.type === "select_columns") return { ...node, params: { ...node.params, columns: [] } }
    if (node.type === "split_rows") {
      const stratify = String(node.params.stratify ?? "")
      if (!stratify || present.has(stratify)) return node
      return { ...node, params: { ...node.params, stratify: "" } }
    }
    if (!isModelBlock(node.type) || node.type === "kmeans") return node
    return { ...node, params: { ...node.params, target: last, task: "auto" } }
  })
}

function rememberTables(list: GraphNode[], keys: Map<string, string>) {
  keys.clear()
  for (const node of list) {
    if (node.type === "data_source" && (node.localSchema?.length ?? 0) > 0) keys.set(node.id, datasetKey(node))
  }
}

function columnNames(schema: ColumnSchema[] | null | undefined): string[] {
  return schema?.map((column) => column.name) ?? []
}

function migrateEdges(nodes: GraphNode[], edges: GraphEdge[]): GraphEdge[] {
  const ids = new Set(nodes.map((node) => node.id))
  const types = new Map(nodes.map((node) => [node.id, node.type]))
  const ordered = [...edges].sort((left, right) => portRank(left, types) - portRank(right, types))
  const seen = new Set<string>()
  const next: GraphEdge[] = []
  for (const edge of ordered) {
    const rewritten = rewritePort(edge, types)
    if (!ids.has(rewritten.source) || !ids.has(rewritten.target)) continue
    if (types.get(rewritten.target) === "predict" && rewritten.targetPort !== "model") continue
    const key = `${rewritten.target}:${rewritten.targetPort}`
    if (seen.has(key)) continue
    seen.add(key)
    next.push(rewritten)
  }
  return next
}

function portRank(edge: GraphEdge, types: Map<string, string>): number {
  return types.get(edge.target) === "normalize" && edge.targetPort === "apply" ? 1 : 0
}

function rewritePort(edge: GraphEdge, types: Map<string, string>): GraphEdge {
  let next = edge
  if (types.get(edge.target) === "normalize" && (edge.targetPort === "fit" || edge.targetPort === "apply")) {
    next = { ...next, targetPort: "data" }
  }
  if (types.get(edge.source) === "normalize" && (edge.sourcePort === "fit" || edge.sourcePort === "apply")) {
    next = { ...next, sourcePort: "data" }
  }
  return next
}

function readTheme(): "light" | "dark" {
  return localStorage.getItem(THEME_KEY) === "dark" ? "dark" : "light"
}

export function GraphProvider({ children }: { children: ReactNode }) {
  const tickets = useRef(new Map<string, number>())
  const [catalog, setCatalog] = useState<Catalog | null>(null)
  const [catalogError, setCatalogError] = useState<string | null>(null)
  const [catalogLoading, setCatalogLoading] = useState(true)
  const [nodes, setNodes] = useState<GraphNode[]>(() => readGraph().nodes)
  const [edges, setEdges] = useState<GraphEdge[]>(() => readGraph().edges)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null)
  const [inspectorOpen, setInspectorOpen] = useState(false)
  const [tab, setTab] = useState<InspectorTab>("parameters")
  const [theme, setTheme] = useState<"light" | "dark">(readTheme)
  const [runResult, setRunResult] = useState<RunResult | null>(null)
  const [running, setRunning] = useState(false)
  const [runError, setRunError] = useState<string | null>(null)
  const [stale, setStale] = useState(false)
  const [banner, setBanner] = useState<string | null>(null)
  const [runLog, setRunLog] = useState<string[]>([])
  const [savedGraphs, setSavedGraphs] = useState<SavedGraph[]>(readSaved)
  const [fitToken, setFitToken] = useState(0)
  const nodesRef = useRef(nodes)
  const edgesRef = useRef(edges)
  const loadedKey = useRef(new Map<string, string>())
  const seededKeys = useRef(false)
  nodesRef.current = nodes
  edgesRef.current = edges
  if (!seededKeys.current) {
    seededKeys.current = true
    rememberTables(nodes, loadedKey.current)
  }

  const touch = useCallback(() => setStale(true), [])

  const reloadCatalog = useCallback(() => {
    setCatalogLoading(true)
    setCatalogError(null)
    fetchCatalog()
      .then((payload) => {
        setCatalog(payload)
        setCatalogError(null)
      })
      .catch((error: unknown) => setCatalogError(explain(error)))
      .finally(() => setCatalogLoading(false))
  }, [])

  useEffect(() => {
    reloadCatalog()
  }, [reloadCatalog])

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    localStorage.setItem(THEME_KEY, theme)
  }, [theme])

  const pendingSave = useRef<(() => void) | null>(null)

  useEffect(() => {
    const write = () => {
      pendingSave.current = null
      const payload = {
        version: 1,
        nodes: nodes.map((node) => ({ ...node, localLoading: false })),
        edges,
      }
      localStorage.setItem(GRAPH_KEY, JSON.stringify(payload))
    }
    pendingSave.current = write
    const timer = window.setTimeout(write, 250)
    return () => window.clearTimeout(timer)
  }, [nodes, edges])

  useEffect(() => {
    const flush = () => pendingSave.current?.()
    window.addEventListener("pagehide", flush)
    return () => {
      window.removeEventListener("pagehide", flush)
      flush()
    }
  }, [])

  useEffect(() => {
    localStorage.setItem(SAVED_KEY, JSON.stringify(savedGraphs))
  }, [savedGraphs])

  const patchNode = useCallback((id: string, patch: Partial<GraphNode>) => {
    setNodes((current) => current.map((node) => (node.id === id ? { ...node, ...patch, params: patch.params ?? node.params } : node)))
  }, [])

  const nextTicket = useCallback((id: string) => {
    const ticket = (tickets.current.get(id) ?? 0) + 1
    tickets.current.set(id, ticket)
    return ticket
  }, [])

  const applyLoaded = useCallback((id: string, nextKey: string, patch: Partial<GraphNode>) => {
    const names = columnNames(patch.localSchema)
    const previous = loadedKey.current.get(id)
    const reset = names.length > 0 && previous != null && previous !== nextKey
    if (names.length > 0) loadedKey.current.set(id, nextKey)
    setNodes((current) => {
      const patched = current.map((node) =>
        node.id === id ? { ...node, ...patch, params: patch.params ?? node.params } : node,
      )
      return reset ? adoptNewTable(patched, edgesRef.current, id, names) : patched
    })
    if (!reset) return
    setRunResult(null)
    setRunError(null)
    setRunLog([])
    setStale(true)
    setBanner("Dataset changed. Feature choices were cleared, and models now use the last feature as the target.")
  }, [])

  const chooseBuiltin = useCallback(
    (id: string, name: string) => {
      const ticket = nextTicket(id)
      setNodes((current) =>
        current.map((node) =>
          node.id === id
            ? {
                ...node,
                params: { ...node.params, source: "builtin", builtin: name },
                localLoading: true,
                localError: null,
              }
            : node,
        ),
      )
      fetchBuiltin(name)
        .then((payload) => {
          if (tickets.current.get(id) !== ticket) return
          applyLoaded(id, `builtin:${name}`, {
            localSchema: schemaFromProfile(payload.profile.columns),
            localPreview: payload.preview,
            localPlot: payload.plot,
            localProfile: payload.profile,
            localFileName: payload.label,
            localSheets: [],
            localTables: [],
            localWarnings: payload.profile.warnings,
            localError: null,
            localLoading: false,
          })
        })
        .catch((error: unknown) => {
          if (tickets.current.get(id) !== ticket) return
          patchNode(id, { localError: explain(error), localLoading: false })
        })
    },
    [applyLoaded, nextTicket, patchNode],
  )

  const chooseLibrary = useCallback(
    (id: string, name: string, sheet = "") => {
      const ticket = nextTicket(id)
      setNodes((current) =>
        current.map((node) =>
          node.id === id
            ? {
                ...node,
                params: { ...node.params, source: "library", library_file: name, sheet },
                localLoading: true,
                localError: null,
              }
            : node,
        ),
      )
      const query = String(nodesRef.current.find((item) => item.id === id)?.params.query ?? "")
      fetchLibraryFile(name, sheet)
        .then((payload) => {
          if (tickets.current.get(id) !== ticket) return
          applyLoaded(id, `library:${name}:${sheet}:${query}`, {
            localSchema: payload.profile ? schemaFromProfile(payload.profile.columns) : null,
            localPreview: payload.preview,
            localPlot: payload.plot,
            localProfile: payload.profile,
            localFileName: payload.name,
            localSheets: payload.sheets,
            localTables: payload.tables,
            localWarnings: payload.warnings,
            localError: null,
            localLoading: false,
          })
        })
        .catch((error: unknown) => {
          if (tickets.current.get(id) !== ticket) return
          patchNode(id, { localError: explain(error), localLoading: false })
        })
    },
    [applyLoaded, nextTicket, patchNode],
  )

  const addNode = useCallback(
    (type: string, x: number, y: number) => {
      const spec = catalog?.blocks.find((block) => block.type === type)
      if (!spec) return null
      const params: Record<string, unknown> = {}
      for (const param of spec.params) {
        params[param.key] = Array.isArray(param.default) ? [...param.default] : param.default
      }
      const node = emptyNode(type, snap(x), snap(y), params)
      setNodes((current) => [...current, node])
      setSelectedId(node.id)
      touch()
      if (type === "data_source") chooseBuiltin(node.id, "iris")
      return node.id
    },
    [catalog, chooseBuiltin, touch],
  )

  const uploadFile = useCallback(
    (id: string, file: File) => {
      const ticket = nextTicket(id)
      patchNode(id, { localLoading: true, localError: null, localFileName: file.name })
      uploadDataset(file)
        .then((payload) => {
          if (tickets.current.get(id) !== ticket) return
          const sql = payload.kind === "sqlite"
          const table = payload.tables[0]
          const query = table ? `SELECT * FROM "${table.replaceAll('"', '""')}"` : ""
          const sheet = payload.sheets[0] ?? ""
          const current = nodesRef.current.find((node) => node.id === id)
          const params = {
            ...(current?.params ?? {}),
            source: sql ? "sql" : "file",
            dataset_id: payload.dataset_id,
            query: sql ? query : "",
            sheet,
          }
          const nextKey = sql ? `sql:${payload.dataset_id}:${query}` : `file:${payload.dataset_id}:${sheet}`
          applyLoaded(id, nextKey, {
            params,
            localSchema: payload.profile ? schemaFromProfile(payload.profile.columns) : null,
            localPreview: payload.preview,
            localPlot: payload.plot,
            localProfile: payload.profile,
            localFileName: payload.filename,
            localSheets: payload.sheets,
            localTables: payload.tables,
            localWarnings: payload.warnings,
            localError: null,
            localLoading: false,
          })
          touch()
        })
        .catch((error: unknown) => {
          if (tickets.current.get(id) !== ticket) return
          patchNode(id, { localError: explain(error), localLoading: false })
        })
    },
    [applyLoaded, nextTicket, patchNode, touch],
  )

  const placeUpload = useCallback(
    (file: File, x: number, y: number) => {
      const spec = catalog?.blocks.find((block) => block.type === "data_source")
      if (!spec) return
      const params: Record<string, unknown> = {}
      for (const param of spec.params) {
        params[param.key] = Array.isArray(param.default) ? [...param.default] : param.default
      }
      const node = emptyNode("data_source", snap(x), snap(y), params)
      setNodes((current) => [...current, node])
      setSelectedId(node.id)
      setInspectorOpen(true)
      uploadFile(node.id, file)
    },
    [catalog, uploadFile],
  )

  const chooseSheet = useCallback(
    (id: string, sheet: string) => {
      const node = nodes.find((item) => item.id === id)
      const datasetId = String(node?.params.dataset_id ?? "")
      if (!datasetId) return
      const ticket = nextTicket(id)
      setNodes((current) =>
        current.map((item) =>
          item.id === id ? { ...item, params: { ...item.params, sheet }, localLoading: true, localError: null } : item,
        ),
      )
      const source = String(node?.params.source ?? "file")
      const nextKey =
        source === "sql" ? `sql:${datasetId}:${String(node?.params.query ?? "")}` : `file:${datasetId}:${sheet}`
      updateSheet(datasetId, sheet)
        .then((payload) => {
          if (tickets.current.get(id) !== ticket) return
          applyLoaded(id, nextKey, {
            localSchema: payload.profile ? schemaFromProfile(payload.profile.columns) : null,
            localPreview: payload.preview,
            localPlot: payload.plot,
            localProfile: payload.profile,
            localSheets: payload.sheets,
            localWarnings: payload.warnings,
            localError: null,
            localLoading: false,
          })
          touch()
        })
        .catch((error: unknown) => {
          if (tickets.current.get(id) !== ticket) return
          patchNode(id, { localError: explain(error), localLoading: false })
        })
    },
    [applyLoaded, nextTicket, nodes, patchNode, touch],
  )

  const previewSql = useCallback(
    (id: string) => {
      const node = nodes.find((item) => item.id === id)
      const query = String(node?.params.query ?? "")
      if (node?.params.source === "library") {
        const name = String(node.params.library_file ?? "")
        if (!name) {
          patchNode(id, { localError: "Choose a file from the data folder." })
          return
        }
        const ticket = nextTicket(id)
        patchNode(id, { localLoading: true, localError: null })
        fetchLibraryFile(name, String(node.params.sheet ?? ""), query)
          .then((payload) => {
            if (tickets.current.get(id) !== ticket) return
            applyLoaded(id, `library:${name}:${String(node.params.sheet ?? "")}:${query}`, {
              localSchema: payload.profile ? schemaFromProfile(payload.profile.columns) : null,
              localPreview: payload.preview,
              localPlot: payload.plot,
              localProfile: payload.profile,
              localWarnings: payload.warnings,
              localError: null,
              localLoading: false,
            })
          })
          .catch((error: unknown) => {
            if (tickets.current.get(id) !== ticket) return
            patchNode(id, { localError: explain(error), localLoading: false })
          })
        return
      }
      const datasetId = String(node?.params.dataset_id ?? "")
      if (!node || !datasetId) {
        patchNode(id, { localError: "Upload a SQLite database or a SQL script first." })
        return
      }
      const ticket = nextTicket(id)
      patchNode(id, { localLoading: true, localError: null })
      const source = String(node.params.source ?? "sql")
      const nextKey =
        source === "file" ? `file:${datasetId}:${String(node.params.sheet ?? "")}` : `sql:${datasetId}:${query}`
      previewQuery(datasetId, query)
        .then((payload) => {
          if (tickets.current.get(id) !== ticket) return
          applyLoaded(id, nextKey, {
            localSchema: schemaFromProfile(payload.profile.columns),
            localPreview: payload.preview,
            localPlot: payload.plot,
            localProfile: payload.profile,
            localWarnings: payload.warnings,
            localError: null,
            localLoading: false,
          })
        })
        .catch((error: unknown) => {
          if (tickets.current.get(id) !== ticket) return
          patchNode(id, { localError: explain(error), localLoading: false })
        })
    },
    [applyLoaded, nextTicket, nodes, patchNode],
  )

  const run = useCallback(() => {
    setRunning(true)
    setRunError(null)
    executeGraph(
      nodes.map((node) => ({ id: node.id, type: node.type, params: node.params })),
      edges.map((edge) => ({
        id: edge.id,
        source: edge.source,
        source_port: edge.sourcePort,
        target: edge.target,
        target_port: edge.targetPort,
      })),
    )
      .then((result) => {
        setRunResult(result)
        setRunLog(result.log ?? [])
        setStale(false)
        setNodes((current) =>
          current.map((node) => {
            const outcome = result.nodes[node.id]
            if (node.type !== "data_source" || outcome?.status !== "ok") return node
            return {
              ...node,
              localSchema: outcome.schemas.data ?? node.localSchema,
              localPreview: outcome.previews.data ?? node.localPreview,
              localPlot: outcome.view?.plot ?? node.localPlot,
              localProfile: outcome.view?.profile ?? node.localProfile,
              localError: null,
            }
          }),
        )
        const failed = Object.values(result.nodes).filter((node) => node.status !== "ok").length
        setBanner(failed ? `${failed} ${failed === 1 ? "block needs" : "blocks need"} attention.` : "Graph ran.")
      })
      .catch((error: unknown) => {
        setRunError(explain(error))
        setRunLog([])
      })
      .finally(() => setRunning(false))
  }, [edges, nodes])

  const value = useMemo<GraphApi>(
    () => ({
      catalog,
      catalogError,
      catalogLoading,
      reloadCatalog,
      nodes,
      edges,
      selectedId,
      selectedEdgeId,
      inspectorOpen,
      tab,
      theme,
      runResult,
      running,
      runError,
      stale,
      banner,
      runLog,
      fitToken,
      select: (id) => {
        setSelectedId(id)
        setSelectedEdgeId(null)
      },
      selectEdge: (id) => {
        setSelectedEdgeId(id)
        if (id) {
          setSelectedId(null)
          setInspectorOpen(false)
        }
      },
      openInspector: (id: string) => {
        setSelectedId(id)
        setSelectedEdgeId(null)
        setInspectorOpen(true)
        setTab("parameters")
      },
      closeInspector: () => setInspectorOpen(false),
      setTab,
      toggleTheme: () => setTheme((current) => (current === "dark" ? "light" : "dark")),
      addNode,
      moveNode: (id, x, y) => {
        setNodes((current) => current.map((node) => (node.id === id ? { ...node, x, y } : node)))
      },
      resizeNode: (id, width, height) => {
        setNodes((current) => current.map((node) => (node.id === id ? { ...node, width, height } : node)))
      },
      removeNode: (id) => {
        setNodes((current) => current.filter((node) => node.id !== id))
        setEdges((current) => current.filter((edge) => edge.source !== id && edge.target !== id))
        setSelectedId((current) => (current === id ? null : current))
        setSelectedEdgeId(null)
        setInspectorOpen((open) => (selectedId === id ? false : open))
        loadedKey.current.delete(id)
        touch()
      },
      setParam: (id, key, value) => {
        setNodes((current) =>
          current.map((node) => (node.id === id ? { ...node, params: { ...node.params, [key]: value } } : node)),
        )
        touch()
      },
      connect: (source, sourcePort, target, targetPort) => {
        setEdges((current) => [
          ...current.filter((edge) => !(edge.target === target && edge.targetPort === targetPort)),
          { id: crypto.randomUUID().replaceAll("-", "").slice(0, 12), source, sourcePort, target, targetPort },
        ])
        setBanner(null)
        touch()
      },
      removeEdge: (id) => {
        setEdges((current) => current.filter((edge) => edge.id !== id))
        setSelectedEdgeId((current) => (current === id ? null : current))
        touch()
      },
      loadExample: () => {
        const graph = exampleGraph()
        setNodes(graph.nodes)
        setEdges(graph.edges)
        setRunResult(null)
        setRunError(null)
        setStale(false)
        setSelectedId("ex_knn")
        setSelectedEdgeId(null)
        setInspectorOpen(false)
        setRunLog([])
        loadedKey.current.clear()
        setBanner("Iris example loaded. Press Run.")
        setFitToken((current) => current + 1)
        chooseBuiltin("ex_data", "iris")
      },
      clearGraph: () => {
        setNodes([])
        setEdges([])
        setRunResult(null)
        setRunError(null)
        setRunLog([])
        loadedKey.current.clear()
        setStale(false)
        setSelectedId(null)
        setSelectedEdgeId(null)
        setInspectorOpen(false)
        setBanner(null)
      },
      savedGraphs,
      saveGraph: (name) => {
        const trimmed = name.trim()
        if (!trimmed || nodes.length === 0) return
        const snapshot = nodes.map((node) => ({ ...node, localLoading: false }))
        setSavedGraphs((current) => {
          const existing = current.find((item) => item.name === trimmed)
          const next: SavedGraph = {
            id: existing?.id ?? crypto.randomUUID().replaceAll("-", "").slice(0, 12),
            name: trimmed,
            savedAt: new Date().toISOString(),
            nodes: snapshot,
            edges,
          }
          return [next, ...current.filter((item) => item.name !== trimmed)].slice(0, 20)
        })
        setRunLog([])
        setBanner(`Saved ${trimmed}.`)
      },
      loadSaved: (id) => {
        const found = savedGraphs.find((item) => item.id === id)
        if (!found) return
        setNodes(found.nodes)
        setEdges(found.edges)
        rememberTables(found.nodes, loadedKey.current)
        setRunResult(null)
        setRunError(null)
        setRunLog([])
        setStale(false)
        setSelectedId(null)
        setSelectedEdgeId(null)
        setInspectorOpen(false)
        setBanner(`Loaded ${found.name}. Press Run.`)
        setFitToken((current) => current + 1)
      },
      deleteSaved: (id) => {
        setSavedGraphs((current) => current.filter((item) => item.id !== id))
      },
      run,
      chooseBuiltin,
      chooseLibrary,
      uploadFile,
      placeUpload,
      chooseSheet,
      previewSql,
      notify: (message) => {
        setBanner(message)
        if (!message) {
          setRunError(null)
          setRunLog([])
        }
      },
    }),
    [
      addNode,
      banner,
      catalog,
      catalogError,
      catalogLoading,
      chooseBuiltin,
      chooseLibrary,
      chooseSheet,
      edges,
      fitToken,
      inspectorOpen,
      nodes,
      placeUpload,
      previewSql,
      reloadCatalog,
      run,
      runError,
      runLog,
      runResult,
      running,
      savedGraphs,
      selectedEdgeId,
      selectedId,
      stale,
      tab,
      theme,
      touch,
      uploadFile,
    ],
  )

  return <GraphContext.Provider value={value}>{children}</GraphContext.Provider>
}
