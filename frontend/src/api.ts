// Fetch wrappers for the catalog, uploads, graph runs, and predictions.

import type {
  BuiltinPayload,
  Catalog,
  DatasetPayload,
  LibraryFile,
  LibraryPayload,
  PredictResult,
  PlotView,
  Profile,
  RunResult,
  SurfaceView,
  TablePreview,
} from "./types.ts"

export function explain(error: unknown): string {
  if (error instanceof Error) {
    if (error.message === "Failed to fetch") {
      return "Cannot reach the API. Start it with make backend, then try again."
    }
    return error.message
  }
  return "Something went wrong."
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init)
  if (!response.ok) {
    let detail = response.statusText || "Request failed"
    try {
      const body = (await response.json()) as { detail?: unknown }
      if (typeof body.detail === "string" && body.detail) detail = body.detail
    } catch {
      /* The body was not JSON. */
    }
    throw new Error(detail)
  }
  return (await response.json()) as T
}

export function fetchCatalog(): Promise<Catalog> {
  return request("/api/catalog")
}

export function fetchBuiltin(name: string): Promise<BuiltinPayload> {
  return request(`/api/builtins/${name}`)
}

export function fetchLibrary(): Promise<LibraryFile[]> {
  return request("/api/library")
}

export function fetchLibraryFile(name: string, sheet = "", query = ""): Promise<LibraryPayload> {
  const params = new URLSearchParams({ name })
  if (sheet) params.set("sheet", sheet)
  if (query) params.set("query", query)
  return request(`/api/library/file?${params.toString()}`)
}

export function uploadDataset(file: File): Promise<DatasetPayload> {
  const body = new FormData()
  body.append("file", file)
  return request("/api/datasets", { method: "POST", body })
}

export function updateSheet(datasetId: string, sheet: string): Promise<DatasetPayload> {
  return request(`/api/datasets/${datasetId}/sheet`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sheet }),
  })
}

export function previewQuery(
  datasetId: string,
  query: string,
): Promise<{ profile: Profile; preview: TablePreview; plot: PlotView; warnings: string[] }> {
  return request(`/api/datasets/${datasetId}/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
  })
}

export function runGraph(
  nodes: { id: string; type: string; params: Record<string, unknown> }[],
  edges: { id: string; source: string; source_port: string; target: string; target_port: string }[],
): Promise<RunResult> {
  return request("/api/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ nodes, edges }),
  })
}

export function fetchSurface(runId: string, nodeId: string, x: string, y: string): Promise<SurfaceView> {
  return request("/api/surface", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ run_id: runId, node_id: nodeId, x, y }),
  })
}

export function predictRow(
  runId: string,
  nodeId: string,
  values: Record<string, unknown>,
): Promise<PredictResult> {
  return request("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ run_id: runId, node_id: nodeId, values }),
  })
}
