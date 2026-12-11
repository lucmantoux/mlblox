// Grid snapping, block sizes, port positions, and the column schema that flows along wires.

import type { ColumnSchema, DataState, GraphEdge, GraphNode } from "./types.ts"

export const GRID = 24

export function snap(value: number): number {
  return Math.round(value / GRID) * GRID
}

export function clamp(value: number, low: number, high: number): number {
  return Math.min(high, Math.max(low, value))
}

export const METRICS_MIN = { width: 360, height: 288 }

export function defaultSize(type: string): { width: number; height: number } {
  if (type === "data_source") return { width: 264, height: 192 }
  if (type === "metrics") return METRICS_MIN
  return { width: 240, height: 156 }
}

export function shownSize(node: { type: string; width: number; height: number }): { width: number; height: number } {
  if (node.type !== "metrics") return { width: node.width, height: node.height }
  return {
    width: Math.max(node.width, METRICS_MIN.width),
    height: Math.max(node.height, METRICS_MIN.height),
  }
}

export function portOffset(index: number, count: number, height: number): number {
  const top = 52
  const bottom = Math.max(top + 12, height - 20)
  if (count <= 1) return (top + bottom) / 2
  return top + ((bottom - top) * index) / (count - 1)
}

export function newId(): string {
  return crypto.randomUUID().replaceAll("-", "").slice(0, 12)
}

export function schemaFromProfile(columns: { name: string; kind: string; unique: number }[]): ColumnSchema[] {
  return columns.map((column) => ({ name: column.name, kind: column.kind, unique: column.unique }))
}

export function propagateSchemas(
  nodes: GraphNode[],
  edges: GraphEdge[],
): Map<string, Record<string, ColumnSchema[]>> {
  const result = new Map<string, Record<string, ColumnSchema[]>>()
  const indegree = new Map(nodes.map((node) => [node.id, 0]))
  const children = new Map(nodes.map((node) => [node.id, [] as string[]]))
  for (const edge of edges) {
    indegree.set(edge.target, (indegree.get(edge.target) ?? 0) + 1)
    children.get(edge.source)?.push(edge.target)
  }
  const queue = nodes.filter((node) => (indegree.get(node.id) ?? 0) === 0).map((node) => node.id)
  const order: string[] = []
  while (queue.length) {
    const current = queue.shift()
    if (!current) break
    order.push(current)
    for (const child of children.get(current) ?? []) {
      indegree.set(child, (indegree.get(child) ?? 1) - 1)
      if (indegree.get(child) === 0) queue.push(child)
    }
  }
  if (order.length !== nodes.length) return result
  const byId = new Map(nodes.map((node) => [node.id, node]))
  for (const id of order) {
    const node = byId.get(id)
    if (!node) continue
    const incoming: Record<string, ColumnSchema[]> = {}
    for (const edge of edges.filter((edge) => edge.target === id)) {
      incoming[edge.targetPort] = result.get(edge.source)?.[edge.sourcePort] ?? []
    }
    result.set(id, outputSchemas(node, incoming))
  }
  return result
}

function outputSchemas(node: GraphNode, incoming: Record<string, ColumnSchema[]>): Record<string, ColumnSchema[]> {
  if (node.type === "data_source") return { data: node.localSchema ?? [] }
  if (node.type === "split_rows") {
    const schema = incoming.data ?? []
    return { train: schema, test: schema }
  }
  if (node.type === "select_columns") {
    const input = incoming.data ?? []
    const chosen = stringList(node.params.columns)
    if (!chosen.length) return { data: input }
    if (node.params.mode === "drop") return { data: input.filter((column) => !chosen.includes(column.name)) }
    const kept = chosen
      .map((name) => input.find((column) => column.name === name))
      .filter((column): column is ColumnSchema => column !== undefined)
    return { data: kept }
  }
  if (node.type === "stack_rows") return { data: unionSchemas(incoming.top ?? [], incoming.bottom ?? []) }
  if (node.type === "normalize") return { data: incoming.data ?? [] }
  if (node.type === "pca") return { data: pcaSchema(incoming.data ?? [], node) }
  if (node.type === "predict") return {}
  if (node.type === "kmeans") {
    const input = incoming.data ?? []
    return { data: [...input.filter((column) => column.name !== "cluster"), { name: "cluster", kind: "numeric", unique: null }] }
  }
  return {}
}

function pcaSchema(input: ColumnSchema[], node: GraphNode): ColumnSchema[] {
  const keepLast = node.params.keep_last !== false
  const requested = Number(node.params.components ?? 2)
  const count = Number.isFinite(requested) ? Math.max(1, Math.min(10, Math.round(requested))) : 2
  const last = keepLast ? input.at(-1) : undefined
  const body = last ? input.slice(0, -1) : input
  const numeric = body.filter((column) => column.kind === "numeric")
  const others = body.filter((column) => column.kind !== "numeric")
  const width = Math.max(1, Math.min(count, numeric.length || count))
  const components = Array.from({ length: width }, (_, index) => ({
    name: `PC${index + 1}`,
    kind: "numeric",
    unique: null,
  }))
  return [...components, ...others, ...(last ? [last] : [])]
}

function unionSchemas(left: ColumnSchema[], right: ColumnSchema[]): ColumnSchema[] {
  const map = new Map<string, ColumnSchema>()
  for (const column of [...left, ...right]) {
    const existing = map.get(column.name)
    if (!existing) map.set(column.name, column)
    else if (existing.kind !== column.kind) map.set(column.name, { ...column, kind: "categorical", unique: null })
  }
  return [...map.values()]
}

const MODEL_TYPES = new Set(["linear", "knn", "kmeans", "tree", "random_forest", "xgboost", "svm", "neural_net"])

export function isModelBlock(type: string): boolean {
  return MODEL_TYPES.has(type)
}

export function dataStates(nodes: GraphNode[], edges: GraphEdge[]): Map<string, DataState | null> {
  const byId = new Map(nodes.map((node) => [node.id, node]))
  const memo = new Map<string, DataState | null>()
  const visiting = new Set<string>()

  function incoming(node: GraphNode, port: string): DataState | null {
    const edge = edges.find((item) => item.target === node.id && item.targetPort === port)
    if (!edge || !byId.has(edge.source)) return null
    return stateOf(edge.source)
  }

  function resolve(node: GraphNode): DataState | null {
    if (node.type === "data_source") return "raw"
    if (node.type === "normalize") return incoming(node, "data") == null ? null : "normalised"
    if (node.type === "pca") return incoming(node, "data") == null ? null : "raw"
    if (
      node.type === "split_rows" ||
      node.type === "select_columns" ||
      node.type === "metrics" ||
      MODEL_TYPES.has(node.type)
    ) {
      return incoming(node, "data")
    }
    if (node.type === "stack_rows") {
      const top = incoming(node, "top")
      const bottom = incoming(node, "bottom")
      if (top && bottom && top !== bottom) return null
      return top ?? bottom
    }
    return null
  }

  function stateOf(id: string): DataState | null {
    if (memo.has(id)) return memo.get(id) ?? null
    if (visiting.has(id)) return null
    visiting.add(id)
    const node = byId.get(id)
    const value = node ? resolve(node) : null
    visiting.delete(id)
    memo.set(id, value)
    return value
  }

  for (const node of nodes) stateOf(node.id)
  return memo
}

export function stringList(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  return value.map((item) => String(item))
}

export function formatStat(label: string, value: number | null): string {
  if (value == null || Number.isNaN(value)) return "—"
  if (label === "Accuracy" || label === "F1" || label === "Precision" || label === "Recall") {
    return `${Math.round(value * 1000) / 10}%`
  }
  return value.toFixed(3)
}
