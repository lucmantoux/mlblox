// The Iris example graph: a built-in table, a train/test split, k-nearest neighbors, metrics, and a row to type.

import { defaultSize, newId } from "./geometry.ts"
import type { GraphEdge, GraphNode } from "./types.ts"

function node(id: string, type: string, x: number, y: number, params: Record<string, unknown>): GraphNode {
  const size = defaultSize(type)
  return {
    id,
    type,
    x,
    y,
    width: size.width,
    height: size.height,
    params,
    localSchema: null,
    localPreview: null,
    localPlot: null,
    localProfile: null,
    localFileName: null,
    localSheets: [],
    localTables: [],
    localWarnings: [],
    localError: null,
    localLoading: false,
  }
}

export function exampleGraph(): { nodes: GraphNode[]; edges: GraphEdge[] } {
  return {
    nodes: [
      node("ex_data", "data_source", 48, 96, {
        source: "builtin",
        builtin: "iris",
        dataset_id: "",
        sheet: "",
        query: "",
      }),
      node("ex_split", "split_rows", 360, 120, {
        test_size: 0.25,
        shuffle: true,
        seed: 0,
        stratify: "species",
      }),
      node("ex_knn", "knn", 672, 48, {
        target: "species",
        task: "auto",
        n_neighbors: 5,
        weights: "uniform",
        scale_numeric: true,
        drop_identifiers: true,
      }),
      node("ex_metrics", "metrics", 960, 48, {}),
      node("ex_predict", "predict", 960, 280, {}),
    ],
    edges: [
      edge("ex_data", "data", "ex_split", "data"),
      edge("ex_split", "train", "ex_knn", "data"),
      edge("ex_knn", "model", "ex_metrics", "model"),
      edge("ex_split", "test", "ex_metrics", "data"),
      edge("ex_knn", "model", "ex_predict", "model"),
    ],
  }
}

function edge(source: string, sourcePort: string, target: string, targetPort: string): GraphEdge {
  return { id: newId(), source, sourcePort, target, targetPort }
}

export function emptyNode(type: string, x: number, y: number, params: Record<string, unknown>): GraphNode {
  return node(newId(), type, x, y, params)
}
