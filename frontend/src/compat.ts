// A canvas-side hint of whether a chosen task will be refused. The server decision is the one that counts.

import type { ColumnSchema } from "./types.ts"

export type TaskHint = { tone: "info" | "good" | "bad"; text: string }

const CLASS_NAME =
  /(^|_)(class|classes|label|labels|species|diagnosis|category|outcome|gender|sex|type|variety|cultivar)($|_)/
const QUANTITY_NAME =
  /(^|_)(price|age|score|rating|count|amount|progression|year|size|length|width|height|weight|temperature|sales|wage|income|cost|duration)($|_)/

export function taskHint(column: ColumnSchema | undefined, task: string): TaskHint {
  if (!column) {
    return {
      tone: "info",
      text: "No target chosen. mlblox will guess, then refuse a task the feature cannot support.",
    }
  }
  const choice = task || "auto"
  if (column.kind === "categorical" || column.kind === "boolean" || column.kind === "text") {
    if (choice === "regression") {
      return { tone: "bad", text: `Regression will be refused. ${column.name} looks like classes, not a quantity.` }
    }
    return {
      tone: "good",
      text: `${column.name} looks like classes. Auto will classify, and regression will be refused.`,
    }
  }
  if (column.kind === "datetime") {
    if (choice === "classification") {
      return { tone: "bad", text: `Classification will be refused. ${column.name} is a date.` }
    }
    return { tone: "good", text: `${column.name} is a date. Auto will predict it as a point in time.` }
  }
  if (column.unique == null) {
    return {
      tone: "info",
      text: "mlblox counts the distinct values when you run, and refuses a task that does not fit.",
    }
  }
  if (column.unique <= 1) {
    return { tone: "bad", text: `${column.name} never changes, so there is nothing to predict.` }
  }
  const role = columnRole(column.name)
  if (column.unique <= 8 && role !== "quantity") {
    if (choice === "regression") {
      return {
        tone: "bad",
        text: `Regression will be refused. ${column.name} has only ${column.unique} values, so they behave as class labels.`,
      }
    }
    return {
      tone: "good",
      text: `${column.name} has ${column.unique} values. Auto will classify, and regression will be refused.`,
    }
  }
  if (column.unique <= 20 && role === "class") {
    if (choice === "regression") {
      return { tone: "bad", text: `Regression will be refused. ${column.name} looks like a label.` }
    }
    return { tone: "good", text: `${column.name} looks like a label. Auto will classify.` }
  }
  if (column.unique > 20) {
    if (choice === "classification") {
      return {
        tone: "bad",
        text: `Classification will be refused. ${column.name} has ${column.unique} different numbers, so it is a measurement.`,
      }
    }
    return {
      tone: "good",
      text: `${column.name} has ${column.unique} different numbers. Auto will regress, and classification will be refused.`,
    }
  }
  if (role === "quantity" && choice === "classification") {
    return { tone: "info", text: `${column.name} looks like a measurement. Auto will regress, and classification stays available.` }
  }
  return {
    tone: "info",
    text: `${column.name} can be read as classes or as a score. Auto picks one, and an impossible choice is refused.`,
  }
}

function columnRole(name: string): "class" | "quantity" | "plain" {
  const token = `_${name.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "")}_`
  if (CLASS_NAME.test(token)) return "class"
  if (QUANTITY_NAME.test(token)) return "quantity"
  return "plain"
}
