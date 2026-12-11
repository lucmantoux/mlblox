// Block marks from the Carbon icon set (Apache-2.0, IBM).
// https://github.com/carbon-design-system/carbon/tree/main/packages/icons

import type { ReactNode } from "react"

function paths(items: string[]): ReactNode {
  return items.map((d) => <path key={d} fill="currentColor" d={d} />)
}

const MARKS: Record<string, ReactNode> = {
  data_source: paths([
    "M8 18h4v2H8zm6 0h4v2h-4zm-6-4h4v2H8zm6 8h4v2h-4zm6-8h4v2h-4zm0 8h4v2h-4z",
    "M27 3H5a2.003 2.003 0 0 0-2 2v22a2.003 2.003 0 0 0 2 2h22a2.003 2.003 0 0 0 2-2V5a2.003 2.003 0 0 0-2-2m0 2v4H5V5ZM5 27V11h22v16Z",
  ]),
  pca: (
    <>
      <path fill="currentColor" d="M4 28V4h2v22h22v2Z" />
      <circle cx="10" cy="22" r="1.7" fill="currentColor" />
      <circle cx="15" cy="16" r="1.7" fill="currentColor" />
      <circle cx="21" cy="12" r="1.7" fill="currentColor" />
      <circle cx="26" cy="8" r="1.7" fill="currentColor" />
      <path fill="currentColor" d="m8.2 24.4 18-16 1.3 1.5-18 16z" />
    </>
  ),
  normalize: paths([
    "M13 17H7a2 2 0 0 0-2 2v6a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2v-6a2 2 0 0 0-2-2m-6 8v-6h6v6Z",
    "M19 21v2h6a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2H11a2 2 0 0 0-2 2v6h2V7h14v14",
  ]),
  split_rows: paths([
    "M15 20h2v4h-2zm0-6h2v4h-2zm0-6h2v4h-2z",
    "M28 16A12.01 12.01 0 0 0 17 4.05V2h-2v2.05a11.99 11.99 0 0 0 0 23.9V30h2v-2.05A12.01 12.01 0 0 0 28 16M16 26a10 10 0 1 1 10-10a10.01 10.01 0 0 1-10 10",
  ]),
  select_columns: paths(["M24 4h2v24h-2zm-6 2v20h-4V6zm0-2h-4a2 2 0 0 0-2 2v20a2 2 0 0 0 2 2h4a2 2 0 0 0 2-2V6a2 2 0 0 0-2-2M6 4h2v24H6z"]),
  stack_rows: paths([
    "M16 24a1 1 0 0 1-.474-.12l-13-7l.948-1.76L16 21.864l12.526-6.744l.948 1.76l-13 7A1 1 0 0 1 16 24",
    "M16 30a1 1 0 0 1-.474-.12l-13-7l.948-1.76L16 27.864l12.526-6.744l.948 1.76l-13 7A1 1 0 0 1 16 30m0-12a1 1 0 0 1-.474-.12l-13-7a1 1 0 0 1 0-1.76l13-7a1 1 0 0 1 .948 0l13 7a1 1 0 0 1 0 1.76l-13 7A1 1 0 0 1 16 18M5.11 10L16 15.864L26.89 10L16 4.136Z",
  ]),
  linear: (
    <>
      <circle cx="26" cy="22" r="2" fill="currentColor" />
      <circle cx="20" cy="22" r="2" fill="currentColor" />
      <circle cx="14" cy="6" r="2" fill="currentColor" />
      <circle cx="8" cy="6" r="2" fill="currentColor" />
      <path fill="currentColor" d="M8.234 24a8.99 8.99 0 0 0 8.538-6.154l2.353-7.06A6.99 6.99 0 0 1 25.766 6H30V4h-4.234a8.99 8.99 0 0 0-8.538 6.154l-2.353 7.06A6.99 6.99 0 0 1 8.234 22H4V2H2v26c0 1.103.897 2 2 2h26v-2H4v-4z" />
    </>
  ),
  knn: (
    <>
      <path fill="currentColor" d="M30 30H4a2 2 0 0 1-2-2V2h2v26h26Z" />
      <circle cx="10" cy="22" r="2" fill="currentColor" />
      <circle cx="14" cy="15" r="2" fill="currentColor" />
      <circle cx="22" cy="15" r="2" fill="currentColor" />
      <circle cx="26" cy="6" r="2" fill="currentColor" />
      <circle cx="14" cy="8" r="2" fill="currentColor" />
    </>
  ),
  kmeans: paths([
    "M19 13V9H9v10h4v4h10V13Zm-8-2h6v6h-6Zm10 10h-6v-2h4v-4h2Z",
    "M30 8V2h-6v2H8V2H2v6h2v16H2v6h6v-2h16v2h6v-6h-2V8Zm-4-4h2v2h-2ZM4 4h2v2H4Zm2 24H4v-2h2Zm22 0h-2v-2h2Zm-2-4h-2v2H8v-2H6V8h2V6h16v2h2Z",
  ]),
  tree: paths(["M30 12V4h-8v3h-4a2 2 0 0 0-2 2v6h-6v-3H2v8h8v-3h6v6a2 2 0 0 0 2 2h4v3h8v-8h-8v3h-4V9h4v3ZM8 18H4v-4h4Zm16 4h4v4h-4Zm0-16h4v4h-4Z"]),
  random_forest: paths(["M30 20v-8h-8v3h-5V7a2 2 0 0 0-2-2h-5V2H2v8h8V7h5v18a2 2 0 0 0 2 2h5v3h8v-8h-8v3h-5v-8h5v3ZM8 8H4V4h4Zm16 16h4v4h-4Zm0-10h4v4h-4Z"]),
  xgboost: paths(["M20 8v2h6.586L18 18.586l-4.293-4.293a1 1 0 0 0-1.414 0L2 24.586L3.414 26L13 16.414l4.293 4.293a1 1 0 0 0 1.414 0L28 11.414V18h2V8Z"]),
  svm: (
    <>
      <circle cx="26" cy="18" r="4" fill="currentColor" />
      <circle cx="18" cy="26" r="4" fill="currentColor" />
      <path fill="currentColor" d="M2 28.586L28.586 2L30 3.414L3.414 30zM14 10c-2.206 0-4-1.794-4-4s1.794-4 4-4s4 1.794 4 4s-1.794 4-4 4m0-6c-1.103 0-2 .897-2 2s.897 2 2 2s2-.897 2-2s-.897-2-2-2M6 18c-2.206 0-4-1.794-4-4s1.794-4 4-4s4 1.794 4 4s-1.794 4-4 4m0-6c-1.103 0-2 .897-2 2s.897 2 2 2s2-.897 2-2s-.897-2-2-2" />
    </>
  ),
  neural_net: paths(["M26 14a2 2 0 0 0 2-2V6a2 2 0 0 0-2-2h-6a2 2 0 0 0-2 2v6a2 2 0 0 0 2 2h2v4.1a5 5 0 0 0-3.9 3.9H14v-2a2 2 0 0 0-2-2h-2v-4.1a5 5 0 1 0-2 0V18H6a2 2 0 0 0-2 2v6a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2v-2h4.1a5 5 0 1 0 5.9-5.9V14ZM6 9a3 3 0 1 1 3 3a3 3 0 0 1-3-3m6 17H6v-6h6Zm14-3a3 3 0 1 1-3-3a3 3 0 0 1 3 3M20 6h6v6h-6Z"]),
  metrics: paths([
    "m25.586 8l3-3L30 6.411l-3 3.001zM16 20.5l-5-4.961l1.59-1.57l3.41 3.38L23.41 10L25 11.579z",
    "M4 28v-2.587L10.414 19L9 17.585l-5 5V2H2v26a2 2 0 0 0 2 2h26v-2Z",
  ]),
  predict: paths([
    "M16 8a5.99 5.99 0 0 0 9.471 4.885L28.586 16L30 14.586l-3.115-3.115A5.997 5.997 0 1 0 16 8zm2 0a4 4 0 1 1 4 4a4.005 4.005 0 0 1-4-4z",
    "M11 24h10v2H11z",
    "M13 28h6v2h-6z",
    "M10.815 18.14A7.185 7.185 0 0 1 8 12a8.005 8.005 0 0 1 6-7.737L13.614 2.3A10.009 10.009 0 0 0 6 12a9.18 9.18 0 0 0 3.46 7.616C10.472 20.551 11 21.081 11 22h2c0-1.84-1.11-2.866-2.185-3.86z",
    "M23.05 16a9.6 9.6 0 0 1-1.872 2.143C20.107 19.135 19 20.16 19 22h2c0-.92.526-1.45 1.535-2.386a10.966 10.966 0 0 0 2.369-2.833z",
  ]),
}

export function BlockMark({ type }: { type: string }) {
  const mark = MARKS[type]
  if (!mark) return null
  return (
    <svg className="mark" viewBox="0 0 32 32" aria-hidden="true">
      {mark}
    </svg>
  )
}
