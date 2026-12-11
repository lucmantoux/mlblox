# Architecture

## Stack

- **Frontend:** React 19, TypeScript, and Vite, managed with pnpm. The plane, cables, and plots are drawn by hand (canvas and inline SVG), with KaTeX for equations. No chart or graph library.
- **Backend:** Python 3.12, FastAPI, pandas, scikit-learn, and XGBoost, managed with uv from the repository root.

## Layout

```
Makefile, README.md, pyproject.toml, uv.lock, .env.example
data/                 tables listed under the Imported source
docs/                 this documentation
backend/mlblox/
  main.py             HTTP routes, kept thin; maps errors to clear HTTP codes
  schemas.py          request and response models (Pydantic)
  service.py          what each route does
  engine.py           runs a graph: checks it, orders it, runs each block
  catalog.py          every block: ports, parameters, defaults, theory text
  modeling.py         target and task checks, preprocessing, fitting, prediction
  scoring.py          train and test scores
  compat.py           decides which tasks a target allows
  ingest.py           reads files and SQLite, runs safe SELECTs
  library.py          the data/ folder
  builtins.py         the sample tables
  profile.py          column kinds and the suggested target
  tables.py           a table plus its Normalise scale
  surface.py          class regions and curves for the Visualise tab
  store.py            uploads and trained runs on disk
  settings.py         values from .env
backend/tests/        pytest suites
frontend/src/
  App.tsx             toolbar, banner and training log, palette, saved graphs
  Canvas.tsx          the plane: blocks, cables, pan and zoom, drop
  Inspector.tsx       Parameters, Visualise, Theory, Output tabs
  state.tsx           graph state, runs, dataset changes, saving
  geometry.ts         port positions and the columns each block will output
  api.ts, types.ts    calls to the API and their types
```

## How a run works

1. The canvas sends the whole graph (blocks with their parameters, and cables) to `POST /api/run`.
2. `engine.run_graph` checks that every cable joins matching port types and that there is no loop, then orders the blocks.
3. Each block runs once with its inputs. Tables travel as a `Table`: a pandas frame plus, after Normalise, the scale recipe that produced it. A block that fails is reported with its reason; blocks after it are skipped.
4. Each model is fitted as one scikit-learn pipeline: fill empty cells, optionally standardise, encode categories, then the estimator. Its training scores are stored on the fitted model.
5. All fitted models of the run are saved together on disk under a run id.
6. The response has every block's status, notes, table preview, and view (scores, model summary, plots), plus the training log.

Predict and Visualise send the run id and block id back, and the API loads that fitted model from disk.

## Cache

`store.py` keeps files under `.cache/mlblox/` (or `MLBLOX_CACHE`):

- Uploads: the original bytes, the parsed table, and a small description, under a random id.
- Runs: one file per run with its fitted models. Only the newest 8 runs are kept (`MLBLOX_RUNS_KEPT`); asking an older run to predict says it expired.

Sample tables are kept in memory after the first load, and every block gets its own copy, so one block cannot change another's data. Uploads are not cleaned up automatically; delete `.cache/mlblox/` to clear them.

## HTTP API

| Method and path | Purpose |
|---|---|
| `GET /api/health` | Liveness check |
| `GET /api/catalog` | Every block with its ports, parameters, and theory |
| `GET /api/builtins` | The sample tables |
| `GET /api/builtins/{name}` | Profile, preview, and plot of a sample |
| `GET /api/library` | Files in `data/` |
| `GET /api/library/file?name=&sheet=&query=` | Profile and preview of a file in `data/` |
| `POST /api/datasets` | Upload a file |
| `POST /api/datasets/{id}/sheet` | Switch an uploaded Excel file to another sheet |
| `POST /api/datasets/{id}/query` | Preview a `SELECT` on an uploaded database |
| `POST /api/run` | Run a graph |
| `POST /api/predict` | Predict one typed row with a model from a run |
| `POST /api/surface` | Class regions or a curve for the Visualise tab |

Errors: a problem with the user's data or a block's settings returns 400 with a readable message; an invalid graph (wrong cable, loop) returns 422; anything unexpected returns 500 with a generic message and is logged. A block that fails inside a run does not fail the request: it comes back with status `error` and its reason.

In development, the canvas calls `/api` on its own address and Vite forwards it to the API.
