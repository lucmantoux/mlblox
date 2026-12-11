# Configuration

Settings live in `.env` at the repository root. `make install` creates it from `.env.example`. `.env` is ignored by git; `.env.example` is the shared copy and explains each value. Leave a value empty to use its default.

mlblox calls no external service, so there are no API keys. A future secret belongs in `.env`, never in code.

| Variable | Default | Controls |
|---|---|---|
| `API_HOST`, `API_PORT` | `127.0.0.1`, `8787` | Where the Python API listens |
| `FRONTEND_HOST`, `FRONTEND_PORT` | `127.0.0.1`, `5173` | Where the canvas runs; it forwards `/api` to `API_HOST:API_PORT` |
| `MLBLOX_CORS_ORIGINS` | localhost and 127.0.0.1 on `FRONTEND_PORT` | Browser addresses allowed to call the API, comma-separated |
| `MLBLOX_CACHE` | `.cache/mlblox` | Folder for uploads and trained runs |
| `MLBLOX_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, or `ERROR` |
| `MLBLOX_MAX_UPLOAD_MB` | `50` | Largest upload |
| `MLBLOX_MAX_ROWS` | `100000` | Rows read from any table |
| `MLBLOX_RUNS_KEPT` | `8` | Trained runs kept on disk |
| `MLBLOX_PARALLEL_ROWS` | `8000` | Training rows from which forests and XGBoost use every core (speed only; results do not change) |
| `MLBLOX_SVM_MAX_ROWS` | `5000` | Largest training table SVM accepts |

Who reads what:

- The **Makefile** loads `.env`, so `make backend`, `make frontend`, and `make dev` use these ports and pass every variable on.
- The **API** reads them once at start-up in `backend/mlblox/settings.py`. Restart it after editing `.env`; its auto-reload only watches code.
- The **canvas** reads `.env` in `frontend/vite.config.ts` for its own address and the API address.
