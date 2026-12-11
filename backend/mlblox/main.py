"""HTTP API: health, the block catalog, dataset upload, graph runs, and single-row prediction."""

import logging

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from mlblox.errors import BlockError, GraphError, UserDataError
from mlblox.schemas import (
    BuiltinInfo,
    BuiltinResponse,
    CatalogResponse,
    DatasetResponse,
    GraphPayload,
    HealthResponse,
    LibraryFile,
    LibraryResponse,
    PredictRequest,
    PredictResponse,
    SurfaceRequest,
    SurfaceResponse,
    QueryRequest,
    QueryResponse,
    RunResponse,
    SheetRequest,
)
from mlblox import service
from mlblox.settings import CORS_ORIGINS, LOG_LEVEL, MAX_BYTES, MAX_UPLOAD_MB

logging.basicConfig(level=LOG_LEVEL)
logger = logging.getLogger("mlblox")

app = FastAPI(title="mlblox", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.get("/api/catalog", response_model=CatalogResponse)
def get_catalog() -> CatalogResponse:
    return _call(service.get_catalog)


@app.get("/api/builtins", response_model=list[BuiltinInfo])
def builtins() -> list[BuiltinInfo]:
    return _call(service.list_builtins)


@app.get("/api/builtins/{name}", response_model=BuiltinResponse)
def builtin(name: str) -> BuiltinResponse:
    return _call(lambda: service.builtin_dataset(name))


@app.get("/api/library", response_model=list[LibraryFile])
def library() -> list[LibraryFile]:
    return _call(service.library_files)


@app.get("/api/library/file", response_model=LibraryResponse)
def library_file(name: str, sheet: str = "", query: str = "") -> LibraryResponse:
    return _call(lambda: service.library_dataset(name, sheet or None, query))


@app.post("/api/datasets", response_model=DatasetResponse)
def upload_dataset(file: UploadFile) -> DatasetResponse:
    content = file.file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(status_code=413, detail=f"Files are limited to {MAX_UPLOAD_MB} MB.")
    return _call(lambda: service.upload_file(file.filename or "upload", content))


@app.post("/api/datasets/{dataset_id}/sheet", response_model=DatasetResponse)
def update_sheet(dataset_id: str, body: SheetRequest) -> DatasetResponse:
    return _call(lambda: service.change_sheet(dataset_id, body))


@app.post("/api/datasets/{dataset_id}/query", response_model=QueryResponse)
def query_database(dataset_id: str, body: QueryRequest) -> QueryResponse:
    return _call(lambda: service.preview_query(dataset_id, body))


@app.post("/api/run", response_model=RunResponse)
def run(graph: GraphPayload) -> RunResponse:
    return _call(lambda: service.execute(graph))


@app.post("/api/surface", response_model=SurfaceResponse)
def surface(body: SurfaceRequest) -> SurfaceResponse:
    return _call(lambda: service.surface(body))


@app.post("/api/predict", response_model=PredictResponse)
def predict(body: PredictRequest) -> PredictResponse:
    return _call(lambda: service.predict(body))


def _call(func):
    try:
        return func()
    except (UserDataError, BlockError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GraphError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Request failed")
        raise HTTPException(status_code=500, detail="Something went wrong while handling that request.") from exc
