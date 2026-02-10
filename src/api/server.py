"""FastAPI-based inference server implementing the KServe v2 protocol."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import generate_latest

from src.api.schemas import (
    ErrorResponse,
    HealthResponse,
    InferOutput,
    InferRequest,
    InferResponse,
    ModelListResponse,
    ModelMetadata,
    list_to_numpy,
    numpy_to_list,
)
from src.utils.logger import get_logger
from src.utils.profiler import InferenceProfiler

logger = get_logger(__name__)
profiler = InferenceProfiler()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage startup and shutdown of the application."""
    logger.info("TensorRT inference server starting up")
    yield
    logger.info("TensorRT inference server shutting down")
    registry = getattr(app.state, "registry", None)
    if registry is not None:
        for name in list(registry.list_models()):
            try:
                registry.unload_model(name)
            except Exception:
                logger.exception("Error unloading model %s during shutdown", name)


app = FastAPI(
    title="TensorRT Inference Engine",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------

@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(error=str(exc.status_code), message=str(exc.detail)).model_dump(),
    )


@app.exception_handler(ValueError)
async def value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content=ErrorResponse(error="invalid_input", message=str(exc)).model_dump(),
    )


@app.exception_handler(Exception)
async def general_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(error="internal_error", message=str(exc)).model_dump(),
    )


# ---------------------------------------------------------------------------
# Health endpoints
# ---------------------------------------------------------------------------

@app.get("/v2/health/live", response_model=HealthResponse)
async def health_live() -> HealthResponse:
    """Liveness probe -- always ready if server is up."""
    return HealthResponse(status="ready")


@app.get("/v2/health/ready", response_model=HealthResponse)
async def health_ready(request: Request) -> HealthResponse:
    """Readiness probe -- checks if at least one model is loaded."""
    registry = getattr(request.app.state, "registry", None)
    if registry is None or len(registry.list_models()) == 0:
        raise HTTPException(status_code=503, detail="No models loaded")
    return HealthResponse(status="ready")


# ---------------------------------------------------------------------------
# Model management endpoints
# ---------------------------------------------------------------------------

@app.get("/v2/models", response_model=ModelListResponse)
async def list_models(request: Request) -> ModelListResponse:
    """List all loaded models."""
    registry = request.app.state.registry
    models: list[ModelMetadata] = []
    for name in registry.list_models():
        engine = registry.get_engine(name)
        meta = _engine_metadata(name, engine)
        models.append(meta)
    return ModelListResponse(models=models)


@app.get("/v2/models/{model_name}", response_model=ModelMetadata)
async def get_model_metadata(model_name: str, request: Request) -> ModelMetadata:
    """Return metadata for a specific model."""
    registry = request.app.state.registry
    engine = registry.get_engine(model_name)
    if engine is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
    return _engine_metadata(model_name, engine)


@app.post("/v2/models/{model_name}/load")
async def load_model(model_name: str, body: dict[str, Any], request: Request) -> dict:
    """Load a model engine from disk."""
    engine_path: str = body.get("engine_path", "")
    version: str = body.get("version", "1")
    if not engine_path:
        raise HTTPException(status_code=400, detail="engine_path is required")

    registry = request.app.state.registry
    try:
        registry.load_model(model_name, engine_path, version=version)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    profiler.record_model_loaded(len(registry.list_models()))
    logger.info("Model '%s' loaded from %s (version %s)", model_name, engine_path, version)
    return {"status": "loaded", "model_name": model_name}


@app.delete("/v2/models/{model_name}/unload")
async def unload_model(model_name: str, request: Request) -> dict:
    """Unload a model and free resources."""
    registry = request.app.state.registry
    engine = registry.get_engine(model_name)
    if engine is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
    try:
        registry.unload_model(model_name)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    profiler.record_model_loaded(len(registry.list_models()))
    logger.info("Model '%s' unloaded", model_name)
    return {"status": "unloaded", "model_name": model_name}


# ---------------------------------------------------------------------------
# Inference endpoint
# ---------------------------------------------------------------------------

@app.post("/v2/models/{model_name}/infer", response_model=InferResponse)
async def infer(model_name: str, body: InferRequest, request: Request) -> InferResponse:
    """Run inference on a loaded model."""
    registry = request.app.state.registry
    engine = registry.get_engine(model_name)
    if engine is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")

    # Convert input data from lists to numpy arrays
    inputs: dict[str, Any] = {}
    batch_size = 1
    for inp in body.inputs:
        arr = list_to_numpy(inp.data, inp.shape, inp.datatype)
        inputs[inp.name] = arr
        if len(inp.shape) > 0:
            batch_size = inp.shape[0]

    # Run inference
    start = time.perf_counter()
    success = True
    try:
        outputs = engine.infer(inputs)
    except Exception as exc:
        success = False
        latency = time.perf_counter() - start
        profiler.record_inference(model_name, latency, batch_size, success=False)
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    latency = time.perf_counter() - start
    profiler.record_inference(model_name, latency, batch_size, success=True)

    # Build response
    request_id = body.id or str(uuid.uuid4())
    result_outputs: list[InferOutput] = []
    for name, arr in outputs.items():
        data, shape, dtype_str = numpy_to_list(arr)
        result_outputs.append(InferOutput(name=name, shape=shape, datatype=dtype_str, data=data))

    return InferResponse(id=request_id, model_name=model_name, outputs=result_outputs)


# ---------------------------------------------------------------------------
# Metrics endpoint
# ---------------------------------------------------------------------------

@app.get("/metrics")
async def metrics() -> PlainTextResponse:
    """Expose Prometheus metrics."""
    return PlainTextResponse(generate_latest().decode("utf-8"), media_type="text/plain; version=0.0.4")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _engine_metadata(name: str, engine: Any) -> ModelMetadata:
    """Build ``ModelMetadata`` from an engine instance."""
    input_info: list[dict] = []
    output_info: list[dict] = []
    if hasattr(engine, "input_spec"):
        for spec in engine.input_spec:
            input_info.append({"name": spec.get("name", ""), "shape": spec.get("shape", []), "datatype": spec.get("dtype", "FP32")})
    if hasattr(engine, "output_spec"):
        for spec in engine.output_spec:
            output_info.append({"name": spec.get("name", ""), "shape": spec.get("shape", []), "datatype": spec.get("dtype", "FP32")})

    versions: list[str] = []
    if hasattr(engine, "version"):
        versions.append(str(engine.version))

    return ModelMetadata(
        name=name,
        versions=versions,
        platform="tensorrt",
        inputs=input_info,
        outputs=output_info,
    )
