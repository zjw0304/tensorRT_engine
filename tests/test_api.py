"""Tests for the FastAPI inference server."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.schemas import (
    InferInput,
    InferOutput,
    InferRequest,
    InferResponse,
)
from src.api.server import app


@pytest.fixture
def mock_registry():
    """Create a mock ModelRegistry with no models loaded."""
    registry = MagicMock()
    registry.list_models.return_value = []
    registry.get_engine.return_value = None
    return registry


@pytest.fixture
def client(mock_registry):
    """Create a FastAPI TestClient with a mock registry attached."""
    app.state.registry = mock_registry
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


# ---------------------------------------------------------------------------
# Health endpoints
# ---------------------------------------------------------------------------

class TestHealthEndpoints:
    """Tests for health/liveness/readiness probes."""

    def test_health_live(self, client):
        """GET /v2/health/live should always return 200 when server is up."""
        resp = client.get("/v2/health/live")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ready"

    def test_health_ready_no_models(self, client):
        """GET /v2/health/ready should return 503 when no models are loaded."""
        resp = client.get("/v2/health/ready")
        assert resp.status_code == 503


# ---------------------------------------------------------------------------
# Model management endpoints
# ---------------------------------------------------------------------------

class TestModelEndpoints:
    """Tests for model listing and retrieval."""

    def test_list_models_empty(self, client):
        """GET /v2/models should return an empty list when no models exist."""
        resp = client.get("/v2/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []

    def test_get_model_not_found(self, client):
        """GET /v2/models/<name> should return 404 for unknown models."""
        resp = client.get("/v2/models/nonexistent")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Inference endpoint
# ---------------------------------------------------------------------------

class TestInferenceEndpoint:
    """Tests for the inference endpoint."""

    def test_infer_model_not_found(self, client):
        """POST infer on an unloaded model should return 404."""
        payload = {
            "inputs": [
                {
                    "name": "input",
                    "shape": [1, 4],
                    "datatype": "FP32",
                    "data": [0.0, 0.0, 0.0, 0.0],
                }
            ]
        }
        resp = client.post("/v2/models/nonexistent/infer", json=payload)
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Schema serialization
# ---------------------------------------------------------------------------

class TestSchemas:
    """Tests for Pydantic schema serialization and deserialization."""

    def test_infer_request_schema(self):
        """InferRequest should serialize and deserialize correctly."""
        req = InferRequest(
            id="req-001",
            inputs=[
                InferInput(
                    name="input_0",
                    shape=[1, 3, 224, 224],
                    datatype="FP32",
                    data=[0.0] * (1 * 3 * 224 * 224),
                )
            ],
        )
        data = req.model_dump()
        assert data["id"] == "req-001"
        assert len(data["inputs"]) == 1
        assert data["inputs"][0]["name"] == "input_0"
        assert data["inputs"][0]["datatype"] == "FP32"

        # Round-trip
        restored = InferRequest(**data)
        assert restored.id == req.id
        assert restored.inputs[0].name == "input_0"

    def test_infer_response_schema(self):
        """InferResponse should serialize correctly."""
        resp = InferResponse(
            id="resp-001",
            model_name="resnet50",
            outputs=[
                InferOutput(
                    name="output_0",
                    shape=[1, 1000],
                    datatype="FP32",
                    data=[0.0] * 1000,
                )
            ],
        )
        data = resp.model_dump()
        assert data["id"] == "resp-001"
        assert data["model_name"] == "resnet50"
        assert len(data["outputs"]) == 1
        assert data["outputs"][0]["shape"] == [1, 1000]

    def test_infer_request_optional_id(self):
        """InferRequest.id should default to None when not provided."""
        req = InferRequest(
            inputs=[
                InferInput(name="x", shape=[1], datatype="FP32", data=[1.0])
            ]
        )
        assert req.id is None
