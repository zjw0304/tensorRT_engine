"""Shared test fixtures for the TensorRT inference engine test suite."""

import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest

from src.utils.config import (
    AppConfig,
    BatchingConfig,
    EngineConfig,
    GpuConfig,
    MonitoringConfig,
    ServerConfig,
)


@pytest.fixture(scope="session")
def sample_onnx_model(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Create a minimal ONNX model (single linear layer) and return its path.

    The model computes ``Y = X @ W + B`` where X is (batch, 4), W is (4, 2),
    B is (2,), producing output Y of shape (batch, 2).
    """
    tmp_dir = tmp_path_factory.mktemp("onnx_models")
    model_path = str(tmp_dir / "test_linear.onnx")

    # Inputs / outputs
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, 4])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None, 2])

    # Weight initializer (4 x 2)
    W_init = numpy_helper_make(
        "W", np.random.randn(4, 2).astype(np.float32)
    )
    # Bias initializer (2,)
    B_init = numpy_helper_make(
        "B", np.random.randn(2).astype(np.float32)
    )

    # Nodes
    matmul_node = helper.make_node("MatMul", inputs=["X", "W"], outputs=["XW"])
    add_node = helper.make_node("Add", inputs=["XW", "B"], outputs=["Y"])

    graph = helper.make_graph(
        [matmul_node, add_node],
        "test_linear_graph",
        [X],
        [Y],
        initializer=[W_init, B_init],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, model_path)
    return model_path


def numpy_helper_make(name: str, arr: np.ndarray) -> TensorProto:
    """Create an ONNX TensorProto initializer from a numpy array."""
    tensor = onnx.numpy_helper.from_array(arr, name=name)
    return tensor


@pytest.fixture
def test_config() -> AppConfig:
    """Return an AppConfig with test-appropriate settings."""
    return AppConfig(
        server=ServerConfig(host="127.0.0.1", port=0, workers=1, log_level="warning"),
        engine=EngineConfig(
            default_precision="fp32",
            max_batch_size=4,
            max_workspace_size_gb=1,
            builder_optimization_level=1,
            use_cuda_graph=False,
            warmup_iterations=1,
            timing_cache_path="",
        ),
        batching=BatchingConfig(
            enabled=False,
            max_batch_size=4,
            max_queue_delay_ms=5.0,
            preferred_batch_sizes=[1, 2, 4],
        ),
        monitoring=MonitoringConfig(
            prometheus_enabled=False,
            prometheus_port=0,
            log_inference_latency=False,
            log_gpu_memory=False,
        ),
        gpu=GpuConfig(device_id=0, memory_pool_size_mb=64, use_pinned_memory=False),
        model_repository="",
        auto_load=False,
    )


@pytest.fixture
def temp_dir(tmp_path: Path) -> Path:
    """Provide a temporary directory for test artifacts."""
    return tmp_path
