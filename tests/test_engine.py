"""Tests for the inference engine components."""

import uuid
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.engine.batch_processor import BatchRequest
from src.engine.model_registry import ModelInfo, ModelRegistry


# ---------------------------------------------------------------------------
# TRTEngine spec tests (require GPU + TensorRT, so conditionally skipped)
# ---------------------------------------------------------------------------

_HAS_CUDA = False
try:
    import torch
    _HAS_CUDA = torch.cuda.is_available()
except ImportError:
    pass

_skip_no_gpu = pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU not available")


@_skip_no_gpu
class TestTRTEngineSpecs:
    """Tests for TRTEngine input/output spec introspection (GPU required)."""

    def test_trt_engine_input_spec(self):
        """get_input_spec() returns list of dicts with name, shape, dtype."""
        from src.engine.trt_engine import TRTEngine

        # We cannot easily create a real engine without a .plan file,
        # so we mock the internal engine object.
        engine = TRTEngine.__new__(TRTEngine)
        engine._loaded = True
        engine._engine = MagicMock()
        engine._context = MagicMock()

        # Simulate a single input tensor
        import tensorrt as trt
        engine._engine.num_io_tensors = 1
        engine._engine.get_tensor_name.return_value = "input_0"
        engine._engine.get_tensor_mode.return_value = trt.TensorIOMode.INPUT
        engine._engine.get_tensor_shape.return_value = (-1, 3, 224, 224)
        engine._engine.get_tensor_dtype.return_value = trt.DataType.FLOAT

        specs = engine.get_input_spec()
        assert len(specs) == 1
        assert specs[0]["name"] == "input_0"
        assert specs[0]["shape"] == (-1, 3, 224, 224)
        assert specs[0]["dtype"] == np.float32

    def test_trt_engine_output_spec(self):
        """get_output_spec() returns list of dicts with name, shape, dtype."""
        from src.engine.trt_engine import TRTEngine

        engine = TRTEngine.__new__(TRTEngine)
        engine._loaded = True
        engine._engine = MagicMock()
        engine._context = MagicMock()

        import tensorrt as trt
        engine._engine.num_io_tensors = 1
        engine._engine.get_tensor_name.return_value = "output_0"
        engine._engine.get_tensor_mode.return_value = trt.TensorIOMode.OUTPUT
        engine._engine.get_tensor_shape.return_value = (-1, 1000)
        engine._engine.get_tensor_dtype.return_value = trt.DataType.FLOAT

        specs = engine.get_output_spec()
        assert len(specs) == 1
        assert specs[0]["name"] == "output_0"
        assert specs[0]["shape"] == (-1, 1000)
        assert specs[0]["dtype"] == np.float32


# ---------------------------------------------------------------------------
# MemoryPool tests (require GPU + PyCUDA)
# ---------------------------------------------------------------------------

@_skip_no_gpu
class TestMemoryPool:
    """Tests for MemoryPool allocation and tracking."""

    def test_memory_pool_allocate_release(self):
        """Allocating and releasing a buffer should update pool state."""
        from src.engine.memory_manager import MemoryPool

        pool = MemoryPool()
        buf = pool.allocate(1024)
        assert buf is not None

        usage = pool.get_usage()
        assert usage["outstanding_buffers"] == 1
        assert usage["current_bytes"] == 1024

        pool.release(buf)
        usage = pool.get_usage()
        assert usage["outstanding_buffers"] == 0
        assert usage["pool_buffers"] == 1

        pool.cleanup()

    def test_memory_pool_usage_tracking(self):
        """get_usage() should accurately report allocation statistics."""
        from src.engine.memory_manager import MemoryPool

        pool = MemoryPool()

        usage = pool.get_usage()
        assert usage["current_bytes"] == 0
        assert usage["peak_bytes"] == 0
        assert usage["pool_buffers"] == 0
        assert usage["outstanding_buffers"] == 0

        buf1 = pool.allocate(512)
        buf2 = pool.allocate(256)

        usage = pool.get_usage()
        assert usage["current_bytes"] == 768
        assert usage["peak_bytes"] == 768
        assert usage["outstanding_buffers"] == 2

        pool.release(buf1)
        usage = pool.get_usage()
        assert usage["outstanding_buffers"] == 1
        assert usage["pool_buffers"] == 1
        # peak_bytes should still reflect the peak
        assert usage["peak_bytes"] == 768

        pool.release(buf2)
        pool.cleanup()


# ---------------------------------------------------------------------------
# BatchRequest tests (no GPU needed)
# ---------------------------------------------------------------------------

class TestBatchRequest:
    """Tests for the BatchRequest dataclass."""

    def test_batch_request_creation(self):
        """BatchRequest should have sensible defaults."""
        req = BatchRequest()
        assert isinstance(req.request_id, str)
        assert len(req.request_id) == 32  # uuid4 hex
        assert req.inputs == {}
        assert req.future is None

    def test_batch_request_with_inputs(self):
        """BatchRequest should store provided inputs."""
        data = {"input": np.zeros((1, 3, 224, 224), dtype=np.float32)}
        req = BatchRequest(request_id="test-123", inputs=data)
        assert req.request_id == "test-123"
        assert "input" in req.inputs
        assert req.inputs["input"].shape == (1, 3, 224, 224)

    def test_batch_request_unique_ids(self):
        """Each BatchRequest should generate a unique default ID."""
        ids = {BatchRequest().request_id for _ in range(100)}
        assert len(ids) == 100


# ---------------------------------------------------------------------------
# ModelInfo tests (no GPU needed)
# ---------------------------------------------------------------------------

class TestModelInfo:
    """Tests for the ModelInfo dataclass."""

    def test_model_info_creation(self):
        """ModelInfo should store fields with correct defaults."""
        info = ModelInfo(name="resnet50", version="1", engine_path="/models/resnet.plan")
        assert info.name == "resnet50"
        assert info.version == "1"
        assert info.engine_path == "/models/resnet.plan"
        assert info.precision == "fp16"
        assert info.input_specs == []
        assert info.output_specs == []
        assert info.loaded_at is None
        assert info.status == "unloaded"

    def test_model_info_custom_precision(self):
        """ModelInfo should accept custom precision values."""
        info = ModelInfo(
            name="bert", version="2", engine_path="bert.plan", precision="int8"
        )
        assert info.precision == "int8"


# ---------------------------------------------------------------------------
# ModelRegistry tests (no GPU needed for basic operations)
# ---------------------------------------------------------------------------

class TestModelRegistry:
    """Tests for ModelRegistry initialization and listing."""

    def test_model_registry_creation(self, temp_dir):
        """ModelRegistry should initialize with an empty model directory."""
        registry = ModelRegistry(str(temp_dir))
        models = registry.list_models()
        assert isinstance(models, list)

    def test_model_registry_list_empty(self, temp_dir):
        """list_models() should return an empty list when no models are registered."""
        registry = ModelRegistry(str(temp_dir))
        models = registry.list_models()
        assert len(models) == 0

    def test_model_registry_nonexistent_dir(self, tmp_path):
        """ModelRegistry should handle nonexistent directories gracefully."""
        registry = ModelRegistry(str(tmp_path / "nonexistent"))
        models = registry.list_models()
        assert len(models) == 0

    def test_model_registry_get_model_not_loaded(self, temp_dir):
        """get_model() should raise KeyError for models that aren't loaded."""
        registry = ModelRegistry(str(temp_dir))
        with pytest.raises(KeyError):
            registry.get_model("nonexistent")

    def test_model_registry_is_ready_false(self, temp_dir):
        """is_ready() should return False for unloaded models."""
        registry = ModelRegistry(str(temp_dir))
        assert registry.is_ready("nonexistent") is False
