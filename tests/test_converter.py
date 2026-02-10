"""Tests for the model conversion pipeline."""

import os
import tempfile

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn

from src.converter.base import ConversionConfig
from src.converter.onnx_converter import OnnxConverter
from src.converter.pytorch_converter import PyTorchConverter


# ---------------------------------------------------------------------------
# ConversionConfig tests
# ---------------------------------------------------------------------------

class TestConversionConfig:
    """Tests for ConversionConfig dataclass defaults and fields."""

    def test_conversion_config_defaults(self):
        """Verify ConversionConfig has expected default values."""
        cfg = ConversionConfig(input_path="/tmp/in.onnx", output_path="/tmp/out.plan")
        assert cfg.precision == "fp16"
        assert cfg.max_batch_size == 32
        assert cfg.dynamic_shapes is None
        assert cfg.calibration_data_path is None
        assert cfg.optimization_level == 3
        assert cfg.workspace_size_gb == 4
        assert cfg.timing_cache_path is None

    def test_conversion_config_precision_options(self):
        """Verify precision can be set to various valid strings."""
        for prec in ("fp32", "fp16", "int8"):
            cfg = ConversionConfig(
                input_path="model.onnx", output_path="model.plan", precision=prec
            )
            assert cfg.precision == prec

    def test_conversion_config_custom_values(self):
        """Verify custom values are stored correctly."""
        shapes = {"input": {"min": (1, 3, 224, 224), "opt": (4, 3, 224, 224), "max": (16, 3, 224, 224)}}
        cfg = ConversionConfig(
            input_path="a.onnx",
            output_path="a.plan",
            precision="int8",
            max_batch_size=64,
            dynamic_shapes=shapes,
            calibration_data_path="/data/calib",
            optimization_level=5,
            workspace_size_gb=8,
            timing_cache_path="/cache/timing.cache",
        )
        assert cfg.max_batch_size == 64
        assert cfg.dynamic_shapes == shapes
        assert cfg.calibration_data_path == "/data/calib"
        assert cfg.optimization_level == 5
        assert cfg.workspace_size_gb == 8
        assert cfg.timing_cache_path == "/cache/timing.cache"


# ---------------------------------------------------------------------------
# OnnxConverter tests
# ---------------------------------------------------------------------------

class TestOnnxConverter:
    """Tests for OnnxConverter validation and metadata extraction."""

    def test_onnx_validate_valid_model(self, sample_onnx_model: str):
        """OnnxConverter.validate() should return True for a valid ONNX model."""
        converter = OnnxConverter()
        assert converter.validate(sample_onnx_model) is True

    def test_onnx_validate_invalid_model(self, temp_dir):
        """OnnxConverter.validate() should return False for an invalid file."""
        bad_file = str(temp_dir / "not_a_model.onnx")
        with open(bad_file, "wb") as f:
            f.write(b"this is not a valid onnx model")

        converter = OnnxConverter()
        assert converter.validate(bad_file) is False

    def test_onnx_validate_nonexistent_file(self):
        """OnnxConverter.validate() should return False for a missing file."""
        converter = OnnxConverter()
        assert converter.validate("/nonexistent/path/model.onnx") is False

    def test_onnx_get_metadata(self, sample_onnx_model: str):
        """get_metadata() should return input/output specs and opset version."""
        converter = OnnxConverter()
        metadata = converter.get_metadata(sample_onnx_model)

        assert "inputs" in metadata
        assert "outputs" in metadata
        assert "opset_version" in metadata

        # The test model has one input named "X" and one output named "Y".
        assert len(metadata["inputs"]) >= 1
        input_names = [inp["name"] for inp in metadata["inputs"]]
        assert "X" in input_names

        assert len(metadata["outputs"]) >= 1
        output_names = [out["name"] for out in metadata["outputs"]]
        assert "Y" in output_names

        # Check that dtype is reported
        for inp in metadata["inputs"]:
            assert "dtype" in inp
            assert "shape" in inp

        assert metadata["opset_version"] == 17


# ---------------------------------------------------------------------------
# PyTorchConverter tests
# ---------------------------------------------------------------------------

class _SimpleMLP(nn.Module):
    """Minimal MLP for testing PyTorch export."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(8, 2)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


class TestPyTorchConverter:
    """Tests for PyTorchConverter export and validation."""

    def test_pytorch_converter_export_to_onnx(self, temp_dir):
        """export_to_onnx() should produce a valid ONNX file."""
        model = _SimpleMLP()
        model.eval()
        sample_input = torch.randn(1, 4)
        output_path = str(temp_dir / "exported.onnx")

        converter = PyTorchConverter()
        result_path = converter.export_to_onnx(
            model=model,
            sample_input=sample_input,
            output_path=output_path,
        )

        assert os.path.isfile(result_path)
        # Verify the output is a valid ONNX model
        onnx_model = onnx.load(result_path)
        onnx.checker.check_model(onnx_model)

    def test_pytorch_converter_validate_valid_model(self, temp_dir):
        """validate() should return True for a saved PyTorch model."""
        model = _SimpleMLP()
        model_path = str(temp_dir / "model.pt")
        torch.save(model, model_path)

        converter = PyTorchConverter()
        assert converter.validate(model_path) is True

    def test_pytorch_converter_validate_invalid_file(self, temp_dir):
        """validate() should return False for a non-PyTorch file."""
        bad_path = str(temp_dir / "bad.pt")
        with open(bad_path, "w") as f:
            f.write("not a pytorch model")

        converter = PyTorchConverter()
        assert converter.validate(bad_path) is False

    def test_pytorch_converter_validate_wrong_extension(self, temp_dir):
        """validate() should return False for wrong file extension."""
        bad_path = str(temp_dir / "model.txt")
        with open(bad_path, "w") as f:
            f.write("not a model")

        converter = PyTorchConverter()
        assert converter.validate(bad_path) is False

    def test_pytorch_converter_validate_nonexistent(self):
        """validate() should return False for a nonexistent file."""
        converter = PyTorchConverter()
        assert converter.validate("/nonexistent/model.pt") is False

    def test_pytorch_converter_get_metadata(self, temp_dir):
        """get_metadata() should return parameter count and format info."""
        model = _SimpleMLP()
        model_path = str(temp_dir / "model_meta.pt")
        torch.save(model, model_path)

        converter = PyTorchConverter()
        meta = converter.get_metadata(model_path)

        assert meta["format"] == "eager"
        assert meta["module_type"] == "_SimpleMLP"
        assert meta["parameters"] > 0
        # fc1: 4*8 + 8 = 40, fc2: 8*2 + 2 = 18, total = 58
        assert meta["parameters"] == 58
