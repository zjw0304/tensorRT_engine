"""PyTorch to TensorRT model converter (via ONNX intermediate)."""

import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from src.converter.base import ConversionConfig, ModelConverter
from src.converter.onnx_converter import OnnxConverter

logger = logging.getLogger(__name__)


class PyTorchConverter(ModelConverter):
    """Convert PyTorch models to TensorRT via an ONNX intermediate step."""

    def __init__(self) -> None:
        self._onnx_converter = OnnxConverter()

    def convert(self, config: ConversionConfig) -> str:
        """Convert a PyTorch model (.pt/.pth) to a TensorRT engine.

        The model is first exported to ONNX, then the ONNX model is
        converted to TensorRT using :class:`OnnxConverter`.

        Args:
            config: Conversion configuration. ``input_path`` should point
                to a saved PyTorch model file.

        Returns:
            Path to the serialised TensorRT engine file.
        """
        logger.info("Starting PyTorch -> TensorRT conversion: %s", config.input_path)

        model = self._load_model(config.input_path)

        # Determine sample input shape from dynamic_shapes or fall back to a
        # default batch-of-one placeholder.
        sample_input = self._make_sample_input(config)

        # Build dynamic_axes dict for torch.onnx.export from config.
        dynamic_axes = self._build_dynamic_axes(config, model, sample_input)

        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = os.path.join(tmpdir, "model.onnx")
            self.export_to_onnx(
                model=model,
                sample_input=sample_input,
                output_path=onnx_path,
                dynamic_axes=dynamic_axes,
            )

            onnx_config = ConversionConfig(
                input_path=onnx_path,
                output_path=config.output_path,
                precision=config.precision,
                max_batch_size=config.max_batch_size,
                dynamic_shapes=config.dynamic_shapes,
                calibration_data_path=config.calibration_data_path,
                optimization_level=config.optimization_level,
                workspace_size_gb=config.workspace_size_gb,
                timing_cache_path=config.timing_cache_path,
            )
            return self._onnx_converter.convert(onnx_config)

    def export_to_onnx(
        self,
        model: nn.Module,
        sample_input: torch.Tensor,
        output_path: str,
        opset_version: int = 17,
        dynamic_axes: Optional[dict[str, dict[int, str]]] = None,
        input_names: Optional[list[str]] = None,
        output_names: Optional[list[str]] = None,
    ) -> str:
        """Export a PyTorch model to ONNX format.

        Args:
            model: The PyTorch model (nn.Module or TorchScript).
            sample_input: Example input tensor for tracing.
            output_path: Destination path for the ONNX file.
            opset_version: ONNX opset version to target.
            dynamic_axes: Mapping of tensor names to dynamic dimension indices.
            input_names: Names assigned to the model inputs.
            output_names: Names assigned to the model outputs.

        Returns:
            The output path of the exported ONNX file.
        """
        if input_names is None:
            input_names = ["input"]
        if output_names is None:
            output_names = ["output"]

        model.eval()
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        logger.info("Exporting PyTorch model to ONNX: %s", output_path)
        torch.onnx.export(
            model,
            sample_input,
            output_path,
            opset_version=opset_version,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
        )
        logger.info("ONNX export complete: %s", output_path)
        return output_path

    def validate(self, model_path: str) -> bool:
        """Check whether a file is a loadable PyTorch model.

        Args:
            model_path: Path to the model file (.pt or .pth).

        Returns:
            True if the file can be loaded by PyTorch.
        """
        if not os.path.isfile(model_path):
            logger.error("Model file not found: %s", model_path)
            return False
        suffix = Path(model_path).suffix.lower()
        if suffix not in {".pt", ".pth"}:
            logger.error("Unexpected file extension: %s", suffix)
            return False
        try:
            torch.load(model_path, map_location="cpu", weights_only=False)
            logger.info("PyTorch model validation passed: %s", model_path)
            return True
        except Exception as exc:
            logger.error("PyTorch model validation failed: %s", exc)
            return False

    def get_metadata(self, model_path: str) -> dict:
        """Extract metadata from a PyTorch model file.

        Args:
            model_path: Path to the model file.

        Returns:
            Dictionary with model metadata such as parameter count,
            module type, and whether it is a TorchScript model.
        """
        obj = torch.load(model_path, map_location="cpu", weights_only=False)
        metadata: dict = {"path": model_path}

        if isinstance(obj, torch.jit.ScriptModule):
            metadata["format"] = "torchscript"
            metadata["parameters"] = sum(
                p.numel() for p in obj.parameters()
            )
        elif isinstance(obj, nn.Module):
            metadata["format"] = "eager"
            metadata["module_type"] = type(obj).__name__
            metadata["parameters"] = sum(
                p.numel() for p in obj.parameters()
            )
        elif isinstance(obj, dict):
            # State-dict style checkpoint.
            metadata["format"] = "state_dict"
            metadata["keys"] = list(obj.keys())[:20]  # first 20 keys
            metadata["num_tensors"] = len(obj)
        else:
            metadata["format"] = "unknown"
            metadata["type"] = type(obj).__name__

        return metadata

    # -- Private helpers ------------------------------------------------------

    @staticmethod
    def _load_model(path: str) -> nn.Module:
        """Load a PyTorch model from disk."""
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(obj, nn.Module):
            obj.eval()
            return obj
        raise TypeError(
            f"Expected nn.Module or TorchScript model, got {type(obj).__name__}. "
            "State-dict checkpoints require the model class to be provided."
        )

    @staticmethod
    def _make_sample_input(config: ConversionConfig) -> torch.Tensor:
        """Create a sample input tensor from the conversion config."""
        if config.dynamic_shapes:
            # Use the 'opt' shape of the first input.
            first_shapes = next(iter(config.dynamic_shapes.values()))
            shape = tuple(first_shapes["opt"])
        else:
            # Default 1-batch placeholder; the user should supply dynamic_shapes.
            shape = (1, 3, 224, 224)
            logger.warning(
                "No dynamic_shapes provided; using default sample input shape %s",
                shape,
            )
        return torch.randn(*shape)

    @staticmethod
    def _build_dynamic_axes(
        config: ConversionConfig,
        model: nn.Module,
        sample_input: torch.Tensor,
    ) -> Optional[dict[str, dict[int, str]]]:
        """Derive ``dynamic_axes`` for torch.onnx.export from config."""
        if not config.dynamic_shapes:
            return None
        dynamic_axes: dict[str, dict[int, str]] = {}
        for name, shapes in config.dynamic_shapes.items():
            min_s = shapes["min"]
            max_s = shapes["max"]
            axes: dict[int, str] = {}
            for dim_idx, (lo, hi) in enumerate(zip(min_s, max_s)):
                if lo != hi:
                    axes[dim_idx] = f"dim_{dim_idx}"
            if axes:
                dynamic_axes[name] = axes
        return dynamic_axes or None
