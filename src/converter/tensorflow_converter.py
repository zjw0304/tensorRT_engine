"""TensorFlow SavedModel to TensorRT converter (via ONNX intermediate)."""

import logging
import os
import tempfile

from src.converter.base import ConversionConfig, ModelConverter
from src.converter.onnx_converter import OnnxConverter

logger = logging.getLogger(__name__)


class TensorFlowConverter(ModelConverter):
    """Convert TensorFlow SavedModel directories to TensorRT engines.

    The SavedModel is first converted to ONNX using ``tf2onnx``, and then
    the ONNX model is converted to a TensorRT engine via :class:`OnnxConverter`.
    """

    def __init__(self) -> None:
        self._onnx_converter = OnnxConverter()

    def convert(self, config: ConversionConfig) -> str:
        """Convert a TensorFlow SavedModel to a TensorRT engine.

        Args:
            config: Conversion configuration. ``input_path`` should point
                to a SavedModel directory.

        Returns:
            Path to the serialised TensorRT engine file.
        """
        logger.info(
            "Starting TensorFlow -> TensorRT conversion: %s", config.input_path
        )

        if not self.validate(config.input_path):
            raise ValueError(
                f"Invalid TensorFlow SavedModel directory: {config.input_path}"
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = os.path.join(tmpdir, "model.onnx")
            self._convert_savedmodel_to_onnx(config.input_path, onnx_path)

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

    def validate(self, model_path: str) -> bool:
        """Check whether a path is a valid TensorFlow SavedModel directory.

        A valid SavedModel directory contains a ``saved_model.pb`` file.

        Args:
            model_path: Path to the SavedModel directory.

        Returns:
            True if the directory looks like a valid SavedModel.
        """
        if not os.path.isdir(model_path):
            logger.error("Not a directory: %s", model_path)
            return False

        saved_model_pb = os.path.join(model_path, "saved_model.pb")
        if not os.path.isfile(saved_model_pb):
            logger.error("saved_model.pb not found in %s", model_path)
            return False

        logger.info("TensorFlow SavedModel validation passed: %s", model_path)
        return True

    def get_metadata(self, model_path: str) -> dict:
        """Extract input/output specifications from a TensorFlow SavedModel.

        Args:
            model_path: Path to the SavedModel directory.

        Returns:
            Dictionary with ``inputs`` and ``outputs`` lists containing
            name, shape, and dtype information for each tensor.
        """
        try:
            import tensorflow as tf
        except ImportError:
            raise ImportError(
                "TensorFlow is required for get_metadata. "
                "Install it with: pip install tensorflow"
            )

        loaded = tf.saved_model.load(model_path)
        concrete_fn = None

        # Try to get the default serving signature.
        if hasattr(loaded, "signatures") and "serving_default" in loaded.signatures:
            concrete_fn = loaded.signatures["serving_default"]

        metadata: dict = {"path": model_path, "inputs": [], "outputs": []}

        if concrete_fn is not None:
            for name, spec in concrete_fn.structured_input_signature[1].items():
                metadata["inputs"].append(
                    {
                        "name": name,
                        "shape": spec.shape.as_list() if spec.shape.rank is not None else None,
                        "dtype": spec.dtype.name,
                    }
                )
            for name, tensor in concrete_fn.structured_outputs.items():
                metadata["outputs"].append(
                    {
                        "name": name,
                        "shape": tensor.shape.as_list() if tensor.shape.rank is not None else None,
                        "dtype": tensor.dtype.name,
                    }
                )
        else:
            logger.warning(
                "No 'serving_default' signature found; metadata may be incomplete"
            )

        return metadata

    # -- Private helpers ------------------------------------------------------

    @staticmethod
    def _convert_savedmodel_to_onnx(savedmodel_dir: str, onnx_path: str) -> None:
        """Convert a TensorFlow SavedModel to ONNX using tf2onnx."""
        try:
            import tf2onnx
            from tf2onnx import tf_loader
        except ImportError:
            raise ImportError(
                "tf2onnx is required for TensorFlow conversion. "
                "Install it with: pip install tf2onnx"
            )

        logger.info("Converting SavedModel to ONNX via tf2onnx: %s", savedmodel_dir)

        import onnx as _onnx

        model_proto, _ = tf2onnx.convert.from_saved_model(savedmodel_dir)
        os.makedirs(os.path.dirname(onnx_path) or ".", exist_ok=True)
        _onnx.save(model_proto, onnx_path)

        logger.info("SavedModel -> ONNX conversion complete: %s", onnx_path)
