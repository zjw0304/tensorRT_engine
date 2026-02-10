"""ONNX to TensorRT model converter."""

import logging
import os
from pathlib import Path

import numpy as np
import onnx
import tensorrt as trt

from src.converter.base import ConversionConfig, ModelConverter
from src.converter.calibrator import ImageCalibrator

logger = logging.getLogger(__name__)

# Map numpy dtypes to human-readable strings.
_NP_DTYPE_NAMES = {
    np.float32: "float32",
    np.float16: "float16",
    np.int32: "int32",
    np.int64: "int64",
    np.int8: "int8",
    np.uint8: "uint8",
    np.bool_: "bool",
}

# Map ONNX element types to numpy dtypes.
_ONNX_DTYPE_MAP: dict[int, type] = {
    onnx.TensorProto.FLOAT: np.float32,
    onnx.TensorProto.FLOAT16: np.float16,
    onnx.TensorProto.INT32: np.int32,
    onnx.TensorProto.INT64: np.int64,
    onnx.TensorProto.INT8: np.int8,
    onnx.TensorProto.UINT8: np.uint8,
    onnx.TensorProto.BOOL: np.bool_,
}


class OnnxConverter(ModelConverter):
    """Convert ONNX models to TensorRT serialised engine plans."""

    def convert(self, config: ConversionConfig) -> str:
        """Convert an ONNX model to a TensorRT engine.

        Args:
            config: Conversion configuration.

        Returns:
            Path to the serialised TensorRT engine file.

        Raises:
            RuntimeError: If parsing or building fails.
        """
        logger.info("Starting ONNX -> TensorRT conversion: %s", config.input_path)

        trt_logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(trt_logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        trt_config = builder.create_builder_config()

        # -- Parse the ONNX model ---------------------------------------------
        parser = trt.OnnxParser(network, trt_logger)
        with open(config.input_path, "rb") as f:
            if not parser.parse(f.read()):
                errors = "\n".join(
                    str(parser.get_error(i)) for i in range(parser.num_errors)
                )
                raise RuntimeError(f"ONNX parsing failed:\n{errors}")

        logger.info(
            "Parsed ONNX model with %d inputs, %d outputs",
            network.num_inputs,
            network.num_outputs,
        )

        # -- Precision flags ---------------------------------------------------
        precision = config.precision.lower()
        if precision == "fp16":
            if not builder.platform_has_fast_fp16:
                logger.warning("FP16 not natively supported on this platform")
            trt_config.set_flag(trt.BuilderFlag.FP16)
            logger.info("Enabled FP16 precision")
        elif precision == "int8":
            if not builder.platform_has_fast_int8:
                logger.warning("INT8 not natively supported on this platform")
            trt_config.set_flag(trt.BuilderFlag.INT8)
            trt_config.set_flag(trt.BuilderFlag.FP16)  # fallback layers
            logger.info("Enabled INT8 precision (with FP16 fallback)")

            # INT8 requires a calibrator.
            if not config.calibration_data_path:
                raise ValueError(
                    "calibration_data_path is required for INT8 precision"
                )
            input_tensor = network.get_input(0)
            input_shape = tuple(
                d if d > 0 else 1 for d in input_tensor.shape[1:]
            )
            calibrator = ImageCalibrator(
                data_dir=config.calibration_data_path,
                batch_size=config.max_batch_size,
                input_shape=input_shape,
                cache_file=str(
                    Path(config.output_path).with_suffix(".calibration.cache")
                ),
            )
            trt_config.int8_calibrator = calibrator

        # -- Workspace and optimisation level ----------------------------------
        workspace_bytes = config.workspace_size_gb * (1 << 30)
        trt_config.set_memory_pool_limit(
            trt.MemoryPoolType.WORKSPACE, workspace_bytes
        )
        trt_config.builder_optimization_level = config.optimization_level
        logger.info(
            "Workspace: %d GB, optimisation level: %d",
            config.workspace_size_gb,
            config.optimization_level,
        )

        # -- Dynamic shapes / optimisation profile -----------------------------
        if config.dynamic_shapes:
            profile = builder.create_optimization_profile()
            for name, shapes in config.dynamic_shapes.items():
                min_shape = tuple(shapes["min"])
                opt_shape = tuple(shapes["opt"])
                max_shape = tuple(shapes["max"])
                profile.set_shape(name, min_shape, opt_shape, max_shape)
                logger.info(
                    "Dynamic shape for '%s': min=%s opt=%s max=%s",
                    name,
                    min_shape,
                    opt_shape,
                    max_shape,
                )
            trt_config.add_optimization_profile(profile)

        # -- Timing cache ------------------------------------------------------
        timing_cache_data = b""
        if config.timing_cache_path and os.path.isfile(config.timing_cache_path):
            with open(config.timing_cache_path, "rb") as f:
                timing_cache_data = f.read()
            logger.info("Loaded timing cache from %s", config.timing_cache_path)

        timing_cache = trt_config.create_timing_cache(timing_cache_data)
        trt_config.set_timing_cache(timing_cache, ignore_mismatch=False)

        # -- Build engine ------------------------------------------------------
        logger.info("Building TensorRT engine (this may take a while)...")
        serialized_engine = builder.build_serialized_network(network, trt_config)
        if serialized_engine is None:
            raise RuntimeError("TensorRT engine build failed")

        # -- Save timing cache -------------------------------------------------
        if config.timing_cache_path:
            updated_cache = trt_config.get_timing_cache()
            cache_bytes = updated_cache.serialize()
            os.makedirs(os.path.dirname(config.timing_cache_path) or ".", exist_ok=True)
            with open(config.timing_cache_path, "wb") as f:
                f.write(cache_bytes)
            logger.info("Saved timing cache to %s", config.timing_cache_path)

        # -- Write engine plan to disk -----------------------------------------
        os.makedirs(os.path.dirname(config.output_path) or ".", exist_ok=True)
        with open(config.output_path, "wb") as f:
            f.write(serialized_engine)

        logger.info("Engine saved to %s", config.output_path)
        return config.output_path

    def validate(self, model_path: str) -> bool:
        """Check whether an ONNX model file is valid.

        Args:
            model_path: Path to the ONNX model.

        Returns:
            True if the model passes ONNX validation checks.
        """
        try:
            model = onnx.load(model_path)
            onnx.checker.check_model(model)
            logger.info("ONNX model validation passed: %s", model_path)
            return True
        except Exception as exc:
            logger.error("ONNX model validation failed: %s", exc)
            return False

    def get_metadata(self, model_path: str) -> dict:
        """Extract metadata from an ONNX model.

        Args:
            model_path: Path to the ONNX model.

        Returns:
            Dictionary with keys ``inputs`` and ``outputs``, each a list of
            dicts containing ``name``, ``shape``, and ``dtype``.
        """
        model = onnx.load(model_path)
        graph = model.graph

        def _tensor_info(tensor_proto) -> dict:
            shape = [
                d.dim_value if d.dim_value > 0 else d.dim_param or "dynamic"
                for d in tensor_proto.type.tensor_type.shape.dim
            ]
            elem_type = tensor_proto.type.tensor_type.elem_type
            np_dtype = _ONNX_DTYPE_MAP.get(elem_type)
            dtype_str = _NP_DTYPE_NAMES.get(np_dtype, f"onnx_type_{elem_type}")
            return {
                "name": tensor_proto.name,
                "shape": shape,
                "dtype": dtype_str,
            }

        return {
            "inputs": [_tensor_info(inp) for inp in graph.input],
            "outputs": [_tensor_info(out) for out in graph.output],
            "opset_version": model.opset_import[0].version if model.opset_import else None,
        }
