"""Core TensorRT inference engine for GPU-accelerated model inference."""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401 - initializes CUDA context

logger = logging.getLogger(__name__)

# Mapping from TensorRT data types to numpy data types.
TRT_DTYPE_TO_NP = {
    trt.DataType.FLOAT: np.float32,
    trt.DataType.HALF: np.float16,
    trt.DataType.INT8: np.int8,
    trt.DataType.INT32: np.int32,
    trt.DataType.BOOL: np.bool_,
}

# Add INT64 mapping if available (TensorRT 8.5+).
if hasattr(trt.DataType, "INT64"):
    TRT_DTYPE_TO_NP[trt.DataType.INT64] = np.int64

# Add BF16 mapping if available (TensorRT 9.0+).
if hasattr(trt.DataType, "BF16"):
    TRT_DTYPE_TO_NP[trt.DataType.BF16] = np.float32  # fallback to float32


def trt_dtype_to_numpy(trt_dtype: trt.DataType) -> np.dtype:
    """Convert a TensorRT data type to the corresponding numpy dtype.

    Args:
        trt_dtype: TensorRT data type enum value.

    Returns:
        Corresponding numpy dtype.

    Raises:
        ValueError: If the TensorRT dtype has no known numpy mapping.
    """
    if trt_dtype not in TRT_DTYPE_TO_NP:
        raise ValueError(f"Unsupported TensorRT dtype: {trt_dtype}")
    return np.dtype(TRT_DTYPE_TO_NP[trt_dtype])


class TRTEngine:
    """TensorRT inference engine wrapping a serialized engine plan file.

    Provides synchronous and asynchronous inference, input/output spec
    introspection, warmup, and proper CUDA resource lifecycle management.

    Usage::

        with TRTEngine("model.plan") as engine:
            engine.warmup()
            outputs = engine.infer({"input": np.zeros((1, 3, 224, 224), dtype=np.float32)})
    """

    def __init__(self, engine_path: str, device_id: int = 0) -> None:
        """Initialize the TRTEngine.

        Args:
            engine_path: Filesystem path to the serialized TensorRT engine
                (.plan) file.
            device_id: CUDA device ordinal to use. Defaults to ``0``.
        """
        self.engine_path = Path(engine_path)
        self.device_id = device_id

        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime: Optional[trt.Runtime] = None
        self._engine: Optional[trt.ICudaEngine] = None
        self._context: Optional[trt.IExecutionContext] = None
        self._stream: Optional[cuda.Stream] = None
        self._loaded = False

    # ------------------------------------------------------------------
    # Engine loading
    # ------------------------------------------------------------------

    def load_engine(self) -> None:
        """Deserialize the engine plan file and create an execution context.

        Raises:
            FileNotFoundError: If the plan file does not exist.
            RuntimeError: If deserialization or context creation fails.
        """
        if self._loaded:
            logger.warning("Engine already loaded; skipping reload.")
            return

        if not self.engine_path.exists():
            raise FileNotFoundError(f"Engine plan file not found: {self.engine_path}")

        logger.info("Loading TensorRT engine from %s on device %d", self.engine_path, self.device_id)

        cuda.Device(self.device_id).make_context()
        # Pop the context so PyCUDA's autoinit context remains current;
        # we pushed a new one only to ensure the device is initialised.
        cuda.Context.pop()

        self._runtime = trt.Runtime(self._logger)
        plan_data = self.engine_path.read_bytes()
        self._engine = self._runtime.deserialize_cuda_engine(plan_data)
        if self._engine is None:
            raise RuntimeError(f"Failed to deserialize engine from {self.engine_path}")

        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError("Failed to create execution context.")

        self._stream = cuda.Stream()
        self._loaded = True
        logger.info("Engine loaded successfully. Inputs: %d, Outputs: %d",
                     self._num_io(is_input=True), self._num_io(is_input=False))

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def infer(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run synchronous inference.

        Args:
            inputs: Mapping of input tensor names to numpy arrays.

        Returns:
            Mapping of output tensor names to numpy arrays with inference
            results.

        Raises:
            RuntimeError: If the engine is not loaded or inference fails.
            ValueError: If input shapes or dtypes do not match the engine.
        """
        self._ensure_loaded()

        input_specs = self.get_input_spec()
        self._validate_inputs(inputs, input_specs)

        # --- Allocate device memory and prepare host buffers ---------------
        device_buffers: dict[str, cuda.DeviceAllocation] = {}
        host_outputs: dict[str, np.ndarray] = {}
        pinned_inputs: list[cuda.PagelockedMemoryBase] = []

        try:
            # Inputs: copy host -> device
            for spec in input_specs:
                name = spec["name"]
                arr = np.ascontiguousarray(inputs[name])

                # Set dynamic input shape on the context.
                self._context.set_input_shape(name, arr.shape)

                # Allocate pinned host memory and copy data into it.
                pinned = cuda.pagelocked_empty(arr.shape, arr.dtype)
                np.copyto(pinned, arr)
                pinned_inputs.append(pinned)

                # Allocate device memory and enqueue H2D copy.
                d_buf = cuda.mem_alloc(arr.nbytes)
                cuda.memcpy_htod_async(d_buf, pinned, self._stream)
                device_buffers[name] = d_buf
                self._context.set_tensor_address(name, int(d_buf))

            # Outputs: allocate device + host buffers
            for spec in self._get_output_specs_with_context():
                name = spec["name"]
                shape = spec["shape"]
                dtype = spec["dtype"]
                out_host = cuda.pagelocked_empty(shape, dtype)
                d_buf = cuda.mem_alloc(out_host.nbytes)
                device_buffers[name] = d_buf
                host_outputs[name] = out_host
                self._context.set_tensor_address(name, int(d_buf))

            # Execute inference.
            success = self._context.execute_async_v3(stream_handle=self._stream.handle)
            if not success:
                raise RuntimeError("TensorRT inference execution failed.")

            # Copy results D2H.
            for name, h_buf in host_outputs.items():
                cuda.memcpy_dtoh_async(h_buf, device_buffers[name], self._stream)

            self._stream.synchronize()

            # Convert page-locked arrays to regular numpy arrays.
            return {name: np.array(h_buf) for name, h_buf in host_outputs.items()}

        finally:
            # Free device allocations.
            for d_buf in device_buffers.values():
                d_buf.free()

    def infer_async(self, inputs: dict[str, np.ndarray],
                    callback: Optional[object] = None) -> dict[str, np.ndarray]:
        """Run asynchronous inference using a dedicated CUDA stream.

        The method still blocks the Python thread until D2H copies complete,
        but CUDA work is overlapped via streams.  An optional *callback* is
        invoked with the results dict once inference is done.

        Args:
            inputs: Mapping of input tensor names to numpy arrays.
            callback: Optional callable invoked with the output dict.

        Returns:
            Mapping of output tensor names to numpy arrays.
        """
        self._ensure_loaded()

        async_stream = cuda.Stream()
        input_specs = self.get_input_spec()
        self._validate_inputs(inputs, input_specs)

        device_buffers: dict[str, cuda.DeviceAllocation] = {}
        host_outputs: dict[str, np.ndarray] = {}
        pinned_inputs: list[cuda.PagelockedMemoryBase] = []

        try:
            for spec in input_specs:
                name = spec["name"]
                arr = np.ascontiguousarray(inputs[name])
                self._context.set_input_shape(name, arr.shape)

                pinned = cuda.pagelocked_empty(arr.shape, arr.dtype)
                np.copyto(pinned, arr)
                pinned_inputs.append(pinned)

                d_buf = cuda.mem_alloc(arr.nbytes)
                cuda.memcpy_htod_async(d_buf, pinned, async_stream)
                device_buffers[name] = d_buf
                self._context.set_tensor_address(name, int(d_buf))

            for spec in self._get_output_specs_with_context():
                name = spec["name"]
                shape = spec["shape"]
                dtype = spec["dtype"]
                out_host = cuda.pagelocked_empty(shape, dtype)
                d_buf = cuda.mem_alloc(out_host.nbytes)
                device_buffers[name] = d_buf
                host_outputs[name] = out_host
                self._context.set_tensor_address(name, int(d_buf))

            success = self._context.execute_async_v3(stream_handle=async_stream.handle)
            if not success:
                raise RuntimeError("TensorRT async inference execution failed.")

            for name, h_buf in host_outputs.items():
                cuda.memcpy_dtoh_async(h_buf, device_buffers[name], async_stream)

            async_stream.synchronize()

            results = {name: np.array(h_buf) for name, h_buf in host_outputs.items()}

            if callback is not None:
                callback(results)

            return results

        finally:
            for d_buf in device_buffers.values():
                d_buf.free()

    # ------------------------------------------------------------------
    # Warmup
    # ------------------------------------------------------------------

    def warmup(self, iterations: int = 10) -> None:
        """Run dummy inference iterations to warm up the engine.

        Args:
            iterations: Number of warmup iterations.
        """
        self._ensure_loaded()
        logger.info("Warming up engine for %d iterations ...", iterations)

        dummy_inputs: dict[str, np.ndarray] = {}
        for spec in self.get_input_spec():
            # Replace dynamic dims (-1) with 1 for warmup.
            shape = tuple(max(1, d) for d in spec["shape"])
            dummy_inputs[spec["name"]] = np.zeros(shape, dtype=spec["dtype"])

        for i in range(iterations):
            self.infer(dummy_inputs)
            logger.debug("Warmup iteration %d/%d done.", i + 1, iterations)

        logger.info("Warmup complete.")

    # ------------------------------------------------------------------
    # Spec introspection
    # ------------------------------------------------------------------

    def get_input_spec(self) -> list[dict]:
        """Return specifications for each engine input tensor.

        Returns:
            List of dicts with keys ``name``, ``shape`` (tuple of ints,
            ``-1`` for dynamic dims), and ``dtype`` (numpy dtype).
        """
        self._ensure_loaded()
        specs: list[dict] = []
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            if self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                shape = tuple(self._engine.get_tensor_shape(name))
                dtype = trt_dtype_to_numpy(self._engine.get_tensor_dtype(name))
                specs.append({"name": name, "shape": shape, "dtype": dtype})
        return specs

    def get_output_spec(self) -> list[dict]:
        """Return specifications for each engine output tensor.

        Returns:
            List of dicts with keys ``name``, ``shape`` (tuple of ints,
            ``-1`` for dynamic dims), and ``dtype`` (numpy dtype).
        """
        self._ensure_loaded()
        specs: list[dict] = []
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            if self._engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                shape = tuple(self._engine.get_tensor_shape(name))
                dtype = trt_dtype_to_numpy(self._engine.get_tensor_dtype(name))
                specs.append({"name": name, "shape": shape, "dtype": dtype})
        return specs

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "TRTEngine":
        self.load_engine()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.cleanup()

    def __del__(self) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        """Release all CUDA and TensorRT resources."""
        if self._stream is not None:
            try:
                self._stream.synchronize()
            except cuda.LogicError:
                pass
            self._stream = None

        self._context = None
        self._engine = None
        self._runtime = None
        self._loaded = False
        logger.debug("TRTEngine resources cleaned up.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            raise RuntimeError(
                "Engine is not loaded. Call load_engine() or use the context manager."
            )

    def _num_io(self, is_input: bool) -> int:
        mode = trt.TensorIOMode.INPUT if is_input else trt.TensorIOMode.OUTPUT
        count = 0
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            if self._engine.get_tensor_mode(name) == mode:
                count += 1
        return count

    def _validate_inputs(self, inputs: dict[str, np.ndarray],
                         input_specs: list[dict]) -> None:
        """Validate input names, shapes compatibility, and dtypes."""
        expected_names = {s["name"] for s in input_specs}
        provided_names = set(inputs.keys())

        missing = expected_names - provided_names
        if missing:
            raise ValueError(f"Missing input tensors: {missing}")
        extra = provided_names - expected_names
        if extra:
            raise ValueError(f"Unexpected input tensors: {extra}")

        for spec in input_specs:
            name = spec["name"]
            arr = inputs[name]
            expected_dtype = spec["dtype"]
            if np.dtype(arr.dtype) != np.dtype(expected_dtype):
                raise ValueError(
                    f"Input '{name}' dtype mismatch: expected {expected_dtype}, "
                    f"got {arr.dtype}"
                )
            # Validate rank matches (dynamic dims can be any positive value).
            expected_shape = spec["shape"]
            if len(arr.shape) != len(expected_shape):
                raise ValueError(
                    f"Input '{name}' rank mismatch: expected {len(expected_shape)} dims, "
                    f"got {len(arr.shape)}"
                )
            for dim_idx, (exp_d, act_d) in enumerate(zip(expected_shape, arr.shape)):
                if exp_d != -1 and exp_d != act_d:
                    raise ValueError(
                        f"Input '{name}' shape mismatch at dim {dim_idx}: "
                        f"expected {exp_d}, got {act_d}"
                    )

    def _get_output_specs_with_context(self) -> list[dict]:
        """Get output specs using context-resolved shapes (after setting inputs)."""
        specs: list[dict] = []
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            if self._engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                shape = tuple(self._context.get_tensor_shape(name))
                dtype = trt_dtype_to_numpy(self._engine.get_tensor_dtype(name))
                specs.append({"name": name, "shape": shape, "dtype": dtype})
        return specs
