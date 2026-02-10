"""Pydantic request/response models following KServe v2 inference protocol."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel


class InferInput(BaseModel):
    """Single input tensor for an inference request."""
    name: str
    shape: list[int]
    datatype: str
    data: list


class InferOutput(BaseModel):
    """Single output tensor from an inference response."""
    name: str
    shape: list[int]
    datatype: str
    data: list


class InferRequest(BaseModel):
    """Inference request following KServe v2 protocol."""
    id: str | None = None
    inputs: list[InferInput]


class InferResponse(BaseModel):
    """Inference response following KServe v2 protocol."""
    id: str
    model_name: str
    outputs: list[InferOutput]


class ModelMetadata(BaseModel):
    """Metadata describing a loaded model."""
    name: str
    versions: list[str]
    platform: str = "tensorrt"
    inputs: list[dict]
    outputs: list[dict]


class ModelListResponse(BaseModel):
    """List of available models."""
    models: list[ModelMetadata]


class HealthResponse(BaseModel):
    """Server health status."""
    status: str = "ready"


class ErrorResponse(BaseModel):
    """Error details."""
    error: str
    message: str


# -- Serialization helpers ---------------------------------------------------

_DTYPE_MAP: dict[str, np.dtype] = {
    "BOOL": np.dtype("bool"),
    "UINT8": np.dtype("uint8"),
    "UINT16": np.dtype("uint16"),
    "UINT32": np.dtype("uint32"),
    "UINT64": np.dtype("uint64"),
    "INT8": np.dtype("int8"),
    "INT16": np.dtype("int16"),
    "INT32": np.dtype("int32"),
    "INT64": np.dtype("int64"),
    "FP16": np.dtype("float16"),
    "FP32": np.dtype("float32"),
    "FP64": np.dtype("float64"),
}

_NUMPY_TO_DTYPE: dict[np.dtype, str] = {v: k for k, v in _DTYPE_MAP.items()}


def numpy_to_list(arr: np.ndarray) -> tuple[list, list[int], str]:
    """Convert a numpy array to a flat list, shape, and KServe datatype string.

    Args:
        arr: Numpy array to serialize.

    Returns:
        Tuple of (flat data list, shape, datatype string).
    """
    dtype_str = _NUMPY_TO_DTYPE.get(arr.dtype, "FP32")
    return arr.flatten().tolist(), list(arr.shape), dtype_str


def list_to_numpy(data: list, shape: list[int], dtype: str) -> np.ndarray:
    """Convert a flat list back to a numpy array.

    Args:
        data: Flat list of values.
        shape: Target array shape.
        dtype: KServe datatype string (e.g. ``"FP32"``).

    Returns:
        Numpy array with the specified shape and dtype.
    """
    np_dtype = _DTYPE_MAP.get(dtype.upper(), np.dtype("float32"))
    return np.array(data, dtype=np_dtype).reshape(shape)
