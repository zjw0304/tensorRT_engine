"""INT8 calibration data provider for TensorRT engine building."""

import logging
import os
from pathlib import Path

import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401 — initializes CUDA context

logger = logging.getLogger(__name__)


class ImageCalibrator(trt.IInt8EntropyCalibrator2):
    """Entropy-based INT8 calibrator that reads batches from a data directory.

    Supports loading calibration data from ``.npy`` files or raw image files
    stored in a flat directory. Data is copied to device memory before being
    handed to the TensorRT builder.

    Args:
        data_dir: Directory containing calibration data files.
        batch_size: Number of samples per calibration batch.
        input_shape: Shape of a single input sample (C, H, W).
        cache_file: Path to read/write the calibration cache.
    """

    def __init__(
        self,
        data_dir: str,
        batch_size: int,
        input_shape: tuple[int, ...],
        cache_file: str = "calibration.cache",
    ) -> None:
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.input_shape = input_shape
        self.cache_file = cache_file

        self._files = self._collect_files()
        self._batch_idx = 0

        # Allocate device memory for one full batch.
        batch_nbytes = int(
            np.prod(input_shape) * batch_size * np.dtype(np.float32).itemsize
        )
        self._device_mem = cuda.mem_alloc(batch_nbytes)
        self._host_buf = np.empty(
            (batch_size, *input_shape), dtype=np.float32
        )

        logger.info(
            "Calibrator initialised: %d files, batch_size=%d, shape=%s",
            len(self._files),
            batch_size,
            input_shape,
        )

    def _collect_files(self) -> list[str]:
        """Return sorted list of data file paths in data_dir."""
        supported = {".npy", ".png", ".jpg", ".jpeg", ".bmp"}
        files = sorted(
            str(p)
            for p in Path(self.data_dir).iterdir()
            if p.suffix.lower() in supported
        )
        if not files:
            raise FileNotFoundError(
                f"No calibration data files found in {self.data_dir}"
            )
        return files

    def _load_file(self, path: str) -> np.ndarray:
        """Load a single data file and return a float32 array."""
        if path.endswith(".npy"):
            return np.load(path).astype(np.float32)
        # Fall back to loading as an image via numpy/PIL-like raw read.
        try:
            from PIL import Image

            img = Image.open(path).convert("RGB")
            arr = np.asarray(img, dtype=np.float32) / 255.0
            # Convert HWC -> CHW
            return arr.transpose(2, 0, 1)
        except ImportError:
            raise ImportError(
                "Pillow is required to load image calibration files. "
                "Install it with: pip install Pillow"
            )

    # -- IInt8EntropyCalibrator2 interface ------------------------------------

    def get_batch_size(self) -> int:
        """Return the calibration batch size."""
        return self.batch_size

    def get_batch(self, names: list[str]) -> list[int] | None:
        """Load the next batch of calibration data.

        Args:
            names: List of input tensor names (unused but required by API).

        Returns:
            List containing the device pointer for the batch, or None when
            all data has been consumed.
        """
        start = self._batch_idx * self.batch_size
        if start >= len(self._files):
            logger.info("Calibration finished after %d batches", self._batch_idx)
            return None

        end = min(start + self.batch_size, len(self._files))
        batch_files = self._files[start:end]

        for i, fpath in enumerate(batch_files):
            self._host_buf[i] = self._load_file(fpath)

        # Pad remaining slots with zeros if the last batch is incomplete.
        if len(batch_files) < self.batch_size:
            self._host_buf[len(batch_files):] = 0

        cuda.memcpy_htod(self._device_mem, self._host_buf)
        self._batch_idx += 1
        return [int(self._device_mem)]

    def read_calibration_cache(self) -> bytes | None:
        """Read a previously saved calibration cache from disk."""
        if os.path.isfile(self.cache_file):
            logger.info("Reading calibration cache from %s", self.cache_file)
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache: bytes) -> None:
        """Write calibration cache data to disk."""
        logger.info("Writing calibration cache to %s", self.cache_file)
        with open(self.cache_file, "wb") as f:
            f.write(cache)
