"""GPU memory management with buffer pooling and pinned host memory."""

import logging
import threading
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401

logger = logging.getLogger(__name__)


@dataclass
class BufferPair:
    """Paired host (pinned) and device memory allocations.

    Attributes:
        host: Page-locked host memory array.
        device: CUDA device memory allocation.
        size: Size of the allocation in bytes.
        shape: Shape of the buffer as a tuple.
        dtype: Numpy dtype of the buffer.
    """
    host: Optional[np.ndarray]
    device: Optional[cuda.DeviceAllocation]
    size: int
    shape: tuple = ()
    dtype: np.dtype = field(default_factory=lambda: np.dtype(np.float32))


class MemoryPool:
    """Thread-safe pool of reusable GPU device memory buffers.

    Pre-allocates and caches device memory allocations to reduce the overhead
    of repeated ``cuda.mem_alloc`` / free cycles during inference.

    Args:
        initial_pool_size: Number of buffers to pre-allocate per requested
            size bucket (currently unused; buffers are allocated on-demand
            and returned to the pool on release).
    """

    def __init__(self, initial_pool_size: int = 0) -> None:
        self._lock = threading.Lock()
        # Pool keyed by buffer size -> list of free DeviceAllocations.
        self._pool: dict[int, list[cuda.DeviceAllocation]] = {}
        self._allocated_bytes: int = 0
        self._peak_bytes: int = 0
        # Track outstanding (not-yet-released) allocations so we can free
        # everything on cleanup.
        self._outstanding: set[int] = set()  # id(DeviceAllocation)
        self._outstanding_map: dict[int, tuple[cuda.DeviceAllocation, int]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def allocate(self, size: int) -> cuda.DeviceAllocation:
        """Obtain a device buffer of at least *size* bytes.

        If a suitable buffer exists in the pool it is reused; otherwise a
        new allocation is made.

        Args:
            size: Minimum number of bytes required.

        Returns:
            A ``pycuda.driver.DeviceAllocation``.
        """
        with self._lock:
            buf = self._try_pop(size)
            if buf is None:
                buf = cuda.mem_alloc(size)
                self._allocated_bytes += size
                self._peak_bytes = max(self._peak_bytes, self._allocated_bytes)
                logger.debug("Allocated new device buffer of %d bytes.", size)

            oid = id(buf)
            self._outstanding[oid] = None  # type: ignore[assignment]
            self._outstanding.discard(oid)
            self._outstanding.add(oid)
            self._outstanding_map[oid] = (buf, size)
            return buf

    def release(self, allocation: cuda.DeviceAllocation) -> None:
        """Return a buffer to the pool for later reuse.

        Args:
            allocation: A device allocation previously obtained via
                :meth:`allocate`.
        """
        with self._lock:
            oid = id(allocation)
            entry = self._outstanding_map.pop(oid, None)
            self._outstanding.discard(oid)
            if entry is None:
                logger.warning("Releasing an allocation not tracked by this pool.")
                return
            _, size = entry
            self._pool.setdefault(size, []).append(allocation)
            logger.debug("Released device buffer of %d bytes back to pool.", size)

    def get_pinned_memory(self, size: int) -> np.ndarray:
        """Allocate page-locked (pinned) host memory.

        Pinned memory enables faster asynchronous host-device transfers.

        Args:
            size: Number of bytes to allocate.

        Returns:
            A 1-D uint8 numpy array backed by page-locked memory.
        """
        num_elements = max(1, size)
        return cuda.pagelocked_empty(num_elements, dtype=np.uint8)

    def get_usage(self) -> dict:
        """Return current and peak GPU memory usage statistics.

        Returns:
            Dict with keys ``current_bytes``, ``peak_bytes``,
            ``pool_buffers`` (total free buffers), and
            ``outstanding_buffers``.
        """
        with self._lock:
            pool_count = sum(len(v) for v in self._pool.values())
            return {
                "current_bytes": self._allocated_bytes,
                "peak_bytes": self._peak_bytes,
                "pool_buffers": pool_count,
                "outstanding_buffers": len(self._outstanding),
            }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def cleanup(self) -> None:
        """Free all pooled and outstanding device memory."""
        with self._lock:
            for buffers in self._pool.values():
                for buf in buffers:
                    buf.free()
            self._pool.clear()

            for oid, (buf, _) in self._outstanding_map.items():
                buf.free()
            self._outstanding.clear()
            self._outstanding_map.clear()
            self._allocated_bytes = 0
            logger.debug("MemoryPool cleaned up.")

    def __del__(self) -> None:
        self.cleanup()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _try_pop(self, size: int) -> Optional[cuda.DeviceAllocation]:
        """Try to pop a buffer of the exact requested size from the pool."""
        bucket = self._pool.get(size)
        if bucket:
            return bucket.pop()
        return None
