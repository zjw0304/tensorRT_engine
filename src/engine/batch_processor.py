"""Dynamic batch processor for aggregating inference requests."""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import uuid
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.engine.trt_engine import TRTEngine

logger = logging.getLogger(__name__)


@dataclass
class BatchRequest:
    """A single inference request submitted to the batch processor.

    Attributes:
        request_id: Unique identifier for this request.
        inputs: Mapping of input tensor names to numpy arrays (unbatched
            or single-sample batched).
        future: :class:`asyncio.Future` that will be resolved with the
            inference results for this request.
    """
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    inputs: dict[str, np.ndarray] = field(default_factory=dict)
    future: Optional[asyncio.Future] = None


class BatchProcessor:
    """Collects individual inference requests and executes them as batches.

    Requests are accumulated in an internal queue.  A background thread
    drains the queue up to *max_batch_size* items or until *max_wait_ms*
    elapses, concatenates inputs along the batch dimension, runs a single
    batched inference call on the :class:`TRTEngine`, splits results, and
    resolves individual futures.

    Args:
        engine: A loaded :class:`TRTEngine` instance.
        max_batch_size: Maximum number of requests per batch.
        max_wait_ms: Maximum time (milliseconds) to wait for a full batch
            before processing a partial one.
    """

    def __init__(self, engine: TRTEngine, max_batch_size: int = 8,
                 max_wait_ms: float = 10.0) -> None:
        self.engine = engine
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms

        self._queue: queue.Queue[BatchRequest] = queue.Queue()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def submit(self, inputs: dict[str, np.ndarray]) -> asyncio.Future:
        """Submit an inference request and return a future for the result.

        The *inputs* dict should contain single-sample arrays (i.e. without
        a leading batch dimension, or with batch dim = 1).  The processor
        adds the batch dimension automatically when concatenating.

        Args:
            inputs: Mapping of input tensor names to numpy arrays.

        Returns:
            An :class:`asyncio.Future` that will resolve to a dict mapping
            output tensor names to numpy arrays for this request.

        Raises:
            RuntimeError: If the processor is not running.
        """
        if not self._running:
            raise RuntimeError("BatchProcessor is not running. Call start() first.")

        if self._loop is None:
            raise RuntimeError("Event loop not available.")

        future = self._loop.create_future()
        request = BatchRequest(inputs=inputs, future=future)
        self._queue.put(request)
        logger.debug("Submitted request %s (queue size: ~%d)",
                      request.request_id, self._queue.qsize())
        return future

    def start(self) -> None:
        """Start the background batch processing thread."""
        if self._running:
            logger.warning("BatchProcessor already running.")
            return

        # Create or retrieve the running asyncio event loop.
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = asyncio.new_event_loop()

        self._running = True
        self._thread = threading.Thread(target=self._process_loop, daemon=True,
                                        name="batch-processor")
        self._thread.start()
        logger.info("BatchProcessor started (max_batch=%d, max_wait=%.1f ms).",
                     self.max_batch_size, self.max_wait_ms)

    def stop(self) -> None:
        """Signal the processing thread to stop and wait for it to finish."""
        if not self._running:
            return
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        logger.info("BatchProcessor stopped.")

    # ------------------------------------------------------------------
    # Background processing loop
    # ------------------------------------------------------------------

    def _process_loop(self) -> None:
        """Continuously collect and process batches until stopped."""
        wait_seconds = self.max_wait_ms / 1000.0

        while self._running:
            batch: list[BatchRequest] = []

            # Block until the first request arrives (with a short timeout
            # so we can check the running flag).
            try:
                first = self._queue.get(timeout=wait_seconds)
                batch.append(first)
            except queue.Empty:
                continue

            # Collect more requests up to the batch limit or timeout.
            while len(batch) < self.max_batch_size:
                try:
                    req = self._queue.get_nowait()
                    batch.append(req)
                except queue.Empty:
                    break

            self._execute_batch(batch)

        # Drain remaining requests on shutdown.
        remaining: list[BatchRequest] = []
        while not self._queue.empty():
            try:
                remaining.append(self._queue.get_nowait())
            except queue.Empty:
                break
        if remaining:
            self._execute_batch(remaining)

    def _execute_batch(self, batch: list[BatchRequest]) -> None:
        """Concatenate inputs, run inference, split outputs, and resolve futures."""
        if not batch:
            return

        logger.debug("Processing batch of %d requests.", len(batch))

        try:
            # Concatenate inputs along batch (0th) dimension.
            input_names = list(batch[0].inputs.keys())
            batched_inputs: dict[str, np.ndarray] = {}
            for name in input_names:
                arrays = [req.inputs[name] for req in batch]
                # Ensure each array has a batch dimension.
                expanded = []
                for arr in arrays:
                    if arr.ndim == 0:
                        arr = arr.reshape(1)
                    expanded.append(arr if arr.shape[0] != 0 else arr[np.newaxis])
                batched_inputs[name] = np.concatenate(expanded, axis=0)

            # Run batched inference.
            batched_outputs = self.engine.infer(batched_inputs)

            # Split outputs along batch dimension and resolve futures.
            batch_size = len(batch)
            for idx, req in enumerate(batch):
                single_output: dict[str, np.ndarray] = {}
                for out_name, out_arr in batched_outputs.items():
                    single_output[out_name] = out_arr[idx: idx + 1]
                self._resolve_future(req.future, single_output)

        except Exception as exc:
            logger.error("Batch inference failed: %s", exc, exc_info=True)
            for req in batch:
                self._reject_future(req.future, exc)

    # ------------------------------------------------------------------
    # Future helpers (thread-safe resolution)
    # ------------------------------------------------------------------

    def _resolve_future(self, future: Optional[asyncio.Future], result: dict) -> None:
        if future is None or self._loop is None:
            return
        self._loop.call_soon_threadsafe(self._set_result, future, result)

    def _reject_future(self, future: Optional[asyncio.Future], exc: Exception) -> None:
        if future is None or self._loop is None:
            return
        self._loop.call_soon_threadsafe(self._set_exception, future, exc)

    @staticmethod
    def _set_result(future: asyncio.Future, result: dict) -> None:
        if not future.done():
            future.set_result(result)

    @staticmethod
    def _set_exception(future: asyncio.Future, exc: Exception) -> None:
        if not future.done():
            future.set_exception(exc)
