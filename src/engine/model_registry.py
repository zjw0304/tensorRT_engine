"""Model registry for managing multiple TensorRT engines."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.engine.trt_engine import TRTEngine

logger = logging.getLogger(__name__)


@dataclass
class ModelInfo:
    """Metadata about a registered model.

    Attributes:
        name: Human-readable model name (used as the registry key).
        version: Model version string.
        engine_path: Filesystem path to the serialized engine plan file.
        precision: Inference precision (e.g. ``"fp16"``, ``"int8"``).
        input_specs: List of input tensor specifications from the engine.
        output_specs: List of output tensor specifications from the engine.
        loaded_at: Timestamp when the model was loaded.
        status: Current status string (``"loaded"``, ``"unloaded"``,
            ``"error"``).
    """
    name: str
    version: str
    engine_path: str
    precision: str = "fp16"
    input_specs: list[dict] = field(default_factory=list)
    output_specs: list[dict] = field(default_factory=list)
    loaded_at: Optional[datetime] = None
    status: str = "unloaded"


class ModelRegistry:
    """Thread-safe registry for loading, unloading, and querying TensorRT models.

    On construction, the registry scans *model_dir* for ``.plan`` files and
    registers them as available (but not yet loaded) models.

    Args:
        model_dir: Directory to scan for ``.plan`` files.
    """

    def __init__(self, model_dir: str) -> None:
        self._model_dir = Path(model_dir)
        self._lock = threading.RLock()
        self._engines: dict[str, TRTEngine] = {}
        self._models: dict[str, ModelInfo] = {}

        self._scan_directory()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_model(self, name: str, engine_path: str,
                   version: str = "1") -> TRTEngine:
        """Load a TensorRT engine and register it under *name*.

        If a model with the same *name* is already loaded, it is unloaded
        first.

        Args:
            name: Registry key for the model.
            engine_path: Path to the ``.plan`` file.
            version: Version string for bookkeeping.

        Returns:
            The loaded :class:`TRTEngine` instance.

        Raises:
            FileNotFoundError: If *engine_path* does not exist.
            RuntimeError: If the engine fails to load.
        """
        with self._lock:
            if name in self._engines:
                logger.info("Model '%s' already loaded; unloading first.", name)
                self.unload_model(name)

            logger.info("Loading model '%s' v%s from %s", name, version, engine_path)
            engine = TRTEngine(engine_path)
            engine.load_engine()

            info = ModelInfo(
                name=name,
                version=version,
                engine_path=str(engine_path),
                input_specs=engine.get_input_spec(),
                output_specs=engine.get_output_spec(),
                loaded_at=datetime.utcnow(),
                status="loaded",
            )

            self._engines[name] = engine
            self._models[name] = info
            logger.info("Model '%s' loaded successfully.", name)
            return engine

    def unload_model(self, name: str) -> None:
        """Unload a model and free its resources.

        Args:
            name: Registry key of the model to unload.

        Raises:
            KeyError: If no model with *name* is registered.
        """
        with self._lock:
            if name not in self._models:
                raise KeyError(f"Model '{name}' is not registered.")

            engine = self._engines.pop(name, None)
            if engine is not None:
                engine.cleanup()

            self._models[name].status = "unloaded"
            self._models[name].loaded_at = None
            logger.info("Model '%s' unloaded.", name)

    def get_model(self, name: str) -> TRTEngine:
        """Return the loaded engine for *name*.

        Args:
            name: Registry key.

        Returns:
            The :class:`TRTEngine` instance.

        Raises:
            KeyError: If the model is not registered or not loaded.
        """
        with self._lock:
            if name not in self._engines:
                raise KeyError(f"Model '{name}' is not loaded.")
            return self._engines[name]

    def list_models(self) -> list[ModelInfo]:
        """Return info objects for all registered models.

        Returns:
            List of :class:`ModelInfo` instances.
        """
        with self._lock:
            return list(self._models.values())

    def get_model_info(self, name: str) -> ModelInfo:
        """Return detailed info for a specific model.

        Args:
            name: Registry key.

        Returns:
            :class:`ModelInfo` for the model.

        Raises:
            KeyError: If the model is not registered.
        """
        with self._lock:
            if name not in self._models:
                raise KeyError(f"Model '{name}' is not registered.")
            return self._models[name]

    def is_ready(self, name: str) -> bool:
        """Check whether the model is loaded and ready for inference.

        Args:
            name: Registry key.

        Returns:
            ``True`` if the model is loaded; ``False`` otherwise.
        """
        with self._lock:
            info = self._models.get(name)
            return info is not None and info.status == "loaded" and name in self._engines

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _scan_directory(self) -> None:
        """Scan the model directory for .plan files and pre-register them."""
        if not self._model_dir.is_dir():
            logger.warning("Model directory does not exist: %s", self._model_dir)
            return

        plan_files = list(self._model_dir.glob("*.plan"))
        logger.info("Found %d .plan files in %s", len(plan_files), self._model_dir)

        for plan_path in plan_files:
            name = plan_path.stem
            if name not in self._models:
                self._models[name] = ModelInfo(
                    name=name,
                    version="1",
                    engine_path=str(plan_path),
                    status="unloaded",
                )
                logger.debug("Pre-registered model '%s' from %s", name, plan_path)
