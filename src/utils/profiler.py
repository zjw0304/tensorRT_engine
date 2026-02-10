"""Performance profiling with Prometheus metrics."""

from prometheus_client import Counter, Gauge, Histogram

INFERENCE_LATENCY = Histogram(
    "inference_latency_seconds",
    "Inference latency",
    ["model_name"],
)

INFERENCE_COUNT = Counter(
    "inference_requests_total",
    "Total inference requests",
    ["model_name", "status"],
)

GPU_MEMORY_USAGE = Gauge(
    "gpu_memory_usage_bytes",
    "GPU memory usage",
    ["device_id"],
)

MODELS_LOADED = Gauge(
    "models_loaded_total",
    "Number of loaded models",
)

BATCH_SIZE = Histogram(
    "inference_batch_size",
    "Batch sizes used",
    ["model_name"],
)


class InferenceProfiler:
    """Records inference and system metrics to Prometheus."""

    def record_inference(
        self,
        model_name: str,
        latency_s: float,
        batch_size: int,
        success: bool,
    ) -> None:
        """Record metrics for a single inference call.

        Args:
            model_name: Name of the model that ran inference.
            latency_s: Inference latency in seconds.
            batch_size: Number of samples in the batch.
            success: Whether the inference succeeded.
        """
        status = "success" if success else "error"
        INFERENCE_LATENCY.labels(model_name=model_name).observe(latency_s)
        INFERENCE_COUNT.labels(model_name=model_name, status=status).inc()
        BATCH_SIZE.labels(model_name=model_name).observe(batch_size)

    def record_gpu_memory(self, device_id: int, used_bytes: int) -> None:
        """Update GPU memory usage gauge.

        Args:
            device_id: GPU device index.
            used_bytes: Memory used in bytes.
        """
        GPU_MEMORY_USAGE.labels(device_id=str(device_id)).set(used_bytes)

    def record_model_loaded(self, count: int) -> None:
        """Update the total number of loaded models.

        Args:
            count: Current number of loaded models.
        """
        MODELS_LOADED.set(count)
