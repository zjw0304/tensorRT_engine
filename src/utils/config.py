"""Configuration management with YAML loading and environment variable overrides."""

import os
from dataclasses import dataclass, field

import yaml


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    log_level: str = "info"


@dataclass
class EngineConfig:
    default_precision: str = "fp16"
    max_batch_size: int = 32
    max_workspace_size_gb: int = 4
    builder_optimization_level: int = 3
    use_cuda_graph: bool = True
    warmup_iterations: int = 10
    timing_cache_path: str = "models/timing.cache"


@dataclass
class BatchingConfig:
    enabled: bool = True
    max_batch_size: int = 32
    max_queue_delay_ms: float = 50.0
    preferred_batch_sizes: list[int] = field(default_factory=lambda: [1, 4, 8, 16, 32])


@dataclass
class MonitoringConfig:
    prometheus_enabled: bool = True
    prometheus_port: int = 9090
    log_inference_latency: bool = True
    log_gpu_memory: bool = True


@dataclass
class GpuConfig:
    device_id: int = 0
    memory_pool_size_mb: int = 512
    use_pinned_memory: bool = True


@dataclass
class AppConfig:
    server: ServerConfig = field(default_factory=ServerConfig)
    engine: EngineConfig = field(default_factory=EngineConfig)
    batching: BatchingConfig = field(default_factory=BatchingConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)
    gpu: GpuConfig = field(default_factory=GpuConfig)
    model_repository: str = "models/"
    auto_load: bool = True


# Mapping of environment variable names to (config section, field name) tuples.
_ENV_OVERRIDES: dict[str, tuple[str, str]] = {
    "TRT_SERVER_HOST": ("server", "host"),
    "TRT_SERVER_PORT": ("server", "port"),
    "TRT_SERVER_WORKERS": ("server", "workers"),
    "TRT_SERVER_LOG_LEVEL": ("server", "log_level"),
    "TRT_ENGINE_PRECISION": ("engine", "default_precision"),
    "TRT_ENGINE_MAX_BATCH": ("engine", "max_batch_size"),
    "TRT_GPU_DEVICE_ID": ("gpu", "device_id"),
    "TRT_GPU_MEMORY_POOL_MB": ("gpu", "memory_pool_size_mb"),
    "TRT_MONITORING_PROMETHEUS_PORT": ("monitoring", "prometheus_port"),
}


def _cast_value(current: object, value: str) -> object:
    """Cast a string value to the type of *current*."""
    if isinstance(current, bool):
        return value.lower() in ("true", "1", "yes")
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    return value


def load_config(path: str) -> AppConfig:
    """Load configuration from a YAML file with environment variable overrides.

    Args:
        path: Filesystem path to the YAML configuration file.

    Returns:
        Fully resolved ``AppConfig`` instance.
    """
    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    server_raw = raw.get("server", {})
    engine_raw = raw.get("engine", {})
    batching_raw = raw.get("batching", {})
    monitoring_raw = raw.get("monitoring", {})
    gpu_raw = raw.get("gpu", {})
    models_raw = raw.get("models", {})

    config = AppConfig(
        server=ServerConfig(**{k: v for k, v in server_raw.items() if k in ServerConfig.__dataclass_fields__}),
        engine=EngineConfig(**{k: v for k, v in engine_raw.items() if k in EngineConfig.__dataclass_fields__}),
        batching=BatchingConfig(**{k: v for k, v in batching_raw.items() if k in BatchingConfig.__dataclass_fields__}),
        monitoring=MonitoringConfig(**{k: v for k, v in monitoring_raw.items() if k in MonitoringConfig.__dataclass_fields__}),
        gpu=GpuConfig(**{k: v for k, v in gpu_raw.items() if k in GpuConfig.__dataclass_fields__}),
        model_repository=models_raw.get("model_repository", "models/"),
        auto_load=models_raw.get("auto_load", True),
    )

    # Apply environment variable overrides
    for env_var, (section, field_name) in _ENV_OVERRIDES.items():
        env_value = os.environ.get(env_var)
        if env_value is not None:
            section_obj = getattr(config, section)
            current = getattr(section_obj, field_name)
            setattr(section_obj, field_name, _cast_value(current, env_value))

    return config
