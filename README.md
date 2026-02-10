# TensorRT GPU Inference Engine

A high-performance inference server that converts and deploys deep learning models using NVIDIA TensorRT for GPU-accelerated inference. Exposes a KServe v2-compatible REST API with dynamic batching, multi-model management, and Prometheus monitoring.

## Features

- **Multi-format model conversion** -- PyTorch, TensorFlow, and ONNX models to optimized TensorRT engines
- **Precision modes** -- FP32, FP16, and INT8 (with calibration) for latency/accuracy trade-offs
- **Dynamic shape support** -- configurable min/opt/max shapes per input tensor
- **Async inference** -- overlapped CUDA stream execution with PyCUDA
- **Dynamic batching** -- automatic request aggregation with configurable batch size and queue delay
- **Multi-model registry** -- load, unload, and hot-swap models at runtime
- **KServe v2 REST API** -- standard inference protocol with FastAPI
- **Prometheus metrics** -- latency histograms, request counters, GPU memory gauges
- **GPU memory pooling** -- reusable device buffer pool to reduce allocation overhead

## Architecture

```
                         +------------------+
                         |   REST Client    |
                         +--------+---------+
                                  |
                         +--------v---------+
                         |  FastAPI Server   |
                         |  (KServe v2 API)  |
                         +--------+---------+
                                  |
                    +-------------+-------------+
                    |                           |
           +--------v---------+       +--------v---------+
           |  Model Registry  |       | Inference Profiler|
           |  (load/unload)   |       | (Prometheus)      |
           +--------+---------+       +------------------+
                    |
           +--------v---------+
           | Batch Processor  |
           | (dynamic batching)|
           +--------+---------+
                    |
           +--------v---------+
           |   TRT Engine     |
           |  (CUDA inference)|
           +--------+---------+
                    |
           +--------v---------+
           |  Memory Manager  |
           |  (buffer pool)   |
           +------------------+
```

## Quick Start

### Prerequisites

- NVIDIA GPU with CUDA support
- CUDA Toolkit 12.x
- TensorRT 10.x
- Python 3.10+

### Installation with pip

```bash
# Clone the repository
git clone <repo-url> && cd tensorRT_engine

# Install dependencies
pip install -r requirements.txt

# Run the server
python -m src.main --config configs/default.yaml
```

### Installation with Docker

```bash
# Build the image
docker build -t trt-engine .

# Run the container
docker run --gpus all -p 8000:8000 -v ./models:/app/models trt-engine
```

## Model Conversion

### Convert a PyTorch model

```python
from src.converter import PyTorchConverter, ConversionConfig

config = ConversionConfig(
    input_path="model.pt",
    output_path="model.plan",
    precision="fp16",
    max_batch_size=32,
    dynamic_shapes={
        "input": {
            "min": (1, 3, 224, 224),
            "opt": (8, 3, 224, 224),
            "max": (32, 3, 224, 224),
        }
    },
)

converter = PyTorchConverter()
engine_path = converter.convert(config)
```

### Convert an ONNX model

```python
from src.converter import OnnxConverter, ConversionConfig

config = ConversionConfig(
    input_path="model.onnx",
    output_path="model.plan",
    precision="fp16",
)

converter = OnnxConverter()
engine_path = converter.convert(config)
```

### Convert a TensorFlow model

```python
from src.converter import TensorFlowConverter, ConversionConfig

config = ConversionConfig(
    input_path="saved_model/",
    output_path="model.plan",
    precision="fp16",
)

converter = TensorFlowConverter()
engine_path = converter.convert(config)
```

## Running the Server

```bash
# Start with default configuration
python -m src.main

# Custom host, port, and log level
python -m src.main --host 0.0.0.0 --port 8080 --log-level debug

# Custom configuration file
python -m src.main --config configs/production.yaml
```

Environment variables override YAML settings:

| Variable | Description |
|---|---|
| `TRT_SERVER_HOST` | Server bind address |
| `TRT_SERVER_PORT` | Server port |
| `TRT_ENGINE_PRECISION` | Default precision (fp32/fp16/int8) |
| `TRT_ENGINE_MAX_BATCH` | Max batch size |
| `TRT_GPU_DEVICE_ID` | CUDA device index |

## API Reference

All endpoints follow the [KServe v2 inference protocol](https://kserve.github.io/website/latest/modelserving/data_plane/v2_protocol/).

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/v2/health/live` | Liveness probe |
| `GET` | `/v2/health/ready` | Readiness probe |
| `GET` | `/v2/models` | List loaded models |
| `GET` | `/v2/models/{name}` | Get model metadata |
| `POST` | `/v2/models/{name}/load` | Load a model engine |
| `DELETE` | `/v2/models/{name}/unload` | Unload a model |
| `POST` | `/v2/models/{name}/infer` | Run inference |
| `GET` | `/metrics` | Prometheus metrics |

### Inference request example

```bash
curl -X POST http://localhost:8000/v2/models/resnet50/infer \
  -H "Content-Type: application/json" \
  -d '{
    "inputs": [{
      "name": "input",
      "shape": [1, 3, 224, 224],
      "datatype": "FP32",
      "data": [0.0, 0.1, ...]
    }]
  }'
```

## Configuration

The server is configured via YAML files (see `configs/default.yaml`):

```yaml
server:
  host: "0.0.0.0"
  port: 8000
  workers: 1
  log_level: "info"

engine:
  default_precision: "fp16"
  max_batch_size: 32
  max_workspace_size_gb: 4
  builder_optimization_level: 3
  warmup_iterations: 10

batching:
  enabled: true
  max_batch_size: 32
  max_queue_delay_ms: 50
  preferred_batch_sizes: [1, 4, 8, 16, 32]

monitoring:
  prometheus_enabled: true
  prometheus_port: 9090

gpu:
  device_id: 0
  memory_pool_size_mb: 512
  use_pinned_memory: true
```

## Benchmarking

Run latency and throughput benchmarks against a compiled engine:

```bash
python -m benchmarks.benchmark_engine \
  --engine-path models/resnet50.plan \
  --batch-sizes 1,4,8,16,32 \
  --warmup 50 \
  --iterations 1000 \
  --output results.json
```

Output includes a formatted table with per-batch-size statistics:

```
 Batch |   Mean(ms) |    P50(ms) |    P95(ms) |    P99(ms) |    Std(ms) |     Throughput
---------------------------------------------------------------------------------------
     1 |       1.23 |       1.20 |       1.45 |       1.62 |       0.11 |    812.3 inf/s
     4 |       2.10 |       2.05 |       2.50 |       2.85 |       0.18 |   1904.8 inf/s
     8 |       3.45 |       3.40 |       4.10 |       4.55 |       0.25 |   2318.8 inf/s
    16 |       5.80 |       5.70 |       6.90 |       7.40 |       0.42 |   2758.6 inf/s
    32 |      10.20 |      10.00 |      12.10 |      13.00 |       0.75 |   3137.3 inf/s
```

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run only CPU tests (skip GPU-dependent tests)
pytest tests/ -v -k "not gpu"

# Run with coverage
pytest tests/ --cov=src --cov-report=term-missing
```

## Troubleshooting

**Engine build fails with "out of memory"**
Reduce `engine.max_workspace_size_gb` in the config or use a smaller model. INT8 calibration also requires significant memory during the build phase.

**FP16/INT8 not supported warning**
The GPU does not have native FP16/INT8 support. TensorRT will fall back to FP32 for unsupported layers. Check GPU compute capability (SM 7.0+ recommended for FP16, SM 7.5+ for INT8).

**Model loading fails with "deserialization error"**
TensorRT engines are not portable across GPU architectures or TensorRT versions. Rebuild the engine on the target hardware with the installed TensorRT version.

**High latency on first inference**
Run warmup iterations after loading the engine. The server does this automatically based on `engine.warmup_iterations` in the config.

**CUDA out of memory during inference**
Reduce `batching.max_batch_size` or `gpu.memory_pool_size_mb`. Check for memory leaks by monitoring the `/metrics` endpoint.

## Technology Stack

| Component | Version |
|---|---|
| TensorRT | 10.x |
| CUDA Toolkit | 12.x |
| Python | 3.10+ |
| FastAPI | 0.100+ |
| PyCUDA | 2024.1+ |
| Prometheus Client | 0.20+ |
| ONNX | 1.15+ |
| PyTorch | 2.0+ |
