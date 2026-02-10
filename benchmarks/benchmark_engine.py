#!/usr/bin/env python3
"""Performance benchmarking for TensorRT inference engines.

Measures latency (p50/p95/p99), throughput (inferences/sec), and GPU memory
usage across configurable batch sizes.

Usage:
    python -m benchmarks.benchmark_engine \
        --engine-path models/resnet50.plan \
        --batch-sizes 1,4,8,16,32 \
        --warmup 50 \
        --iterations 1000 \
        --output results.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class LatencyStats:
    """Latency statistics for a single batch-size configuration."""
    batch_size: int
    iterations: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    p99_ms: float
    std_ms: float
    min_ms: float
    max_ms: float


@dataclass
class ThroughputStats:
    """Throughput statistics for a single batch-size configuration."""
    batch_size: int
    duration_s: float
    total_inferences: int
    inferences_per_sec: float


@dataclass
class BenchmarkResult:
    """Complete benchmark results across all batch sizes."""
    engine_path: str
    precision: str
    latency: list[LatencyStats] = field(default_factory=list)
    throughput: list[ThroughputStats] = field(default_factory=list)
    gpu_memory_mb: float = 0.0


class BenchmarkRunner:
    """Runs latency and throughput benchmarks on a TensorRT engine."""

    def __init__(self, engine_path: str, precision: str = "fp16") -> None:
        self.engine_path = engine_path
        self.precision = precision
        self._engine = None
        self._input_specs: list[dict] = []

    def load_engine(self) -> None:
        """Load the TensorRT engine from disk."""
        from src.engine.trt_engine import TRTEngine

        self._engine = TRTEngine(self.engine_path)
        self._engine.load_engine()
        self._input_specs = self._engine.get_input_spec()
        print(f"Engine loaded: {self.engine_path}")
        print(f"  Inputs:  {len(self._input_specs)}")
        print(f"  Outputs: {len(self._engine.get_output_spec())}")

    def _make_dummy_inputs(self, batch_size: int) -> dict[str, np.ndarray]:
        """Create dummy input arrays for the given batch size."""
        inputs: dict[str, np.ndarray] = {}
        for spec in self._input_specs:
            shape = list(spec["shape"])
            # Replace dynamic dimensions (typically -1 at dim 0) with batch_size.
            shape[0] = batch_size
            for i in range(1, len(shape)):
                if shape[i] <= 0:
                    shape[i] = 1
            inputs[spec["name"]] = np.random.randn(*shape).astype(spec["dtype"])
        return inputs

    def run_latency_benchmark(
        self, batch_size: int, warmup: int, iterations: int
    ) -> LatencyStats:
        """Measure per-inference latency for a given batch size.

        Args:
            batch_size: Number of samples per inference call.
            warmup: Number of warmup iterations (not measured).
            iterations: Number of timed iterations.

        Returns:
            LatencyStats with timing percentiles.
        """
        assert self._engine is not None, "Engine not loaded"
        inputs = self._make_dummy_inputs(batch_size)

        # Warmup
        for _ in range(warmup):
            self._engine.infer(inputs)

        # Timed iterations
        latencies: list[float] = []
        for _ in range(iterations):
            start = time.perf_counter()
            self._engine.infer(inputs)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latencies.append(elapsed_ms)

        arr = np.array(latencies)
        return LatencyStats(
            batch_size=batch_size,
            iterations=iterations,
            mean_ms=float(np.mean(arr)),
            median_ms=float(np.median(arr)),
            p95_ms=float(np.percentile(arr, 95)),
            p99_ms=float(np.percentile(arr, 99)),
            std_ms=float(np.std(arr)),
            min_ms=float(np.min(arr)),
            max_ms=float(np.max(arr)),
        )

    def run_throughput_benchmark(
        self, batch_size: int, duration_s: float = 10.0
    ) -> ThroughputStats:
        """Measure sustained throughput over a fixed time window.

        Args:
            batch_size: Number of samples per inference call.
            duration_s: Duration of the measurement window in seconds.

        Returns:
            ThroughputStats with inferences-per-second.
        """
        assert self._engine is not None, "Engine not loaded"
        inputs = self._make_dummy_inputs(batch_size)

        count = 0
        start = time.perf_counter()
        while (time.perf_counter() - start) < duration_s:
            self._engine.infer(inputs)
            count += 1

        elapsed = time.perf_counter() - start
        total_inferences = count * batch_size
        return ThroughputStats(
            batch_size=batch_size,
            duration_s=elapsed,
            total_inferences=total_inferences,
            inferences_per_sec=total_inferences / elapsed if elapsed > 0 else 0.0,
        )

    def get_gpu_memory_mb(self) -> float:
        """Query current GPU memory usage in megabytes."""
        try:
            import pycuda.driver as cuda
            free, total = cuda.mem_get_info()
            used_mb = (total - free) / (1024 * 1024)
            return round(used_mb, 2)
        except Exception:
            return 0.0

    def generate_report(
        self,
        batch_sizes: list[int],
        warmup: int,
        iterations: int,
        throughput_duration_s: float = 10.0,
    ) -> BenchmarkResult:
        """Run the full benchmark suite and return aggregated results.

        Args:
            batch_sizes: List of batch sizes to benchmark.
            warmup: Number of warmup iterations per batch size.
            iterations: Number of timed iterations per batch size.
            throughput_duration_s: Duration of each throughput test.

        Returns:
            BenchmarkResult with all latency, throughput, and memory data.
        """
        result = BenchmarkResult(
            engine_path=self.engine_path, precision=self.precision
        )

        for bs in batch_sizes:
            print(f"\n--- Batch size: {bs} ---")

            lat = self.run_latency_benchmark(bs, warmup, iterations)
            result.latency.append(lat)
            print(
                f"  Latency: mean={lat.mean_ms:.2f}ms  "
                f"p50={lat.median_ms:.2f}ms  "
                f"p95={lat.p95_ms:.2f}ms  "
                f"p99={lat.p99_ms:.2f}ms  "
                f"std={lat.std_ms:.2f}ms"
            )

            tp = self.run_throughput_benchmark(bs, throughput_duration_s)
            result.throughput.append(tp)
            print(
                f"  Throughput: {tp.inferences_per_sec:.1f} inferences/sec "
                f"({tp.total_inferences} in {tp.duration_s:.1f}s)"
            )

        result.gpu_memory_mb = self.get_gpu_memory_mb()
        print(f"\nGPU memory usage: {result.gpu_memory_mb:.1f} MB")
        return result

    def cleanup(self) -> None:
        """Release engine resources."""
        if self._engine is not None:
            self._engine.cleanup()
            self._engine = None


def _print_summary_table(result: BenchmarkResult) -> None:
    """Print a formatted summary table to stdout."""
    header = (
        f"{'Batch':>6} | {'Mean(ms)':>10} | {'P50(ms)':>10} | "
        f"{'P95(ms)':>10} | {'P99(ms)':>10} | {'Std(ms)':>10} | "
        f"{'Throughput':>14}"
    )
    separator = "-" * len(header)

    print(f"\n{'=' * len(header)}")
    print(f"Benchmark Results: {result.engine_path}")
    print(f"Precision: {result.precision}")
    print(f"{'=' * len(header)}")
    print(header)
    print(separator)

    tp_map = {t.batch_size: t for t in result.throughput}
    for lat in result.latency:
        tp = tp_map.get(lat.batch_size)
        tp_str = f"{tp.inferences_per_sec:.1f} inf/s" if tp else "N/A"
        print(
            f"{lat.batch_size:>6} | {lat.mean_ms:>10.2f} | "
            f"{lat.median_ms:>10.2f} | {lat.p95_ms:>10.2f} | "
            f"{lat.p99_ms:>10.2f} | {lat.std_ms:>10.2f} | "
            f"{tp_str:>14}"
        )

    print(separator)
    print(f"GPU Memory: {result.gpu_memory_mb:.1f} MB")
    print()


def _save_json(result: BenchmarkResult, path: str) -> None:
    """Serialize benchmark results to a JSON file."""
    data = {
        "engine_path": result.engine_path,
        "precision": result.precision,
        "gpu_memory_mb": result.gpu_memory_mb,
        "latency": [
            {
                "batch_size": s.batch_size,
                "iterations": s.iterations,
                "mean_ms": s.mean_ms,
                "median_ms": s.median_ms,
                "p95_ms": s.p95_ms,
                "p99_ms": s.p99_ms,
                "std_ms": s.std_ms,
                "min_ms": s.min_ms,
                "max_ms": s.max_ms,
            }
            for s in result.latency
        ],
        "throughput": [
            {
                "batch_size": s.batch_size,
                "duration_s": s.duration_s,
                "total_inferences": s.total_inferences,
                "inferences_per_sec": s.inferences_per_sec,
            }
            for s in result.throughput
        ],
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Results saved to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark a TensorRT engine for latency and throughput."
    )
    parser.add_argument(
        "--engine-path", required=True, help="Path to the TensorRT .plan engine file"
    )
    parser.add_argument(
        "--batch-sizes",
        default="1,4,8,16,32",
        help="Comma-separated list of batch sizes to test (default: 1,4,8,16,32)",
    )
    parser.add_argument(
        "--precision", default="fp16", help="Precision label for reporting (default: fp16)"
    )
    parser.add_argument(
        "--warmup", type=int, default=50, help="Number of warmup iterations (default: 50)"
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=1000,
        help="Number of timed iterations per batch size (default: 1000)",
    )
    parser.add_argument(
        "--throughput-duration",
        type=float,
        default=10.0,
        help="Duration in seconds for throughput tests (default: 10.0)",
    )
    parser.add_argument(
        "--output", default=None, help="Path to save results as JSON (optional)"
    )
    args = parser.parse_args()

    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",")]

    runner = BenchmarkRunner(args.engine_path, precision=args.precision)
    try:
        runner.load_engine()
        result = runner.generate_report(
            batch_sizes=batch_sizes,
            warmup=args.warmup,
            iterations=args.iterations,
            throughput_duration_s=args.throughput_duration,
        )
        _print_summary_table(result)

        if args.output:
            _save_json(result, args.output)
    finally:
        runner.cleanup()


if __name__ == "__main__":
    main()
