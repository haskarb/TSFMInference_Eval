"""Grid-sweep runner: measure every (model x context x batch x horizon) point.

For each model the runner loads it once, then sweeps the configured grid. Every
config is measured for latency and peak memory on synthetic input of the exact
shape. A config that exhausts GPU memory is caught, recorded with status
``"oom"``, and the sweep continues -- one oversized point never aborts the run.
Results are collected as a tidy Polars frame and written to Parquet.
"""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl
import torch
from tqdm.auto import tqdm

from tsfm_bench.adapters.base import ForecastAdapter
from tsfm_bench.bench.memory import measure_memory
from tsfm_bench.bench.timing import time_callable
from tsfm_bench.bench.utilization import measure_utilization
from tsfm_bench.config import ModelSpec, RunConfig
from tsfm_bench.data.synthetic import make_context_batch
from tsfm_bench.registry import build_adapter

logger = logging.getLogger(__name__)

_RESULT_SCHEMA: dict[str, type[pl.DataType]] = {
    "model": pl.Utf8,
    "model_key": pl.Utf8,
    "device": pl.Utf8,
    "context_length": pl.Int64,
    "batch_size": pl.Int64,
    "horizon": pl.Int64,
    "status": pl.Utf8,
    # Latency metrics
    "latency_ms_mean": pl.Float64,
    "latency_ms_std": pl.Float64,
    "latency_ms_p50": pl.Float64,
    "latency_ms_p95": pl.Float64,
    "latency_ms_p99": pl.Float64,
    "latency_ms_p999": pl.Float64,
    "latency_ms_max": pl.Float64,
    "latency_ms_first_run": pl.Float64,
    "latency_cv": pl.Float64,
    # Throughput
    "throughput_series_per_s": pl.Float64,
    # Memory metrics (detailed breakdown)
    "memory_initial_gib": pl.Float64,
    "memory_activation_gib": pl.Float64,
    "memory_peak_gib": pl.Float64,
    "memory_mean_gib": pl.Float64,
    "memory_per_batch_item_mib": pl.Float64,
    # GPU utilization
    "gpu_util_pct": pl.Float64,
    "gpu_mem_util_pct": pl.Float64,
    "gpu_power_watts": pl.Float64,
    # Quality checks
    "variance_ok": pl.Boolean,
    "first_run_anomaly": pl.Boolean,
    "detail": pl.Utf8,
}


def resolve_device(name: str) -> torch.device:
    """Resolve a device name, honoring ``"auto"``.

    Args:
        name: ``"auto"``, ``"cuda"``, or ``"cpu"``.

    Returns:
        The resolved torch device (CUDA when available under ``"auto"``).
    """
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _skip_rows(spec: ModelSpec, device: torch.device, detail: str) -> list[dict]:
    """Build a single skip row for a model that could not be loaded.

    Args:
        spec: The model specification.
        device: The resolved device.
        detail: Human-readable reason for the skip.

    Returns:
        A one-element list holding the skip row.
    """
    return [
        {
            "model": spec.name,
            "model_key": spec.key,
            "device": device.type,
            "context_length": None,
            "batch_size": None,
            "horizon": None,
            "status": "skipped",
            "latency_ms_mean": None,
            "latency_ms_std": None,
            "latency_ms_p50": None,
            "latency_ms_p95": None,
            "latency_ms_p99": None,
            "latency_ms_p999": None,
            "latency_ms_max": None,
            "latency_ms_first_run": None,
            "latency_cv": None,
            "throughput_series_per_s": None,
            "memory_initial_gib": None,
            "memory_activation_gib": None,
            "memory_peak_gib": None,
            "memory_mean_gib": None,
            "memory_per_batch_item_mib": None,
            "gpu_util_pct": None,
            "gpu_mem_util_pct": None,
            "gpu_power_watts": None,
            "variance_ok": None,
            "first_run_anomaly": None,
            "detail": detail,
        }
    ]


def _benchmark_model(
    spec: ModelSpec, cfg: RunConfig, device: torch.device
) -> list[dict]:
    """Load one model and sweep the full grid against it.

    Args:
        spec: The model to benchmark.
        cfg: The run configuration (grid and timing knobs).
        device: The resolved device.

    Returns:
        One result row per grid config, or a single skip row on load failure.
    """
    adapter = build_adapter(spec)
    try:
        adapter.load(device)
    except (FileNotFoundError, ImportError, RuntimeError) as exc:
        logger.error("Skipping %s: %s", spec.name, exc)
        return _skip_rows(spec, device, str(exc))

    rows: list[dict] = []
    configs = cfg.grid.iter_configs()
    for context_length, batch_size, horizon in tqdm(
        configs, desc=f"Bench {spec.name}", unit="cfg", leave=False
    ):
        rows.append(
            _benchmark_one(adapter, cfg, device, context_length, batch_size, horizon)
        )
    adapter.unload()
    return rows


def _benchmark_one(
    adapter: ForecastAdapter,
    cfg: RunConfig,
    device: torch.device,
    context_length: int,
    batch_size: int,
    horizon: int,
    model_weight_bytes: int | None = None,
) -> dict:
    """Measure a single grid point for a loaded adapter.

    Args:
        adapter: The loaded model adapter.
        cfg: The run configuration.
        device: The resolved device.
        context_length: Context size for this point.
        batch_size: Batch size for this point.
        horizon: Forecast horizon for this point.

    Returns:
        A single tidy result row.
    """
    base = {
        "model": adapter.name,
        "model_key": adapter.key,
        "device": device.type,
        "context_length": context_length,
        "batch_size": batch_size,
        "horizon": horizon,
    }
    if context_length > adapter.max_context:
        return {
            **base,
            "status": "unsupported",
            "latency_ms_mean": None,
            "latency_ms_std": None,
            "latency_ms_p50": None,
            "latency_ms_p95": None,
            "latency_ms_p99": None,
            "latency_ms_p999": None,
            "latency_ms_max": None,
            "latency_ms_first_run": None,
            "latency_cv": None,
            "throughput_series_per_s": None,
            "memory_initial_gib": None,
            "memory_activation_gib": None,
            "memory_peak_gib": None,
            "memory_mean_gib": None,
            "memory_per_batch_item_mib": None,
            "gpu_util_pct": None,
            "gpu_mem_util_pct": None,
            "gpu_power_watts": None,
            "variance_ok": None,
            "first_run_anomaly": None,
            "detail": f"context {context_length} > max_context {adapter.max_context}",
        }

    batch = make_context_batch(
        batch_size, context_length, device, seed=cfg.seed, dtype=torch.float32
    )

    def _call() -> None:
        adapter.forecast(batch, horizon)

    try:
        adapter.prepare(context_length, batch_size, horizon)
        timing = time_callable(_call, device, warmup=cfg.warmup, repeats=cfg.repeats)
        memory = measure_memory(_call, device)
        utilization = measure_utilization(_call, device)
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        logger.error(
            "OOM at %s ctx=%d batch=%d: %s",
            adapter.name,
            context_length,
            batch_size,
            exc,
        )
        return {
            **base,
            "status": "oom",
            "latency_ms_mean": None,
            "latency_ms_std": None,
            "latency_ms_p50": None,
            "latency_ms_p95": None,
            "latency_ms_p99": None,
            "latency_ms_p999": None,
            "latency_ms_max": None,
            "latency_ms_first_run": None,
            "latency_cv": None,
            "throughput_series_per_s": None,
            "memory_initial_gib": None,
            "memory_activation_gib": None,
            "memory_peak_gib": None,
            "memory_mean_gib": None,
            "memory_per_batch_item_mib": None,
            "gpu_util_pct": None,
            "gpu_mem_util_pct": None,
            "gpu_power_watts": None,
            "variance_ok": None,
            "first_run_anomaly": None,
            "detail": "CUDA out of memory",
        }

    throughput = batch_size / (timing.mean_ms / 1_000.0) if timing.mean_ms > 0 else None
    memory_per_item = (
        (memory.peak_gib or 0) * 1024 / batch_size if batch_size > 0 else None
    )
    first_run_anomaly = (
        timing.first_run_ms is not None
        and timing.mean_ms > 0
        and (timing.first_run_ms / timing.mean_ms) > 1.5
    )

    return {
        **base,
        "status": "ok",
        "latency_ms_mean": timing.mean_ms,
        "latency_ms_std": timing.std_ms,
        "latency_ms_p50": timing.p50_ms,
        "latency_ms_p95": timing.p95_ms,
        "latency_ms_p99": timing.p99_ms,
        "latency_ms_p999": timing.p999_ms,
        "latency_ms_max": timing.max_ms,
        "latency_ms_first_run": timing.first_run_ms,
        "latency_cv": timing.cv,
        "throughput_series_per_s": throughput,
        "memory_initial_gib": memory.initial_gib,
        "memory_activation_gib": memory.activation_gib,
        "memory_peak_gib": memory.peak_gib,
        "memory_mean_gib": memory.mean_gib,
        "memory_per_batch_item_mib": memory_per_item,
        "gpu_util_pct": utilization.gpu_util_pct,
        "gpu_mem_util_pct": utilization.mem_util_pct,
        "gpu_power_watts": utilization.power_watts,
        "variance_ok": timing.cv <= cfg.variance_threshold,
        "first_run_anomaly": first_run_anomaly,
        "detail": "",
    }


def run_benchmark(cfg: RunConfig) -> pl.DataFrame:
    """Run the full benchmark sweep across all configured models.

    Args:
        cfg: The run configuration.

    Returns:
        A tidy Polars frame with one row per (model, config) measurement.
    """
    device = resolve_device(cfg.device)
    logger.info("Running benchmark on device: %s", device)

    all_rows: list[dict] = []
    for spec in tqdm(cfg.models, desc="Models", unit="model"):
        all_rows.extend(_benchmark_model(spec, cfg, device))

    return pl.DataFrame(all_rows, schema=_RESULT_SCHEMA)


def write_results(frame: pl.DataFrame, output_dir: str, name: str) -> Path:
    """Write a results frame to Parquet, creating ``output_dir`` if needed.

    Args:
        frame: The results frame.
        output_dir: Destination directory.
        name: File stem (``.parquet`` is appended).

    Returns:
        The path written.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.parquet"
    frame.write_parquet(path)
    logger.info("Wrote %d rows to %s", frame.height, path)
    return path
