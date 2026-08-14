"""Latency measurement with correct GPU synchronization.

On CUDA, kernel launches are asynchronous, so wall-clock timing around a call
measures launch overhead rather than execution. This module uses CUDA events
(which record on the device stream) for GPU work and falls back to
``time.perf_counter`` on CPU. Warmup iterations absorb one-time costs (autograd
graph construction, cuDNN autotuning, lazy allocation) before timed repeats.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class TimingStats:
    """Summary statistics over repeated latency measurements.

    Args:
        mean_ms: Mean latency in milliseconds.
        std_ms: Standard deviation of latency in milliseconds.
        p50_ms: Median (50th percentile) latency in milliseconds.
        p95_ms: 95th percentile latency in milliseconds.
        p99_ms: 99th percentile latency in milliseconds.
        p999_ms: 99.9th percentile latency in milliseconds.
        max_ms: Maximum latency observed.
        first_run_ms: Latency of the first (warmup) iteration, or None if not tracked.
        repeats: Number of timed iterations.
    """

    mean_ms: float
    std_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    p999_ms: float
    max_ms: float
    first_run_ms: float | None
    repeats: int

    @property
    def cv(self) -> float:
        """Return the coefficient of variation (std / mean); 0.0 if mean is 0."""
        return self.std_ms / self.mean_ms if self.mean_ms > 0 else 0.0


def _summarize(
    samples_ms: list[float], repeats: int, first_run_ms: float | None = None
) -> TimingStats:
    """Reduce raw millisecond samples to :class:`TimingStats`.

    Args:
        samples_ms: Per-iteration latencies in milliseconds.
        repeats: Number of timed iterations (length of ``samples_ms``).
        first_run_ms: Optional latency of the first (warmup) iteration.

    Returns:
        Summary statistics over the samples.
    """
    arr = np.asarray(samples_ms, dtype=np.float64)
    return TimingStats(
        mean_ms=float(arr.mean()),
        std_ms=float(arr.std()),
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        p999_ms=float(np.percentile(arr, 99.9)),
        max_ms=float(arr.max()),
        first_run_ms=first_run_ms,
        repeats=repeats,
    )


def time_callable(
    fn: Callable[[], object],
    device: torch.device,
    warmup: int = 3,
    repeats: int = 20,
) -> TimingStats:
    """Time a zero-argument callable with warmup and device synchronization.

    Args:
        fn: The callable to benchmark; its return value is ignored.
        device: Device the work runs on; selects CUDA-event vs wall-clock timing.
        warmup: Number of untimed warmup iterations.
        repeats: Number of timed iterations.

    Returns:
        Summary statistics across the timed iterations.

    Raises:
        ValueError: If ``repeats`` is not positive.
    """
    if repeats <= 0:
        raise ValueError(f"repeats must be positive, got {repeats}.")

    for _ in range(warmup):
        fn()

    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.synchronize(device)

    # Record first run separately to detect warm-up effects
    first_run_ms: float | None = None
    if use_cuda:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize(device)
        first_run_ms = start.elapsed_time(end)
    else:
        begin = time.perf_counter()
        fn()
        first_run_ms = (time.perf_counter() - begin) * 1_000.0

    samples_ms: list[float] = [first_run_ms]
    for _ in range(repeats - 1):
        if use_cuda:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize(device)
            samples_ms.append(start.elapsed_time(end))
        else:
            begin = time.perf_counter()
            fn()
            samples_ms.append((time.perf_counter() - begin) * 1_000.0)

    return _summarize(samples_ms, repeats, first_run_ms)
