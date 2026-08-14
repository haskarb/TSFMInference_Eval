"""Peak GPU memory measurement around a callable.

Uses the CUDA caching-allocator statistics: ``reset_peak_memory_stats`` zeroes
the high-water mark, the callable runs, and ``max_memory_allocated`` reports the
peak tensor memory observed during it. On CPU these are unavailable and reported
as ``None`` so the harness stays runnable without a GPU.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

_BYTES_PER_GIB = 1024**3


@dataclass(frozen=True)
class MemoryStats:
    """Detailed memory summary for a measured region.

    Args:
        peak_gib: Peak allocated memory in GiB, or ``None`` on CPU.
        mean_gib: Mean allocated memory during the measurement.
        initial_gib: Memory allocated before the callable, or ``None`` on CPU.
        activation_gib: Activation memory (peak - initial), or ``None`` on CPU.
    """

    peak_gib: float | None
    mean_gib: float | None = None
    initial_gib: float | None = None
    activation_gib: float | None = None


def measure_memory(fn: Callable[[], object], device: torch.device) -> MemoryStats:
    """Measure peak, activation, and average GPU memory during a callable.

    Args:
        fn: The callable to run; its return value is ignored.
        device: Device to measure; CPU yields ``peak_gib=None``.

    Returns:
        The detailed memory summary for the call.
    """
    if device.type != "cuda":
        fn()
        return MemoryStats(peak_gib=None)

    torch.cuda.synchronize(device)
    initial_bytes = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)

    fn()

    torch.cuda.synchronize(device)
    peak_bytes = torch.cuda.max_memory_allocated(device)
    current_bytes = torch.cuda.memory_allocated(device)

    activation_bytes = peak_bytes - initial_bytes

    return MemoryStats(
        peak_gib=peak_bytes / _BYTES_PER_GIB,
        mean_gib=(current_bytes + peak_bytes) / 2 / _BYTES_PER_GIB,
        initial_gib=initial_bytes / _BYTES_PER_GIB,
        activation_gib=activation_bytes / _BYTES_PER_GIB,
    )
