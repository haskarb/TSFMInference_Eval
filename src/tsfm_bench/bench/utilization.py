"""GPU utilization measurement (utilization %, memory utilization %, power draw)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class UtilizationStats:
    """GPU utilization metrics during inference.

    Args:
        gpu_util_pct: GPU core utilization percentage (0-100), or None on CPU.
        mem_util_pct: GPU memory utilization percentage (0-100), or None on CPU.
        power_watts: GPU power draw in watts, or None if unavailable.
    """

    gpu_util_pct: float | None = None
    mem_util_pct: float | None = None
    power_watts: float | None = None


def measure_utilization(
    fn: Callable[[], object], device: torch.device
) -> UtilizationStats:
    """Measure GPU utilization metrics during a callable.

    This is a best-effort implementation. Full metrics require nvidia-ml-py and
    the NVIDIA Management Library, which may not be available in all environments.

    Args:
        fn: The callable to run; its return value is ignored.
        device: Device to measure; CPU yields all metrics as None.

    Returns:
        GPU utilization summary (may have None fields if unavailable).
    """
    if device.type != "cuda":
        fn()
        return UtilizationStats()

    # Memory utilization is easiest: use PyTorch's built-in stats
    torch.cuda.synchronize(device)
    try:
        total_memory = torch.cuda.get_device_properties(device).total_memory
        allocated_before = torch.cuda.memory_allocated(device)
    except Exception:
        return UtilizationStats()

    fn()

    try:
        allocated_after = torch.cuda.memory_allocated(device)
        mem_util_pct = (allocated_after / total_memory) * 100.0
    except Exception:
        mem_util_pct = None

    # GPU utilization % and power watts require nvidia-ml-py
    gpu_util_pct: float | None = None
    power_watts: float | None = None

    try:
        from pynvml import (
            nvmlDeviceGetHandleByIndex,
            nvmlDeviceGetUtilizationRates,
            nvmlDeviceGetPowerUsage,
            nvmlInit,
            nvmlShutdown,
        )

        try:
            nvmlInit()
            handle = nvmlDeviceGetHandleByIndex(device.index or 0)
            util = nvmlDeviceGetUtilizationRates(handle)
            gpu_util_pct = float(util.gpu)
            try:
                power_mw = nvmlDeviceGetPowerUsage(handle)
                power_watts = power_mw / 1000.0
            except Exception:
                pass
            nvmlShutdown()
        except Exception:
            pass
    except ImportError:
        pass

    return UtilizationStats(
        gpu_util_pct=gpu_util_pct, mem_util_pct=mem_util_pct, power_watts=power_watts
    )
