"""Deterministic synthetic input generation for inference-cost benchmarking.

Latency, throughput, and peak-memory measurements depend only on the *shape* of
the input (batch size x context length), not on the values. Using synthetic
series removes any dataset-staging dependency for the core cost metrics and
isolates the inference-cost drivers the proposal targets. Real datasets are only
needed for the optional accuracy sanity check (see :mod:`tsfm_bench.data.real`).
"""

from __future__ import annotations

import torch


def make_context_batch(
    batch_size: int,
    context_length: int,
    device: torch.device,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate a deterministic batch of synthetic context windows.

    Each series is a superposition of a sinusoid, a linear trend, and Gaussian
    noise, giving realistic dynamic range without depending on external data.

    Args:
        batch_size: Number of independent series in the batch.
        context_length: Number of historical timesteps per series.
        device: Torch device on which to allocate the tensor.
        seed: Seed for reproducible generation.
        dtype: Floating dtype of the returned tensor.

    Returns:
        Tensor of shape ``(batch_size, context_length)`` on ``device``.

    Raises:
        ValueError: If ``batch_size`` or ``context_length`` is not positive.
    """
    if batch_size <= 0 or context_length <= 0:
        raise ValueError(
            f"batch_size and context_length must be positive, got "
            f"batch_size={batch_size}, context_length={context_length}."
        )

    generator = torch.Generator(device="cpu").manual_seed(seed)
    steps = torch.arange(context_length, dtype=torch.float32).unsqueeze(0)
    periods = torch.randint(
        low=8, high=64, size=(batch_size, 1), generator=generator
    ).float()
    phases = torch.rand(size=(batch_size, 1), generator=generator) * torch.pi * 2
    trends = (torch.rand(size=(batch_size, 1), generator=generator) - 0.5) * 0.01
    noise = torch.randn(size=(batch_size, context_length), generator=generator) * 0.1

    seasonal = torch.sin(2 * torch.pi * steps / periods + phases)
    series = seasonal + trends * steps + noise
    return series.to(device=device, dtype=dtype)
