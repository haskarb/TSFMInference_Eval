"""A weightless adapter used to validate the harness end-to-end.

The dummy adapter performs a small, deterministic tensor computation shaped like
a real forward pass (a matmul over the context plus a projection to the horizon)
so the full sweep -> time -> measure -> persist path can be exercised on CPU or
GPU without any staged weights. It is the target of the smoke test.
"""

from __future__ import annotations

import numpy as np
import torch

from tsfm_bench.adapters.base import ForecastAdapter


class DummyAdapter(ForecastAdapter):
    """Weightless forecasting stand-in with tunable compute cost."""

    _MAX_CONTEXT = 1 << 20

    @property
    def max_context(self) -> int:
        """Return a permissive context cap (the dummy has no real limit)."""
        return self._MAX_CONTEXT

    def load(self, device: torch.device) -> None:
        """Allocate a small random projection matrix on ``device``.

        Args:
            device: Target torch device.
        """
        self._device = device
        hidden = int(self.spec.extra.get("hidden", 64))
        generator = torch.Generator(device="cpu").manual_seed(0)
        weight = torch.randn(hidden, hidden, generator=generator)
        self._weight = weight.to(device=device, dtype=self._resolve_dtype())
        self._hidden = hidden

    def forecast(self, batch: torch.Tensor, horizon: int) -> np.ndarray:
        """Run a cheap deterministic forward pass and emit a point forecast.

        Args:
            batch: Context tensor of shape ``(batch_size, context_length)``.
            horizon: Number of future timesteps to predict.

        Returns:
            Array of shape ``(batch_size, horizon)``.
        """
        batch_size = batch.shape[0]
        pooled = batch[:, : self._hidden]
        if pooled.shape[1] < self._hidden:
            pooled = torch.nn.functional.pad(
                pooled, (0, self._hidden - pooled.shape[1])
            )
        hidden = pooled.to(self._weight.dtype) @ self._weight
        last = hidden.mean(dim=1, keepdim=True)
        forecast = last.expand(batch_size, horizon)
        return forecast.float().cpu().numpy()
