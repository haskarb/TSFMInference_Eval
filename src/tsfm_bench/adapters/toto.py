"""Adapter for Datadog TOTO-2 (decoder-only probabilistic forecaster).

TOTO-2 uses a dict-based input format with target, target_mask, and series_ids,
and returns quantile outputs. The median (0.5 quantile) is used as the point forecast.
"""

from __future__ import annotations

import numpy as np
import torch

from tsfm_bench.adapters.base import ForecastAdapter
from tsfm_bench.config import ModelSpec

_DEFAULT_MAX_CONTEXT = 2048


class TotoAdapter(ForecastAdapter):
    """Benchmark adapter wrapping TOTO-2 model."""

    def __init__(self, spec: ModelSpec) -> None:
        """Initialize with a model spec.

        Args:
            spec: The model specification.
        """
        super().__init__(spec)
        self._model: object | None = None
        self._decode_block_size = int(spec.extra.get("decode_block_size", 768))

    @property
    def max_context(self) -> int:
        """Return the model's context capacity (override- or default-driven)."""
        override = self.spec.extra.get("max_context")
        return int(override) if override is not None else _DEFAULT_MAX_CONTEXT

    def load(self, device: torch.device) -> None:
        """Load TOTO-2 model from pretrained.

        Args:
            device: Target torch device.

        Raises:
            ImportError: If toto2 is not installed.
        """
        from toto2 import Toto2Model

        self._model = Toto2Model.from_pretrained("Datadog/Toto-2.0-22m")
        self._model = self._model.to(device).eval()
        self._device = device

    def prepare(self, context_length: int, batch_size: int, horizon: int) -> None:
        """TOTO-2 requires no shape-specific preparation; inheriting method is no-op."""
        pass

    def forecast(self, batch: torch.Tensor, horizon: int) -> np.ndarray:
        """Forecast using TOTO-2 quantile output.

        Args:
            batch: Context tensor of shape ``(batch_size, context_length)``.
            horizon: Number of future timesteps to predict.

        Returns:
            Array of shape ``(batch_size, horizon)`` with median forecasts.
        """
        assert self._model is not None

        # TOTO expects (batch, n_variates, context)
        if batch.dim() == 2:
            batch = batch.unsqueeze(1)  # (batch_size, 1, context_length)

        batch_size = batch.shape[0]
        target_mask = torch.ones_like(batch, dtype=torch.bool)
        series_ids = torch.zeros(batch_size, 1, dtype=torch.long, device=batch.device)

        with torch.no_grad():
            quantiles = self._model.forecast(
                {
                    "target": batch,
                    "target_mask": target_mask,
                    "series_ids": series_ids,
                },
                horizon=horizon,
                decode_block_size=self._decode_block_size,
                has_missing_values=False,
            )

        # quantiles shape: (9, batch_size, n_variates, horizon)
        # Extract median (index 4, the 0.5 quantile)
        median_idx = 4
        forecast = quantiles[median_idx, :, 0, :horizon]  # (batch_size, horizon)
        return forecast.cpu().numpy()

    def unload(self) -> None:
        """Release the model and free GPU memory."""
        self._model = None
        super().unload()
