"""Adapter for Amazon Chronos / Chronos-Bolt models.

Loads a locally staged checkpoint (HuggingFace Hub is blocked in this
environment) via ``BaseChronosPipeline``, which transparently handles both the
classic sampling models and the faster Bolt variants. The median (0.5) quantile
is returned as the point forecast.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from tsfm_bench.adapters.base import ForecastAdapter

_DEFAULT_MAX_CONTEXT = 2048


class ChronosAdapter(ForecastAdapter):
    """Benchmark adapter wrapping a Chronos or Chronos-Bolt pipeline."""

    @property
    def max_context(self) -> int:
        """Return the model's context capacity.

        Prefers an explicit ``extra["max_context"]`` override, then the value
        recorded in the model's Chronos config, then a conservative default.
        """
        override = self.spec.extra.get("max_context")
        if override is not None:
            return int(override)
        model = getattr(getattr(self, "_pipeline", None), "model", None)
        model_config = getattr(model, "config", None)
        chronos_config = getattr(model_config, "chronos_config", None)
        if isinstance(chronos_config, dict) and "context_length" in chronos_config:
            return int(chronos_config["context_length"])
        return _DEFAULT_MAX_CONTEXT

    def load(self, device: torch.device) -> None:
        """Load the Chronos pipeline from a local checkpoint directory.

        Args:
            device: Target torch device.

        Raises:
            FileNotFoundError: If ``spec.path`` is missing.
            ImportError: If ``chronos-forecasting`` is not installed.
        """
        if self.spec.path is None or not Path(self.spec.path).exists():
            raise FileNotFoundError(
                f"Chronos weights not found at {self.spec.path!r}. See README for "
                f"staging instructions."
            )

        self._device = device

        # Try new API (Python 3.11+) first
        try:
            from chronos import Chronos
            self._pipeline = Chronos.from_pretrained(
                self.spec.path,
                device_map=device.type,
                torch_dtype=self._resolve_dtype(),
            )
        except ImportError:
            # Fallback to old API (BaseChronosPipeline)
            try:
                from chronos import BaseChronosPipeline
                self._pipeline = BaseChronosPipeline.from_pretrained(
                    self.spec.path,
                    device_map=device.type,
                    torch_dtype=self._resolve_dtype(),
                )
            except ImportError as e:
                raise ImportError(
                    "chronos-forecasting package not installed. "
                    "Install with: pip install chronos-forecasting "
                    "(requires Python 3.10+, tested on 3.11)"
                ) from e

    def forecast(self, batch: torch.Tensor, horizon: int) -> np.ndarray:
        """Forecast the median trajectory for each series in the batch.

        Args:
            batch: Context tensor of shape ``(batch_size, context_length)``.
            horizon: Number of future timesteps to predict.

        Returns:
            Array of shape ``(batch_size, horizon)`` with median forecasts.
        """
        # Chronos expects 2D: (batch_size, history_length)
        if batch.dim() != 2:
            batch = batch.squeeze()

        # Move input to CPU (some Chronos versions require this)
        batch_cpu = batch.cpu()

        # Try the new Chronos 3.11+ API first
        try:
            forecasts = self._pipeline(batch_cpu, prediction_length=horizon)
            return forecasts.cpu().numpy()
        except (TypeError, AttributeError):
            pass

        # Fallback to predict_quantiles API (3.10 and earlier)
        try:
            # Reshape to 3D if needed: (batch_size, context) -> (batch, 1, context)
            if batch_cpu.dim() == 2:
                batch_3d = batch_cpu.unsqueeze(1)
            else:
                batch_3d = batch_cpu

            # Try with 'inputs' parameter (Chronos-2)
            try:
                quantiles, _mean = self._pipeline.predict_quantiles(
                    inputs=batch_3d,
                    prediction_length=horizon,
                    quantile_levels=[0.5],
                )
            except TypeError:
                # Fallback to 'context' parameter (older versions)
                quantiles, _mean = self._pipeline.predict_quantiles(
                    context=batch_3d,
                    prediction_length=horizon,
                    quantile_levels=[0.5],
                )
            # quantiles is a list; extract first element (single variate) and median
            return quantiles[0][..., 0].cpu().numpy()
        except Exception as e:
            raise RuntimeError(
                f"Failed to run Chronos forecast: {e}. "
                "Check that chronos-forecasting is correctly installed."
            ) from e

    def unload(self) -> None:
        """Release the pipeline and free GPU memory."""
        self._pipeline = None
        super().unload()
