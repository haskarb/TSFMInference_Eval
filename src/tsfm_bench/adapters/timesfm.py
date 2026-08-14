"""Adapter for Google TimesFM (PyTorch backend).

TimesFM fixes its context and horizon lengths at construction time, so a new
handle is built per grid shape inside :meth:`prepare` (excluded from the timed
region). Weights are loaded from a locally staged checkpoint because the
HuggingFace Hub is unreachable here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from tsfm_bench.adapters.base import ForecastAdapter
from tsfm_bench.config import ModelSpec

_DEFAULT_MAX_CONTEXT = 2048
_CONTEXT_MULTIPLE = 32


class TimesFMAdapter(ForecastAdapter):
    """Benchmark adapter wrapping a TimesFM PyTorch model."""

    def __init__(self, spec: ModelSpec) -> None:
        """Initialize with a model spec; the handle is built lazily in prepare.

        Args:
            spec: The model specification.
        """
        super().__init__(spec)
        self._model: object | None = None
        self._built_shape: tuple[int, int] | None = None

    @property
    def max_context(self) -> int:
        """Return the model's context capacity (override- or default-driven)."""
        override = self.spec.extra.get("max_context")
        return int(override) if override is not None else _DEFAULT_MAX_CONTEXT

    def load(self, device: torch.device) -> None:
        """Validate the checkpoint path and record the target device.

        The concrete TimesFM handle is constructed lazily in :meth:`prepare`
        because its context and horizon are fixed at build time.

        Args:
            device: Target torch device.

        Raises:
            FileNotFoundError: If ``spec.path`` is missing.
            ImportError: If ``timesfm`` is not installed.
        """
        if self.spec.path is None or not Path(self.spec.path).exists():
            raise FileNotFoundError(
                f"TimesFM checkpoint not found at {self.spec.path!r}. See README "
                f"for staging instructions."
            )
        import timesfm  # noqa: F401 - fail fast if the package is unavailable

        self._device = device

    def _round_context(self, context_length: int) -> int:
        """Round a context length up to TimesFM's required multiple.

        Args:
            context_length: Requested context length.

        Returns:
            The smallest valid context length >= ``context_length``.
        """
        remainder = context_length % _CONTEXT_MULTIPLE
        if remainder == 0:
            return context_length
        return context_length + (_CONTEXT_MULTIPLE - remainder)

    def prepare(self, context_length: int, batch_size: int, horizon: int) -> None:
        """Build a TimesFM handle bound to this context/horizon shape.

        Args:
            context_length: Context size for the upcoming measurements.
            batch_size: Batch size (unused; TimesFM batches dynamically).
            horizon: Forecast horizon for the upcoming measurements.
        """
        shape = (self._round_context(context_length), horizon)
        if shape == self._built_shape:
            return
        import timesfm

        self._model = timesfm.TimesFM_2p5_200M_torch(
            context_len=shape[0],
            prediction_length=horizon,
            use_local_gpu=self.device.type == "cuda",
        )
        self._model.load_checkpoint(self.spec.path)
        self._model.compile(
            timesfm.ForecastConfig(
                max_context=shape[0],
                max_horizon=horizon,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        )
        self._built_shape = shape

    def forecast(self, batch: torch.Tensor, horizon: int) -> np.ndarray:
        """Forecast point trajectories for each series in the batch.

        Args:
            batch: Context tensor of shape ``(batch_size, context_length)``.
            horizon: Number of future timesteps to predict.

        Returns:
            Array of shape ``(batch_size, horizon)`` with point forecasts.
        """
        assert self._model is not None
        inputs = [row.float().cpu().numpy() for row in batch]
        point_forecast, _quantiles = self._model.forecast(horizon=horizon, inputs=inputs)
        return np.asarray(point_forecast)[:, :horizon]

    def unload(self) -> None:
        """Release the model and free GPU memory."""
        self._model = None
        self._built_shape = None
        super().unload()
